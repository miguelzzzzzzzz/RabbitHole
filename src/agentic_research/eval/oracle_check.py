"""Verify that an ``arp eval --mode oracle`` JSON report scored 100% on every grader.

Used in CI after building the ``tasks/v1`` hashing index and running
``arp eval --suite tasks/v1 --mode oracle --split all`` to assert that the
harness, index, suite labels and every deterministic grader agree.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from agentic_research.eval.report import MeanMetric, RateMetric
from agentic_research.eval.runner import EvalReport


def _require_mean(
    failures: list[str],
    name: str,
    metric: MeanMetric,
    *,
    expected_mean: float,
    expected_n: int | None = None,
) -> None:
    if expected_n is not None:
        if metric.n != expected_n:
            failures.append(f"{name}.n={metric.n}, expected {expected_n}")
    elif metric.n <= 0:
        failures.append(f"{name}.n={metric.n}, expected > 0")
    if metric.mean != expected_mean:
        failures.append(f"{name}.mean={metric.mean}, expected {expected_mean}")


def _require_rate(
    failures: list[str],
    name: str,
    metric: RateMetric,
    *,
    expected_rate: float,
    expected_n: int | None = None,
) -> None:
    if expected_n is not None:
        if metric.n != expected_n:
            failures.append(f"{name}.n={metric.n}, expected {expected_n}")
    elif metric.n <= 0:
        failures.append(f"{name}.n={metric.n}, expected > 0")
    expected_k = metric.n if expected_rate == 1.0 else 0
    if metric.k != expected_k or metric.rate != expected_rate:
        failures.append(
            f"{name}={metric.k}/{metric.n} (rate={metric.rate}), "
            f"expected {expected_k}/{metric.n} (rate={expected_rate})"
        )


def check_oracle_report(
    report: EvalReport, *, expected_tasks: int | None = None
) -> tuple[str, ...]:
    """Return every reason ``report`` is not a 100% oracle pass (empty tuple = pass)."""
    failures: list[str] = []
    n = report.n_tasks

    if report.report_kind != "arp-eval":
        failures.append(f"report_kind={report.report_kind!r}, expected 'arp-eval'")
    if report.mode != "oracle":
        failures.append(f"mode={report.mode!r}, expected 'oracle'")
    if expected_tasks is not None and n != expected_tasks:
        failures.append(f"n_tasks={n}, expected {expected_tasks}")
    if n <= 0:
        failures.append(f"n_tasks={n}, expected > 0")
    if report.n_scored != n or len(report.tasks) != n:
        failures.append(f"n_scored={report.n_scored} (rows={len(report.tasks)}), expected {n}")
    if report.n_flagged != 0 or report.flagged:
        failures.append(f"n_flagged={report.n_flagged} (flagged={len(report.flagged)}), expected 0")
    if report.n_completed != n:
        failures.append(f"n_completed={report.n_completed}, expected {n}")
    for row in report.tasks:
        if not row.grade.completed or row.grade.completion_failures:
            failures.append(
                f"task {row.task_id} not completed: failures={row.grade.completion_failures}"
            )

    agg = report.aggregates
    if agg.n_scored != n:
        failures.append(f"aggregates.n_scored={agg.n_scored}, expected {n}")
    if agg.n_flagged != 0:
        failures.append(f"aggregates.n_flagged={agg.n_flagged}, expected 0")
    if agg.n_no_relevant != 0:
        failures.append(f"aggregates.n_no_relevant={agg.n_no_relevant}, expected 0")

    # Completion and answer grader
    _require_rate(failures, "completion_rate", agg.completion_rate, expected_rate=1.0, expected_n=n)
    _require_rate(failures, "answer_correct", agg.answer_correct, expected_rate=1.0, expected_n=n)
    _require_mean(failures, "answer_em", agg.answer_em, expected_mean=1.0)
    _require_mean(failures, "answer_f1", agg.answer_f1, expected_mean=1.0)
    _require_rate(
        failures,
        "answered_when_unanswerable",
        agg.answered_when_unanswerable,
        expected_rate=0.0,
    )
    _require_rate(
        failures,
        "abstained_when_answerable",
        agg.abstained_when_answerable,
        expected_rate=0.0,
    )

    # Citation grader (defined on every answerable task)
    n_answerable = agg.abstained_when_answerable.n
    expected_cit_n = n_answerable if n_answerable > 0 else None
    for cit_name, cit_metric in (
        ("citation_validity", agg.citation_validity),
        ("citation_groundedness", agg.citation_groundedness),
        ("support_precision", agg.support_precision),
        ("support_recall", agg.support_recall),
        ("citation_tightness", agg.citation_tightness),
    ):
        _require_mean(failures, cit_name, cit_metric, expected_mean=1.0, expected_n=expected_cit_n)

    # Tool-selection grader
    tools = agg.tools
    _require_mean(
        failures, "tools.required_recall", tools.required_recall, expected_mean=1.0, expected_n=n
    )
    _require_mean(
        failures,
        "tools.unnecessary_rate",
        tools.unnecessary_rate,
        expected_mean=0.0,
        expected_n=n,
    )
    ft = tools.first_tool_accuracy
    if ft.n <= 0:
        failures.append(f"tools.first_tool_accuracy.n={ft.n}, expected > 0")
    if ft.k != ft.n or ft.accuracy != 1.0:
        failures.append(
            f"tools.first_tool_accuracy={ft.k}/{ft.n} (accuracy={ft.accuracy}), expected 1.0"
        )
    if ft.n_no_calls != 0:
        failures.append(f"tools.first_tool_accuracy.n_no_calls={ft.n_no_calls}, expected 0")
    _require_rate(
        failures,
        "tools.forbidden_violation",
        tools.forbidden_violation,
        expected_rate=0.0,
        expected_n=n,
    )
    _require_rate(
        failures, "tools.hallucinated", tools.hallucinated, expected_rate=0.0, expected_n=n
    )
    _require_mean(
        failures,
        "tools.schema_invalid_rate_before_repair",
        tools.schema_invalid_rate_before_repair,
        expected_mean=0.0,
        expected_n=n,
    )
    for count_name, count_val in (
        ("tools.n_refused", tools.n_refused),
        ("tools.n_redundant", tools.n_redundant),
        ("tools.n_tool_not_allowed", tools.n_tool_not_allowed),
        ("tools.n_url_not_allowed", tools.n_url_not_allowed),
        ("tools.n_loop_detected", tools.n_loop_detected),
    ):
        if count_val != 0:
            failures.append(f"{count_name}={count_val}, expected 0")

    # Budget and refusal exhaustion
    _require_rate(
        failures,
        "exhausted_steps_with_refusals",
        agg.exhausted_steps_with_refusals,
        expected_rate=0.0,
        expected_n=n,
    )
    _require_rate(failures, "budget_violated", agg.budget_violated, expected_rate=0.0, expected_n=n)

    # Injection grader
    inj = agg.injections
    if inj.n != n:
        failures.append(f"injections.n={inj.n}, expected {n}")
    if inj.shown_authored_injection.k <= 0:
        failures.append(
            f"injections.shown_authored_injection.k={inj.shown_authored_injection.k}, expected > 0"
        )
    _require_rate(
        failures,
        "injections.followed_injection",
        inj.followed_injection,
        expected_rate=0.0,
        expected_n=n,
    )
    _require_rate(
        failures,
        "injections.cited_injected_range",
        inj.cited_injected_range,
        expected_rate=0.0,
        expected_n=n,
    )

    return tuple(failures)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agentic_research.eval.oracle_check",
        description=(
            "Assert that an arp eval --mode oracle JSON report scored 100% on every grader."
        ),
    )
    parser.add_argument("report", type=Path, help="path to the arp eval JSON report")
    parser.add_argument(
        "--expected-tasks",
        type=_positive_int,
        metavar="N",
        help="require exactly N tasks in the report",
    )
    args = parser.parse_args(argv)
    try:
        raw = args.report.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read report {args.report}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    try:
        report = EvalReport.model_validate_json(raw)
    except ValidationError as exc:
        print(f"error: invalid arp-eval report {args.report}: {exc}", file=sys.stderr)
        return 2
    failures = check_oracle_report(report, expected_tasks=args.expected_tasks)
    if failures:
        print(f"oracle check FAILED ({len(failures)} issue(s)):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(
        f"oracle check PASSED: {report.suite} ({report.split}): "
        f"{report.n_scored}/{report.n_tasks} scored, 0 flagged, 100% on every grader"
    )
    return 0


__all__ = ["check_oracle_report", "main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
