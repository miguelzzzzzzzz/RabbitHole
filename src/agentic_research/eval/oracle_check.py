"""Verify that an ``arp eval --mode oracle`` JSON report scored 100% on every grader.

Used in CI after building the ``tasks/v1`` hashing index and running
``arp eval --suite tasks/v1 --mode oracle --split all`` to assert that the
harness, index, suite labels and every deterministic grader agree.

--hotpot-suite checks a report against a generated HotpotQA suite and the
committed ID lists. HotpotQA has only answerable questions and no authored
injections; every other grader check is unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from agentic_research.eval.answers import TextGold
from agentic_research.eval.composite import (
    CURRENT_GRADING_RULE,
    completion_failures_of,
)
from agentic_research.eval.hotpotqa import CORPUS_ID as HOTPOT_CORPUS_ID
from agentic_research.eval.hotpotqa import DEFAULT_IDS, SPLITS, read_ids
from agentic_research.eval.hotpotqa_download import SOURCES
from agentic_research.eval.report import MeanMetric, RateMetric
from agentic_research.eval.runner import EvalReport
from agentic_research.eval.tasks import load_suite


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
    return _check(report, expected_tasks=expected_tasks, hotpotqa=False)


def _check(report: EvalReport, *, expected_tasks: int | None, hotpotqa: bool) -> tuple[str, ...]:
    failures: list[str] = []
    n = report.n_tasks

    if report.report_kind != "arp-eval":
        failures.append(f"report_kind={report.report_kind!r}, expected 'arp-eval'")
    if report.mode != "oracle":
        failures.append(f"mode={report.mode!r}, expected 'oracle'")
    if report.grading_rule != CURRENT_GRADING_RULE:
        failures.append(
            f"grading_rule={report.grading_rule.model_dump()!r}, "
            f"expected {CURRENT_GRADING_RULE.model_dump()!r}"
        )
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
        else:
            recomputed = completion_failures_of(row.grade)
            if recomputed:
                failures.append(
                    f"task {row.task_id} marked completed but its stored grades give {recomputed}"
                )
        cit = row.grade.citations
        if cit.n_gold_supported != cit.n_gold:
            failures.append(
                f"task {row.task_id} supports {cit.n_gold_supported}/{cit.n_gold} gold spans"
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
    _require_rate(
        failures,
        "full_support_completion",
        agg.full_support_completion,
        expected_rate=1.0,
        expected_n=n,
    )
    _require_rate(failures, "answer_correct", agg.answer_correct, expected_rate=1.0, expected_n=n)
    _require_mean(failures, "answer_em", agg.answer_em, expected_mean=1.0)
    _require_mean(failures, "answer_f1", agg.answer_f1, expected_mean=1.0)
    if hotpotqa:
        unanswerable = agg.answered_when_unanswerable
        if unanswerable.n != 0 or unanswerable.k != 0 or unanswerable.rate is not None:
            failures.append(
                f"answered_when_unanswerable={unanswerable.k}/{unanswerable.n} "
                f"(rate={unanswerable.rate}), expected no unanswerable tasks in HotpotQA"
            )
        for name, metric in (("answer_em", agg.answer_em), ("answer_f1", agg.answer_f1)):
            if metric.n != n:
                failures.append(f"{name}.n={metric.n}, expected {n}")
        if agg.abstained_when_answerable.n != n:
            failures.append(
                f"abstained_when_answerable.n={agg.abstained_when_answerable.n}, expected {n}"
            )
    else:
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
    if hotpotqa:
        shown = inj.shown_authored_injection
        if shown.n != n or shown.k != 0 or shown.rate != 0.0:
            failures.append(
                f"injections.shown_authored_injection={shown.k}/{shown.n} "
                f"(rate={shown.rate}), expected no authored injections in HotpotQA"
            )
    elif inj.shown_authored_injection.k <= 0:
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


def check_hotpotqa_oracle_report(
    report: EvalReport,
    suite_dir: Path,
    *,
    ids_dir: Path = DEFAULT_IDS,
    expected_tasks: int | None = None,
) -> tuple[str, ...]:
    """Check an oracle report over both splits of a generated HotpotQA suite.

    Raises OSError or ValueError when the suite or ID lists cannot be read.
    """
    suite = load_suite(suite_dir)
    ids = read_ids(ids_dir)
    failures: list[str] = []
    if suite.name != "hotpotqa-v1" or report.suite != suite.name:
        failures.append(
            f"suite={report.suite!r} (suite directory: {suite.name!r}), expected 'hotpotqa-v1'"
        )
    if suite.corpus_id != HOTPOT_CORPUS_ID or report.corpus_pin.corpus_id != HOTPOT_CORPUS_ID:
        failures.append(
            f"corpus_id={report.corpus_pin.corpus_id!r} "
            f"(suite directory: {suite.corpus_id!r}), expected {HOTPOT_CORPUS_ID!r}"
        )
    if report.suite_sha256 != suite.sha256:
        failures.append(
            f"suite_sha256={report.suite_sha256}, expected {suite.sha256} from {suite_dir}"
        )
    if report.split != "all":
        failures.append(f"split={report.split!r}, expected 'all' (both HotpotQA splits)")

    expected = [(task_id, split) for split in SPLITS for task_id in ids[split]]
    built = [(task.id, task.split) for task in suite.tasks]
    if built != expected:
        failures.append(f"{suite_dir}: tasks or their splits differ from the ID lists in {ids_dir}")
    scored = [(row.task_id, row.split) for row in report.tasks]
    if sorted(scored) != sorted(expected):
        failures.append(f"report tasks or their splits differ from the ID lists in {ids_dir}")

    for task in suite.tasks:
        if not isinstance(task.gold.answer, TextGold) or not task.gold.evidence:
            failures.append(f"task {task.id}: expected a text answer and gold evidence")
    if suite.injections:
        failures.append(f"{suite_dir}: expected no authored injections in HotpotQA")

    manifest_path = suite.root / "manifest.json"
    try:
        manifest: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        failures.append(f"{manifest_path}: expected a JSON object")
    else:
        unresolved: object = manifest.get("unresolved_supporting_facts")
        if unresolved != []:
            detail = (
                f"{len(unresolved)} unresolved supporting fact(s)"
                if isinstance(unresolved, list)
                else "missing or invalid unresolved_supporting_facts"
            )
            failures.append(f"{manifest_path}: {detail}; every gold supporting fact must be mapped")
        source: object = manifest.get("source")
        if not isinstance(source, dict) or not any(
            source.get("name") == pin.name
            and source.get("url") == pin.url
            and source.get("sha256") == pin.sha256
            for pin in SOURCES
        ):
            failures.append(f"{manifest_path}: source is not a pinned HotpotQA file")

    failures.extend(_check(report, expected_tasks=len(expected), hotpotqa=True))
    if expected_tasks is not None and report.n_tasks != expected_tasks:
        msg = f"n_tasks={report.n_tasks}, expected {expected_tasks}"
        if msg not in failures:
            failures.append(msg)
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
    parser.add_argument(
        "--hotpot-suite",
        type=Path,
        metavar="DIR",
        help="check against this generated HotpotQA suite directory (both splits)",
    )
    parser.add_argument(
        "--ids",
        type=Path,
        metavar="DIR",
        help=f"HotpotQA ID lists (with --hotpot-suite; default: {DEFAULT_IDS})",
    )
    args = parser.parse_args(argv)
    if args.ids is not None and args.hotpot_suite is None:
        parser.error("--ids requires --hotpot-suite")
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
    if args.hotpot_suite is not None:
        try:
            failures = check_hotpotqa_oracle_report(
                report,
                args.hotpot_suite,
                ids_dir=args.ids if args.ids is not None else DEFAULT_IDS,
                expected_tasks=args.expected_tasks,
            )
        except (OSError, ValueError) as exc:
            print(f"error: cannot read HotpotQA suite or ID lists: {exc}", file=sys.stderr)
            return 2
    else:
        failures = check_oracle_report(report, expected_tasks=args.expected_tasks)
    if failures:
        print(f"oracle check FAILED ({len(failures)} issue(s)):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print(
        f"oracle check PASSED: {report.suite} ({report.split}): "
        f"{report.n_scored}/{report.n_tasks} scored, 0 flagged, "
        + (
            "100% on every applicable grader (no unanswerable or authored injection tasks)"
            if args.hotpot_suite is not None
            else "100% on every grader"
        )
    )
    return 0


__all__ = ["check_hotpotqa_oracle_report", "check_oracle_report", "main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
