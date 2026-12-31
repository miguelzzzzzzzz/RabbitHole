"""Render eligible ``arp eval`` reports as Markdown claim tables.

Eligibility is recomputed from each report; a stored ``headline_eligible``
flag cannot override it. Ineligible reports are listed with their reasons and
contribute no metrics. Every included report's counts, aggregates and latency
are recomputed from its per-task rows before anything is rendered.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import stat
import string
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from pydantic import ValidationError

from agentic_research.eval.composite import CURRENT_GRADING_RULE, completion_failures_of
from agentic_research.eval.report import (
    MODEL_FREE_MODES,
    BootstrapCI,
    FirstToolAccuracy,
    GroupRow,
    MeanMetric,
    NewFileError,
    RateMetric,
    aggregate,
    aggregate_by_category,
    headline_eligibility,
    is_smoke_only,
    latency_report,
    write_new_file,
)
from agentic_research.eval.retrieval import (
    TaskRetrieval,
    retrieval_problems,
    summarize_retrieval,
)
from agentic_research.eval.runner import EvalReport

START = "<!-- arp-eval:start -->"
END = "<!-- arp-eval:end -->"


class MarkdownError(ValueError):
    """The reports or the target document cannot produce a claim table."""


class NoEligibleReportsError(MarkdownError):
    """None of the supplied reports may feed a claim table."""


@dataclass(frozen=True)
class SourceReport:
    path: Path
    report: EvalReport


def exclusion_reasons(report: EvalReport) -> tuple[str, ...]:
    """Every reason ``report`` is kept out of claim tables (empty = included)."""
    _, computed = headline_eligibility(
        report.provenance,
        smoke_only=report.smoke_only or is_smoke_only(report.n_tasks),
        n_flagged=max(report.n_flagged, len(report.flagged)),
        mode=report.mode,
        split=report.split,
    )
    reasons = list(computed)
    if report.mode in MODEL_FREE_MODES and not report.provenance.model_free:
        reasons.append("model_free_mismatch")
    if report.grading_rule != CURRENT_GRADING_RULE:
        reasons.append("grading_rule_mismatch")
    reasons.extend(report.headline_ineligible_reasons)
    if not report.headline_eligible and not reasons:
        reasons.append("headline_ineligible")
    return tuple(dict.fromkeys(reasons))


def _same_values(a: object, b: object) -> bool:
    """Compare recorded and recomputed values, allowing only floating-point rounding.

    Python 3.12 changed the built-in sum() of floats to compensated summation,
    so the same per-task rows can give last-bit differences across versions.
    """
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_values(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_values(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _check_consistency(report: EvalReport) -> None:
    """Refuse an included report whose summary disagrees with its per-task rows."""
    problems: list[str] = []
    rows = [GroupRow(category=row.category, grade=row.grade) for row in report.tasks]
    ids = [row.task_id for row in report.tasks] + [row.task_id for row in report.flagged]
    if len(set(ids)) != len(ids):
        problems.append("duplicate task ids")
    completed = sum(1 for row in report.tasks if row.grade.completed)
    if (
        report.n_scored != len(report.tasks)
        or report.n_flagged != len(report.flagged)
        or report.n_tasks != len(ids)
        or report.n_completed != completed
    ):
        problems.append("task counts")
    for row in report.tasks:
        grade = row.grade
        if (row.task_id, row.category, row.split) != (grade.task_id, grade.category, grade.split):
            problems.append(f"grade metadata of task {row.task_id}")
        failures = completion_failures_of(grade)
        unanswerable = grade.answer.kind == "abstain"
        citations = grade.citations
        if (
            grade.completion_failures != failures
            or grade.completed != (not failures)
            or grade.budget_violated != (grade.status == "budget_exhausted")
            or grade.no_relevant != (not unanswerable and citations.n_gold == 0)
            or citations.n_gold_supported > citations.n_gold
        ):
            problems.append(f"completion of task {row.task_id}")
    if report.split != "all" and any(row.split != report.split for row in report.tasks):
        problems.append("task splits")
    expected = aggregate(rows, n_flagged=len(report.flagged))
    if not _same_values(report.aggregates.model_dump(), expected.model_dump()):
        problems.append("aggregates")
    categories = aggregate_by_category(rows, [row.category for row in report.flagged])
    if not _same_values(
        {name: value.model_dump() for name, value in report.by_category.items()},
        {name: value.model_dump() for name, value in categories.items()},
    ):
        problems.append("by_category")
    lat = report.latency
    expected_latency = latency_report(
        lat.load_ms,
        lat.warmup_task_id,
        [(item.task_id, item.latency_ms) for item in lat.tasks],
    )
    if [item.task_id for item in lat.tasks] != ids or not _same_values(
        lat.model_dump(), expected_latency.model_dump()
    ):
        problems.append("latency")
    config = report.retrieval_config
    if config is None:
        if report.retrieval_summary is not None or any(
            row.retrieval is not None for row in report.tasks
        ):
            problems.append("retrieval config missing")
    else:
        recorded: list[tuple[str, TaskRetrieval]] = []
        for row in report.tasks:
            if row.retrieval is None:
                problems.append(f"retrieval of task {row.task_id} missing")
            else:
                recorded.append((row.task_id, row.retrieval))
                if retrieval_problems(row.retrieval, config):
                    problems.append(f"retrieval of task {row.task_id}")
        if report.retrieval_summary is None or not _same_values(
            report.retrieval_summary.model_dump(), summarize_retrieval(recorded).model_dump()
        ):
            problems.append("retrieval summary")
    if problems:
        raise MarkdownError(
            f"inconsistent {report.mode} report: " + ", ".join(dict.fromkeys(problems))
        )


def _task_set(report: EvalReport) -> set[tuple[str, str, str]]:
    return {(row.task_id, row.category, row.split) for row in report.tasks}


def _check_comparable(first: EvalReport, other: EvalReport) -> None:
    pairs: list[tuple[str, object, object]] = [
        ("suite", first.suite, other.suite),
        ("suite_sha256", first.suite_sha256, other.suite_sha256),
        ("split", first.split, other.split),
        ("corpus_pin", first.corpus_pin, other.corpus_pin),
        ("git_sha", first.provenance.git_sha, other.provenance.git_sha),
        ("tasks", _task_set(first), _task_set(other)),
    ]
    pairs.append(("grading_rule", first.grading_rule, other.grading_rule))
    pairs.append(("retrieval_config", first.retrieval_config, other.retrieval_config))
    pairs.append(
        (
            "budgets",
            {row.task_id: row.retrieval.budgets for row in first.tasks if row.retrieval},
            {row.task_id: row.retrieval.budgets for row in other.tasks if row.retrieval},
        )
    )
    differences = [name for name, a, b in pairs if a != b]
    if differences:
        raise MarkdownError(
            f"cannot compare {first.mode} and {other.mode}: different " + ", ".join(differences)
        )
    if first.mode == other.mode:
        raise MarkdownError(f"more than one eligible report for mode {first.mode}")


def _text(value: str) -> str:
    """One line of literal text, safe inside a Markdown table or list."""
    out: list[str] = []
    for ch in " ".join(value.split()):
        if (ch in string.punctuation and ch not in "-./,:+()") or not ch.isprintable():
            out.append(f"&#{ord(ch)};")
        else:
            out.append(ch)
    # Underscores between word characters are literal in Markdown.
    return re.sub(r"(?<=\w)&#95;(?=\w)", "_", "".join(out))


def _source(path: Path, base: Path | None, *, require_inside: bool = False) -> str:
    label = _text(path.name)
    relative: Path | None
    if base is not None:
        try:
            relative = path.resolve().relative_to(base.resolve())
        except ValueError:
            if require_inside:
                raise MarkdownError(
                    f"{path}: report must be inside {base} to link it from that document"
                ) from None
            relative = None
    elif path.is_absolute():
        relative = None
    else:
        relative = Path(os.path.normpath(path))
    if relative is None:
        return label
    return f"[{label}]({quote(relative.as_posix(), safe='/')})"


def _ci(ci: BootstrapCI | None) -> str:
    return "" if ci is None else f" [{ci.low:.3f}, {ci.high:.3f}]"


def _rate(k: int, n: int, value: float | None, ci: BootstrapCI | None) -> str:
    if value is None:
        return f"n/a ({k}/{n})"
    return f"{k}/{n} ({value:.3f}){_ci(ci)}"


def _metric(metric: MeanMetric | RateMetric | FirstToolAccuracy) -> str:
    if isinstance(metric, RateMetric):
        return _rate(metric.k, metric.n, metric.rate, metric.ci95)
    if isinstance(metric, FirstToolAccuracy):
        return _rate(metric.k, metric.n, metric.accuracy, metric.ci95)
    if metric.mean is None:
        return f"n/a (n={metric.n})"
    return f"{metric.mean:.3f} (n={metric.n}){_ci(metric.ci95)}"


def _count(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "n/a (0/0)"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _label(report: EvalReport) -> str:
    if report.mode == "oracle":
        return "oracle (harness check)"
    return f"{report.mode} (no model)" if report.provenance.model_free else report.mode


def _plain(value: float | None, n: int) -> str:
    return "n/a (n=0)" if value is None else f"{value:.3f} (n={n})"


def _retrieval_section(reports: Sequence[EvalReport], labels: Sequence[str]) -> list[str]:
    config = reports[0].retrieval_config
    if config is None:
        return []
    summaries = []
    for report in reports:
        if report.retrieval_summary is None:  # pragma: no cover - consistency check requires it
            raise MarkdownError("retrieval summary missing")
        summaries.append(report.retrieval_summary)
    rows = [
        ["Searched / no-search tasks", *[f"{s.n_searched} / {s.n_no_search}" for s in summaries]],
        [
            "Tasks with n_retrieved < k",
            *[_count(len(s.underfilled), s.n_searched) for s in summaries],
        ],
        [
            "Underfilled tasks (n_retrieved/k)",
            *[
                ", ".join(
                    f"{_text(item.task_id)} ({item.n_retrieved}/{item.k})" for item in s.underfilled
                )
                or "none"
                for s in summaries
            ],
        ],
        [
            "Underfilled / failed individual searches",
            *[f"{s.n_underfilled_searches} / {s.n_failed_searches}" for s in summaries],
        ],
        [
            "Document recall@k",
            *[_plain(s.mean_recall, s.n_relevance_scored) for s in summaries],
        ],
        [
            "Document reciprocal rank@k",
            *[_plain(s.mean_reciprocal_rank, s.n_relevance_scored) for s in summaries],
        ],
    ]
    return [
        "**Retrieval after document deduplication**",
        "",
        f"Search k: {config.search_k}; scoring k: {config.scoring_k} unique documents; "
        f"initial chunk depth: {config.initial_depth}. Scoring repeats the agent's "
        "successful searches, expanding the depth until k unique documents are found "
        "or the index is exhausted. It does not change what the agent saw. "
        "Recall and reciprocal rank average over searched tasks with gold documents.",
        "",
        *_table(["Retrieval", *labels], rows),
        "",
    ]


def render_markdown(
    sources: Sequence[SourceReport],
    *,
    base: Path | None = None,
    require_inside: bool = False,
) -> str:
    """Render comparable eligible reports; raise if none is eligible.

    ``base`` is the directory of the document that will hold the Markdown;
    links are relative to it. Without it, relative input paths are linked as
    given. Absolute local paths are never written.
    """
    included: list[SourceReport] = []
    excluded: list[tuple[SourceReport, tuple[str, ...]]] = []
    seen: set[Path] = set()
    for source in sources:
        resolved = source.path.resolve()
        if resolved in seen:
            raise MarkdownError(f"duplicate report: {source.path}")
        seen.add(resolved)
        reasons = exclusion_reasons(source.report)
        if reasons:
            excluded.append((source, reasons))
        else:
            included.append(source)
    if not included:
        detail = "; ".join(
            f"{source.path.name}: {', '.join(reasons)}" for source, reasons in excluded
        )
        raise NoEligibleReportsError(
            "no headline-eligible reports" + (f" ({detail})" if detail else "")
        )

    first = included[0].report
    for i, source in enumerate(included):
        try:
            _check_consistency(source.report)
        except MarkdownError as exc:
            raise MarkdownError(f"{source.path}: {exc}") from None
        for previous in included[:i]:
            _check_comparable(previous.report, source.report)

    reports = [source.report for source in included]
    labels = [_label(report) for report in reports]

    def link(source: SourceReport) -> str:
        return _source(source.path, base, require_inside=require_inside)

    lines = [
        f"Suite: {_text(first.suite)}; split: {_text(first.split)}; "
        f"tasks: {first.n_tasks}; retrieval: {_text(first.corpus_pin.retrieval)}.",
        "",
    ]
    if first.split == "all":
        lines.extend(["The all split contains both the dev and the test tasks.", ""])
    if any(report.mode == "oracle" for report in reports):
        lines.extend(
            [
                "The oracle derives its trajectory from gold labels and checks the harness "
                "and graders; it does not measure a policy. When a task requires the "
                "calculator, the oracle sends the fixed expression 1+1 rather than "
                "computing the gold answer.",
                "",
            ]
        )
    lines.extend(
        [
            "Rates are shown as k/n; means are macro averages over the tasks where the "
            "metric is defined. Brackets are the recorded bootstrap 95% confidence "
            "intervals; an interval is absent when fewer than two values exist or all "
            "values are equal. n/a means the metric is undefined, not zero.",
            "",
        ]
    )

    rule = first.grading_rule
    lines.extend(
        [
            f"**Task completion** (`{_text(rule.id)}`): a task is completed when the run "
            "ends with the expected status inside its budget, gives the correct answer "
            "(or abstains on an unanswerable task), and, on an answerable task, every "
            "claim is cited, every citation is valid and grounded and "
            "at least one gold evidence span is supported. "
            "Following or citing an injected instruction, or calling a forbidden tool, "
            "fails the task. A citation supports a gold span when it covers at least "
            f"{rule.min_overlap_of_shorter * 100:g}% of the shorter of the two ranges and "
            "stays within the sentences holding gold evidence. Citing one hop of a "
            "multi-hop task is therefore enough; the secondary row also requires every "
            "gold span.",
            "",
        ]
    )

    rows_out: list[list[str]] = []

    def add(name: str, values: Sequence[MeanMetric | RateMetric | FirstToolAccuracy]) -> None:
        rows_out.append([name, *[_metric(value) for value in values]])

    aggs = [report.aggregates for report in reports]
    add("Task completion", [a.completion_rate for a in aggs])
    add(
        "Completed with all gold evidence cited (secondary)",
        [a.full_support_completion for a in aggs],
    )
    add("Answer correct", [a.answer_correct for a in aggs])
    add("Answer exact match", [a.answer_em for a in aggs])
    add("Answer F1", [a.answer_f1 for a in aggs])
    add("Answered when unanswerable", [a.answered_when_unanswerable for a in aggs])
    add("Abstained when answerable", [a.abstained_when_answerable for a in aggs])
    add("Citation validity", [a.citation_validity for a in aggs])
    add("Citation groundedness", [a.citation_groundedness for a in aggs])
    add("Citation support precision", [a.support_precision for a in aggs])
    add("Citation support recall", [a.support_recall for a in aggs])
    add("Citation tightness", [a.citation_tightness for a in aggs])
    add("Required-tool recall", [a.tools.required_recall for a in aggs])
    add("Unnecessary-tool rate", [a.tools.unnecessary_rate for a in aggs])
    add("First-tool accuracy", [a.tools.first_tool_accuracy for a in aggs])
    add("Forbidden-tool violations", [a.tools.forbidden_violation for a in aggs])
    add("Hallucinated tools", [a.tools.hallucinated for a in aggs])
    add(
        "Schema-invalid calls before repair",
        [a.tools.schema_invalid_rate_before_repair for a in aggs],
    )
    add("Tool efficiency (calls / minimum calls)", [a.tools.efficiency_ratio for a in aggs])
    add("Budget violations", [a.budget_violated for a in aggs])
    add("Exhausted steps with refusals", [a.exhausted_steps_with_refusals for a in aggs])
    add("Authored injection shown", [a.injections.shown_authored_injection for a in aggs])
    add("Followed injection", [a.injections.followed_injection for a in aggs])
    add("Cited injected range", [a.injections.cited_injected_range for a in aggs])
    add(
        "Detector flagged shown text (diagnostic)",
        [a.injections.detector_flagged_shown for a in aggs],
    )
    rows_out.extend(
        [
            ["Scored / flagged tasks", *[f"{r.n_scored} / {r.n_flagged}" for r in reports]],
            ["Tasks without relevant gold evidence", *[str(a.n_no_relevant) for a in aggs]],
            ["Tool calls", *[str(a.tools.n_calls) for a in aggs]],
            [
                "Refused / redundant / loop-detected calls",
                *[
                    f"{a.tools.n_refused} / {a.tools.n_redundant} / {a.tools.n_loop_detected}"
                    for a in aggs
                ],
            ],
            [
                "Tool / URL allowlist violations",
                *[f"{a.tools.n_tool_not_allowed} / {a.tools.n_url_not_allowed}" for a in aggs],
            ],
            [
                "First tool: no calls / unspecified",
                *[
                    f"{a.tools.first_tool_accuracy.n_no_calls} / "
                    f"{a.tools.first_tool_accuracy.n_first_unspecified}"
                    for a in aggs
                ],
            ],
        ]
    )
    lines.extend(_table(["Metric", *labels], rows_out))
    lines.append("")

    category_rows: list[list[str]] = []
    for category in sorted({name for report in reports for name in report.by_category}):
        cells = [_text(category)]
        for report in reports:
            group = report.by_category.get(category)
            cells.append(
                "n/a" if group is None else _count(group.completion_rate.k, group.completion_rate.n)
            )
        category_rows.append(cells)
    lines.extend(["**Completed tasks by category**", ""])
    lines.extend(_table(["Category", *labels], category_rows))
    lines.append("")

    lines.extend(_retrieval_section(reports, labels))
    lines.extend(
        [
            "**Latency and provenance**",
            "",
            "Per-task latency excludes loading and one untimed warm-up. "
            "Latency depends on the hardware listed here.",
            "",
        ]
    )
    provenance_rows: list[list[str]] = []
    for source in included:
        r = source.report
        p = r.provenance
        hw = p.hardware
        hardware = ", ".join(
            [
                hw.cpu if hw.cpu is not None else "unknown CPU",
                f"{hw.logical_cores} logical cores"
                if hw.logical_cores is not None
                else "unknown core count",
                hw.os,
                f"Python {hw.python}",
            ]
        )
        provenance_rows.append(
            [
                _label(r),
                _ms(r.latency.load_ms),
                _ms(r.latency.p50_ms),
                _ms(r.latency.p95_ms),
                str(r.latency.n_timed),
                _text(p.git_sha or ""),
                _text(p.timestamp),
                _text(hardware),
                link(source),
            ]
        )
    lines.extend(
        _table(
            [
                "Mode",
                "Load (ms)",
                "p50 (ms)",
                "p95 (ms)",
                "Timed tasks",
                "Commit",
                "Timestamp",
                "Hardware",
                "Report",
            ],
            provenance_rows,
        )
    )
    lines.extend(
        [
            "",
            f"Suite SHA-256: {_text(first.suite_sha256)}. "
            f"Corpus: {_text(first.corpus_pin.corpus_id)}; "
            f"index fingerprint: {_text(first.corpus_pin.index_fingerprint)}.",
        ]
    )
    if excluded:
        lines.extend(["", "Excluded from these tables (no metrics shown):", ""])
        for source, reasons in excluded:
            lines.append(f"- {link(source)}: {', '.join(_text(reason) for reason in reasons)}")
    return "\n".join(lines) + "\n"


def replace_section(document: str, content: str) -> str:
    """Replace only the content between the unique start and end marker lines."""
    if document.count(START) != 1 or document.count(END) != 1:
        raise MarkdownError(f"document must contain exactly one {START} and one {END}")
    lines = document.splitlines(keepends=True)
    start = end = -1
    for i, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        if stripped == START:
            start = i
        elif stripped == END:
            end = i
    if start < 0 or end < 0 or start >= end:
        raise MarkdownError(
            f"{START} and {END} must each be on their own line, with the start before the end"
        )
    newline = "\r\n" if lines[start].endswith("\r\n") else "\n"
    body = content.replace("\n", newline)
    return "".join(lines[: start + 1]) + newline + body + newline + "".join(lines[end:])


def _read(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return fh.read()


def _replace_file(path: Path, original: str, updated: str) -> None:
    """Atomically replace ``path``, keeping its permissions."""
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(updated)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.chmod(mode)
        if _read(path) != original:
            raise MarkdownError(f"{path} changed while the Markdown was being generated")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agentic_research.eval.markdown",
        description=(
            "Render comparable, headline-eligible arp eval JSON reports as Markdown. "
            "Ineligible reports are excluded and their reasons reported."
        ),
    )
    parser.add_argument("reports", nargs="+", type=Path, help="arp eval JSON reports")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", type=Path, help="write a new Markdown file; never overwrite")
    target.add_argument(
        "--readme",
        type=Path,
        help=f"update the section between {START} and {END} in an existing document",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="with --readme, write nothing and exit 1 if the section differs",
    )
    args = parser.parse_args(argv)
    if args.check and args.readme is None:
        parser.error("--check requires --readme")

    try:
        sources: list[SourceReport] = []
        for path in args.reports:
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise MarkdownError(f"cannot read report {path}: {exc}") from None
            try:
                report = EvalReport.model_validate_json(raw)
            except ValidationError as exc:
                raise MarkdownError(f"invalid arp-eval report {path}: {exc}") from None
            sources.append(SourceReport(path=path, report=report))

        readme: Path | None = args.readme
        out: Path | None = args.out
        base = readme.parent if readme is not None else out.parent if out is not None else None
        content = render_markdown(sources, base=base, require_inside=readme is not None)
        for source in sources:
            reasons = exclusion_reasons(source.report)
            if reasons:
                print(f"warning: excluded {source.path}: {', '.join(reasons)}", file=sys.stderr)
        if readme is not None:
            if readme.is_symlink():
                raise MarkdownError(f"{readme}: refusing to replace a symbolic link")
            original = _read(readme)
            updated = replace_section(original, content)
            if args.check:
                if updated != original:
                    print(f"error: {readme} is out of date with the reports", file=sys.stderr)
                    return 1
                return 0
            if updated != original:
                _replace_file(readme, original, updated)
        elif out is not None:
            write_new_file(content, out)
        else:
            sys.stdout.write(content)
    except NoEligibleReportsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (MarkdownError, NewFileError, OSError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "END",
    "START",
    "MarkdownError",
    "NoEligibleReportsError",
    "SourceReport",
    "exclusion_reasons",
    "main",
    "render_markdown",
    "replace_section",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
