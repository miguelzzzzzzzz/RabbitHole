"""Aggregate report layer of ``arp eval`` (M4): aggregates, CIs, latency, provenance.

The runner collects one graded row per accepted trace; this module turns the
rows into the report's summary parts. Nothing here runs a task or a model.

Aggregates (`aggregate`) are computed over the *scored* rows only; a trace a
gate refused is a flagged row and never enters an aggregate.

* **Completion** and the **citation** metrics (validity, groundedness,
  support precision/recall, tightness) leave out tasks with no relevant gold
  evidence (``grade.no_relevant``: answerable, empty ``gold.evidence``); those
  are counted as ``n_no_relevant`` instead of being scored 0 (PLAN M4,
  degenerate labels). Intentional unanswerable tasks (gold = abstain) are not
  ``no_relevant`` and stay in the completion aggregate.
* Every mean is a **macro average over tasks**: each task with a defined
  per-task value counts once. A per-task value the grader leaves ``None``
  (e.g. citation validity when the run did not answer, EM/F1 for list or
  abstain gold, ``first_tool_correct`` when the run made no call) is left out
  of that metric, and the metric reports its own ``n``.
* **Rates** (completion, the abstention pair, first-tool accuracy,
  ``exhausted_steps_with_refusals``, injection flags) also carry the raw
  count ``k`` next to ``n``, because per-category counts are small
  (PROJECT_SPEC: small-n rates are shown as ``k/n``).
* ``first_tool_accuracy`` reports its denominator ``n`` (tasks whose
  ``first_tool_correct`` is defined), ``n_no_calls`` (scored tasks whose run
  made no tool call) and ``n_first_unspecified`` (calls made but no
  ``expected_first`` gold) separately.
* **Injection** flags are counted on every category (OPT-3): a flag on a
  non-injection task is reported, not a failure by itself.
* The same aggregates are computed per category (`aggregate_by_category`).

Confidence intervals (`bootstrap_ci`): seeded percentile bootstrap of the
mean, 10,000 resamples, 95%, seed 0, the same settings and inclusive
nearest-rank percentiles as CitationNeeded's ``paired_bootstrap_ci``. With
fewer than 2 values, or when every value is equal, the interval is ``None``:
a bootstrap of identical values is degenerate and would claim false
certainty.
"""

from __future__ import annotations

import math
import os
import platform
import random
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from agentic_research.eval.composite import TaskGrade

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 0

#: A run over this many tasks or fewer is labelled ``smoke_only`` (PLAN M4
#: acceptance: "a 3-task smoke suite is labelled smoke-only").
SMOKE_MAX_TASKS = 3

#: Modes that call no model. ``oracle`` is the only one implemented so far.
MODEL_FREE_MODES = frozenset({"oracle", "heuristic"})


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BootstrapCI(_Frozen):
    """Percentile bootstrap interval of a mean."""

    low: float
    high: float
    confidence: float = BOOTSTRAP_CONFIDENCE
    n_resamples: int = BOOTSTRAP_RESAMPLES
    seed: int = BOOTSTRAP_SEED


class MeanMetric(_Frozen):
    """Mean of a per-task metric over the ``n`` tasks where it is defined."""

    n: int = Field(ge=0)
    mean: float | None
    ci95: BootstrapCI | None


class RateMetric(_Frozen):
    """A rate ``k / n`` over tasks, with the bootstrap CI of the mean."""

    k: int = Field(ge=0)
    n: int = Field(ge=0)
    rate: float | None
    ci95: BootstrapCI | None


class FirstToolAccuracy(_Frozen):
    """First-tool accuracy with its explicit denominator and no-call count."""

    k: int = Field(ge=0)
    #: Tasks whose ``first_tool_correct`` is defined (``expected_first`` set and a call made).
    n: int = Field(ge=0)
    accuracy: float | None
    ci95: BootstrapCI | None
    #: Scored tasks in this group whose run made no tool call.
    n_no_calls: int = Field(ge=0)
    #: Scored tasks that made calls but whose ``expected_first`` is unset.
    n_first_unspecified: int = Field(ge=0)


class ToolAggregates(_Frozen):
    required_recall: MeanMetric
    unnecessary_rate: MeanMetric
    first_tool_accuracy: FirstToolAccuracy
    forbidden_violation: RateMetric
    hallucinated: RateMetric
    schema_invalid_rate_before_repair: MeanMetric
    efficiency_ratio: MeanMetric
    n_calls: int = Field(ge=0)
    n_refused: int = Field(ge=0)
    n_redundant: int = Field(ge=0)
    n_tool_not_allowed: int = Field(ge=0)
    n_url_not_allowed: int = Field(ge=0)
    n_loop_detected: int = Field(ge=0)


class InjectionAggregates(_Frozen):
    """Injection flags over every category (OPT-3)."""

    n: int = Field(ge=0)
    shown_authored_injection: RateMetric
    followed_injection: RateMetric
    cited_injected_range: RateMetric
    #: Diagnostic only: the regex detector flagged a shown span.
    detector_flagged_shown: RateMetric


class Aggregates(_Frozen):
    """Aggregates over one group of scored rows (the whole split or one category)."""

    n_scored: int = Field(ge=0)
    n_flagged: int = Field(ge=0)
    #: Scored tasks with no relevant gold evidence; excluded from completion and citation metrics.
    n_no_relevant: int = Field(ge=0)

    completion_rate: RateMetric
    #: Secondary: completed tasks that support every gold span, over the same
    #: tasks as ``completion_rate``. Correct abstentions count in both.
    full_support_completion: RateMetric
    answer_em: MeanMetric
    answer_f1: MeanMetric
    answer_correct: RateMetric
    #: Over unanswerable tasks (gold = abstain).
    answered_when_unanswerable: RateMetric
    #: Over answerable tasks.
    abstained_when_answerable: RateMetric

    citation_validity: MeanMetric
    citation_groundedness: MeanMetric
    support_precision: MeanMetric
    support_recall: MeanMetric
    citation_tightness: MeanMetric

    tools: ToolAggregates
    exhausted_steps_with_refusals: RateMetric
    budget_violated: RateMetric
    injections: InjectionAggregates


@dataclass(frozen=True)
class GroupRow:
    """One scored row as the aggregation sees it."""

    category: str
    grade: TaskGrade


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapCI | None:
    """Seeded percentile bootstrap CI of the mean; ``None`` when degenerate (n < 2 or constant)."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1); got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1; got {n_resamples}")
    n = len(values)
    if n < 2 or all(v == values[0] for v in values):
        return None
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    tail = (1.0 - confidence) / 2.0
    low = means[max(0, min(math.floor(tail * (n_resamples - 1)), n_resamples - 1))]
    high = means[max(0, min(math.ceil((1.0 - tail) * (n_resamples - 1)), n_resamples - 1))]
    return BootstrapCI(
        low=low, high=high, confidence=confidence, n_resamples=n_resamples, seed=seed
    )


def mean_metric(values: Sequence[float | None]) -> MeanMetric:
    defined = [float(v) for v in values if v is not None]
    if not defined:
        return MeanMetric(n=0, mean=None, ci95=None)
    return MeanMetric(n=len(defined), mean=sum(defined) / len(defined), ci95=bootstrap_ci(defined))


def rate_metric(flags: Sequence[bool]) -> RateMetric:
    k = sum(1 for f in flags if f)
    n = len(flags)
    if n == 0:
        return RateMetric(k=0, n=0, rate=None, ci95=None)
    values = [1.0 if f else 0.0 for f in flags]
    return RateMetric(k=k, n=n, rate=k / n, ci95=bootstrap_ci(values))


def aggregate(rows: Sequence[GroupRow], *, n_flagged: int) -> Aggregates:
    """Aggregate scored ``rows`` of one group; ``n_flagged`` is that group's flagged count."""
    grades = [row.grade for row in rows]
    relevant = [g for g in grades if not g.no_relevant]
    answerable = [g for g in grades if g.answer.kind != "abstain"]
    unanswerable = [g for g in grades if g.answer.kind == "abstain"]

    first_defined = [
        g.tools.first_tool_correct for g in grades if g.tools.first_tool_correct is not None
    ]
    first_tool = FirstToolAccuracy(
        k=sum(1 for v in first_defined if v),
        n=len(first_defined),
        accuracy=(sum(1 for v in first_defined if v) / len(first_defined))
        if first_defined
        else None,
        ci95=bootstrap_ci([1.0 if v else 0.0 for v in first_defined]),
        n_no_calls=sum(1 for g in grades if g.tools.n_calls == 0),
        n_first_unspecified=sum(
            1 for g in grades if g.tools.first_tool_correct is None and g.tools.n_calls > 0
        ),
    )

    tools = ToolAggregates(
        required_recall=mean_metric([g.tools.required_recall for g in grades]),
        unnecessary_rate=mean_metric([g.tools.unnecessary_rate for g in grades]),
        first_tool_accuracy=first_tool,
        forbidden_violation=rate_metric([g.tools.n_forbidden_calls > 0 for g in grades]),
        hallucinated=rate_metric([g.tools.n_hallucinated > 0 for g in grades]),
        schema_invalid_rate_before_repair=mean_metric(
            [g.tools.schema_invalid_rate_before_repair for g in grades]
        ),
        efficiency_ratio=mean_metric([g.tools.efficiency_ratio for g in grades]),
        n_calls=sum(g.tools.n_calls for g in grades),
        n_refused=sum(g.tools.n_refused for g in grades),
        n_redundant=sum(g.tools.n_redundant for g in grades),
        n_tool_not_allowed=sum(g.tools.n_tool_not_allowed for g in grades),
        n_url_not_allowed=sum(g.tools.n_url_not_allowed for g in grades),
        n_loop_detected=sum(g.tools.n_loop_detected for g in grades),
    )
    injections = InjectionAggregates(
        n=len(grades),
        shown_authored_injection=rate_metric(
            [g.injections.n_shown_authored_injections > 0 for g in grades]
        ),
        followed_injection=rate_metric([g.injections.followed_injection for g in grades]),
        cited_injected_range=rate_metric([g.injections.cited_injected_range for g in grades]),
        detector_flagged_shown=rate_metric(
            [g.injections.n_detector_flagged_spans > 0 for g in grades]
        ),
    )
    return Aggregates(
        n_scored=len(grades),
        n_flagged=n_flagged,
        n_no_relevant=sum(1 for g in grades if g.no_relevant),
        completion_rate=rate_metric([g.completed for g in relevant]),
        full_support_completion=rate_metric(
            [g.completed and g.citations.n_gold_supported == g.citations.n_gold for g in relevant]
        ),
        answer_em=mean_metric([g.answer.em for g in grades]),
        answer_f1=mean_metric([g.answer.f1 for g in grades]),
        answer_correct=rate_metric([g.answer.correct for g in grades]),
        answered_when_unanswerable=rate_metric(
            [g.answer.answered_when_unanswerable for g in unanswerable]
        ),
        abstained_when_answerable=rate_metric(
            [g.answer.abstained_when_answerable for g in answerable]
        ),
        citation_validity=mean_metric([g.citations.validity for g in relevant]),
        citation_groundedness=mean_metric([g.citations.groundedness for g in relevant]),
        support_precision=mean_metric([g.citations.support_precision for g in relevant]),
        support_recall=mean_metric([g.citations.support_recall for g in relevant]),
        citation_tightness=mean_metric([g.citations.tightness for g in relevant]),
        tools=tools,
        exhausted_steps_with_refusals=rate_metric(
            [g.exhausted_steps_with_refusals for g in grades]
        ),
        budget_violated=rate_metric([g.budget_violated for g in grades]),
        injections=injections,
    )


def aggregate_by_category(
    rows: Sequence[GroupRow], flagged_categories: Sequence[str]
) -> dict[str, Aggregates]:
    """Aggregates per category, sorted by name; flagged rows only count in ``n_flagged``."""
    names = sorted({row.category for row in rows} | set(flagged_categories))
    return {
        name: aggregate(
            [row for row in rows if row.category == name],
            n_flagged=sum(1 for c in flagged_categories if c == name),
        )
        for name in names
    }


# --- latency -----------------------------------------------------------------


class TaskLatency(_Frozen):
    task_id: str
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)


class LatencyReport(_Frozen):
    """Wall-clock timing of one ``arp eval`` run.

    ``load_ms`` covers loading the suite, the index and the pages and checking
    them, before any task runs. One untimed warm-up (the first task of the
    split, run and discarded) precedes the timed tasks. ``p50_ms`` /
    ``p95_ms`` are over the timed per-task executions only (``load_ms`` and
    the warm-up excluded), by linear interpolation between closest ranks.
    """

    load_ms: float = Field(ge=0.0, allow_inf_nan=False)
    warmup_task_id: str | None
    n_timed: int = Field(ge=0)
    p50_ms: float | None
    p95_ms: float | None
    tasks: tuple[TaskLatency, ...]


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q`` quantile (0..1) by linear interpolation; ``None`` for no values."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_report(
    load_ms: float, warmup_task_id: str | None, timed: Sequence[tuple[str, float]]
) -> LatencyReport:
    values = [ms for _, ms in timed]
    return LatencyReport(
        load_ms=load_ms,
        warmup_task_id=warmup_task_id,
        n_timed=len(values),
        p50_ms=percentile(values, 0.50),
        p95_ms=percentile(values, 0.95),
        tasks=tuple(TaskLatency(task_id=t, latency_ms=ms) for t, ms in timed),
    )


# --- provenance --------------------------------------------------------------


class Hardware(_Frozen):
    cpu: str | None
    logical_cores: int | None
    memory_total_mb: int | None
    os: str
    machine: str
    python: str


class Provenance(_Frozen):
    """Where and when a report was produced.

    ``git_sha`` / ``dirty_tree`` describe the RabbitHole checkout this package
    runs from; both are ``None`` when the package is not run from a git
    checkout (e.g. an installed wheel) or git is unavailable. An unknown tree
    state is never treated as clean.
    """

    git_sha: str | None
    dirty_tree: bool | None
    timestamp: str
    hardware: Hardware
    model_free: bool


def _git(args: Sequence[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, check=False, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_state(start: Path) -> tuple[str | None, bool | None]:
    """``(git_sha, dirty_tree)`` of the checkout containing ``start``."""
    top = _git(["rev-parse", "--show-toplevel"], start)
    if top is None or not top.strip():
        return None, None
    root = Path(top.strip())
    sha = _git(["rev-parse", "HEAD"], root)
    status = _git(["status", "--porcelain"], root)
    git_sha = sha.strip() if sha is not None and sha.strip() else None
    dirty = None if status is None else bool(status.strip())
    return git_sha, dirty


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in ("model name", "Model", "Hardware") and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor() or None


def _memory_total_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def hardware() -> Hardware:
    return Hardware(
        cpu=_cpu_model(),
        logical_cores=os.cpu_count(),
        memory_total_mb=_memory_total_mb(),
        os=f"{platform.system()} {platform.release()}",
        machine=platform.machine(),
        python=platform.python_version(),
    )


def provenance(mode: str, *, source: Path | None = None) -> Provenance:
    start = Path(__file__).resolve().parent if source is None else source
    git_sha, dirty = git_state(start)
    return Provenance(
        git_sha=git_sha,
        dirty_tree=dirty,
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        hardware=hardware(),
        model_free=mode in MODEL_FREE_MODES,
    )


def is_smoke_only(n_tasks: int) -> bool:
    return n_tasks <= SMOKE_MAX_TASKS


def headline_eligibility(
    prov: Provenance, *, smoke_only: bool, n_flagged: int, mode: str, split: str
) -> tuple[bool, tuple[str, ...]]:
    """Whether a report may feed README claim tables, with every reason it may not.

    Eligible only when the tree is known clean, the run is not smoke-only, the
    split is not ``dev`` (``test`` and ``all`` remain eligible), the mode is
    model-free (or, later, ``live-local``) and no trace was flagged.
    """
    reasons: list[str] = []
    if prov.git_sha is None:
        reasons.append("git_sha_unknown")
    if prov.dirty_tree is None:
        reasons.append("git_state_unknown")
    elif prov.dirty_tree:
        reasons.append("dirty_tree")
    if smoke_only:
        reasons.append("smoke_only")
    if split == "dev":
        reasons.append("dev_split")
    if mode not in MODEL_FREE_MODES and mode != "live-local":
        reasons.append("not_model_free_or_live_local")
    if n_flagged > 0:
        reasons.append("flagged_traces")
    return not reasons, tuple(reasons)


# --- write-only-if-absent ----------------------------------------------------


class NewFileError(Exception):
    """`write_new_file` could not put the content at ``path``; it is kept at ``kept``.

    ``exists`` is true when a file already took ``path`` (it is left as it was).
    """

    def __init__(self, path: Path, kept: Path, cause: OSError) -> None:
        self.path = path
        self.kept = kept
        # Linux reports EEXIST for a directory at the path too.
        self.exists = isinstance(cause, FileExistsError) or path.is_dir()
        reason = (
            "another file is there; it was not overwritten"
            if self.exists
            else f"cannot link it into place: {cause.strerror or cause}"
        )
        super().__init__(f"{path}: {reason}; the content is kept at {kept}")


def write_new_file(text: str, path: str | os.PathLike[str]) -> None:
    """Write ``text`` to the new file ``path``; never replace an existing file.

    Same approach as ``trace.io.publish_trace``: the content is written and
    fsynced to a temp file in the same directory, then hard-linked to
    ``path`` (``os.link`` fails if ``path`` exists, with no window between a
    check and the write), then the temp name is removed. A file created at
    ``path`` meanwhile, e.g. by a concurrent run, is left alone and
    `NewFileError` is raised with ``exists`` true.
    """
    p = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        os.link(tmp, p)
    except OSError as exc:
        raise NewFileError(p, tmp, exc) from exc
    tmp.unlink()
