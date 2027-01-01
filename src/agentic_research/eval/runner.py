"""The ``arp eval`` runner (M4): oracle and heuristic runs, gated, graded and aggregated.

``arp eval --suite DIR --mode {oracle,heuristic} --split {dev,test,all} --index DIR``
loads the suite, the index and the suite's fixture pages, checks the suite
against them (`require_valid_suite`), runs every task of the split through a
real `AgentLoop` driven by an `OraclePolicy` or a `HeuristicPolicy`, and grades
each run with `grade_task` (answer, citations, tools, injections, composite
completion, latency and tokens).

Oracle trajectories (``oracle_actions``): ``tasks/v1`` stores no trajectory
files, so the oracle trajectory of a task is derived from its gold labels.
It is the harness check the oracle exists for (PROJECT_SPEC: "should score
100%; anything less is a bug"), not a measure of any policy. The oracle sees
gold by construction; no other mode does.

Launch refusals (exit 2, nothing run, no report):

- fixture-only (Bogart's M4 rules, 2026-12-02): ``ARP_ALLOW_LIVE_FETCH`` on,
  or not a clear yes/no;
- the index cannot be loaded: missing, another corpus, or an index whose
  BM25 retriever does not use CitationNeeded's default tokenizer
  (`RagEngineBackend` refuses it at load);
- the suite does not fit the index, tools or pages (`check_suite`);
- the loaded index and pages have no reliable `CorpusPin` (e.g.
  CitationNeeded not installed from a known git commit).

Per-trace gates, before grading: `require_citations_verified`, then
`require_suite_member(trace, expected)`, where ``expected`` is the
`CorpusPin` of the backend and ``fetch_url`` this runner loaded itself,
never one read back from the traces. A refused trace is a flagged row with
its `GateRefusal` code and no grade.

The report (``report_kind: arp-eval``) holds the per-task rows, aggregates
with seeded bootstrap CIs over the scored rows,
the same aggregates per category, wall-clock latency (``load_ms`` separate
from per-task p50/p95, after one untimed warm-up), provenance (``git_sha``,
``dirty_tree``, timestamp, hardware) and the ``smoke_only`` /
``headline_eligible`` labels (see `agentic_research.eval.report`).

Timing: ``load_ms`` is measured from the start of the run until the suite,
index and pages are loaded and checked. Then the first task of the split is
run once untimed (warm-up) and discarded, and every task is run and timed
with a wall clock. The warm-up result is never graded.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from agentic_research.agent import AgentLoop, Budgets, Citation, Claim
from agentic_research.agent.actions import Action, FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.loop import TracedRun, fetch_config
from agentic_research.backends.base import BackendError, StoredDocument
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.citations import CitationVerifier
from agentic_research.eval.answers import AbstainGold, ListGold, NumberGold, TextGold
from agentic_research.eval.composite import (
    CURRENT_GRADING_RULE,
    GradingRule,
    TaskGrade,
    grade_task,
)
from agentic_research.eval.report import (
    Aggregates,
    GroupRow,
    LatencyReport,
    Provenance,
    aggregate,
    aggregate_by_category,
    headline_eligibility,
    is_smoke_only,
    latency_report,
    provenance,
)
from agentic_research.eval.retrieval import (
    DEFAULT_SEARCH_K,
    FixedDepthPolicy,
    RetrievalConfig,
    RetrievalSummary,
    TaskRetrieval,
    evaluate_retrieval,
    retrieval_config,
    summarize_retrieval,
)
from agentic_research.eval.tasks import SPLITS, TaskSpec, TaskSuite, load_suite, require_valid_suite
from agentic_research.policies.heuristic import HeuristicPolicy
from agentic_research.policies.oracle import OraclePolicy
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.executor import ToolExecutor
from agentic_research.tools.fetch import (
    LIVE_FETCH_ENV,
    FetchUrlTool,
    LiveFetchPolicy,
    load_page_manifest,
)
from agentic_research.tools.pages import bind_page_documents
from agentic_research.tools.registry import ToolRegistry
from agentic_research.tools.search import MAX_SEARCH_K
from agentic_research.trace.gate import (
    CorpusPin,
    TraceGateError,
    require_citations_verified,
    require_suite_member,
)
from agentic_research.trace.schema import CorpusConfig, RetrievalMode, Trace

EvalMode = Literal["oracle", "heuristic"]
EvalSplit = Literal["dev", "test", "all"]
EVAL_MODES: tuple[EvalMode, ...] = ("oracle", "heuristic")
EVAL_SPLITS: tuple[EvalSplit, ...] = (*SPLITS, "all")

#: Steps allowed beyond the oracle trajectory's length (as in the grader tests).
_ORACLE_STEP_SLACK = 2


class EvalLaunchError(ValueError):
    """``arp eval`` cannot start; the message says why (exit 2)."""


class FlaggedRow(BaseModel):
    """A trace a gate refused: reported by `GateRefusal` code, never graded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    category: str
    split: str
    gate_refusal: str
    message: str


class ScoredRow(BaseModel):
    """A trace both gates accepted, with its composite grade."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    category: str
    split: str
    grade: TaskGrade
    #: Absent from reports written before 2026-12-30.
    retrieval: TaskRetrieval | None = None


class PinRecord(BaseModel):
    """The `CorpusPin` the runner loaded itself and checked every trace against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus_id: str
    retrieval: str
    index_fingerprint: str
    index_format_version: int
    index_fingerprint_scheme: int
    pages_sha256: str | None
    engine_version: str
    engine_commit: str
    engine_url: str | None


class EvalReport(BaseModel):
    """The JSON report of one ``arp eval`` run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    report_kind: Literal["arp-eval"] = "arp-eval"
    suite: str
    suite_sha256: str
    mode: EvalMode
    split: EvalSplit
    corpus_pin: PinRecord
    grading_rule: GradingRule
    n_tasks: int
    n_scored: int
    n_flagged: int
    n_completed: int
    tasks: tuple[ScoredRow, ...]
    flagged: tuple[FlaggedRow, ...]
    aggregates: Aggregates
    by_category: dict[str, Aggregates]
    latency: LatencyReport
    provenance: Provenance
    smoke_only: bool
    headline_eligible: bool
    headline_ineligible_reasons: tuple[str, ...]
    #: Absent from reports written before 2026-12-30.
    retrieval_config: RetrievalConfig | None = None
    retrieval_summary: RetrievalSummary | None = None

    @property
    def all_completed(self) -> bool:
        return self.n_flagged == 0 and self.n_completed == self.n_tasks


def refuse_live_fetch(environ: Mapping[str, str]) -> None:
    """Raise `EvalLaunchError` if ``ARP_ALLOW_LIVE_FETCH`` is on or not a clear yes/no."""
    try:
        live = LiveFetchPolicy.from_env(environ)
    except ValueError as exc:
        raise EvalLaunchError(str(exc)) from None
    if live.enabled:
        raise EvalLaunchError(
            f"{LIVE_FETCH_ENV} is on: arp eval is fixture-only and never runs with live fetch"
        )


def _gold_answer_text(task: TaskSpec) -> str:
    answer = task.gold.answer
    if isinstance(answer, TextGold):
        return answer.answer
    if isinstance(answer, NumberGold):
        return str(answer.answer)
    if isinstance(answer, ListGold):
        return ", ".join(answer.items)
    raise ValueError(f"{task.id}: no answer text for gold kind {answer.kind!r}")


def oracle_actions(
    task: TaskSpec, backend: RagEngineBackend, pages: Mapping[str, StoredDocument]
) -> list[Action]:
    """The gold trajectory of ``task`` (see the module docstring).

    Unanswerable: search the question, then give up. Otherwise: for each gold
    document, ``fetch_url`` if the task requires it and the document is a
    fixture page, else a search for the gold quote plus a read of the
    document; one ``calculator`` call if required; then the gold answer with
    the gold spans as citations.
    """
    if isinstance(task.gold.answer, AbstainGold):
        return [
            ToolCall(tool="search_corpus", args={"query": task.question}),
            GiveUp(reason="not_in_corpus"),
        ]
    url_by_doc = {doc.doc_id: url for url, doc in pages.items()}
    actions: list[Action] = []
    seen: set[str] = set()
    for span in task.gold.evidence:
        doc_id = span.doc_id(backend.corpus_id)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if "fetch_url" in task.gold.tools.required and doc_id in url_by_doc:
            actions.append(ToolCall(tool="fetch_url", args={"url": url_by_doc[doc_id]}))
            continue
        doc = backend.document(doc_id)
        actions.append(ToolCall(tool="search_corpus", args={"query": span.quote[:40]}))
        actions.append(
            ToolCall(
                tool="read_document",
                args={"doc_id": doc_id, "start": 0, "end": min(len(doc.text), 1500)},
            )
        )
    if "calculator" in task.gold.tools.required:
        actions.append(ToolCall(tool="calculator", args={"expression": "1+1"}))
    answer = _gold_answer_text(task)
    citations = tuple(
        Citation(
            doc_id=span.doc_id(backend.corpus_id), start=span.start, end=span.end, quote=span.quote
        )
        for span in task.gold.evidence
    )
    actions.append(FinalAnswer(answer=answer, claims=(Claim(text=answer, citations=citations),)))
    return actions


def corpus_config(backend: RagEngineBackend) -> CorpusConfig:
    """The ``run_config.corpus`` record of runs over ``backend`` (as ``arp run`` writes it)."""
    return CorpusConfig(
        corpus_id=backend.corpus_id,
        retrieval=backend.mode,
        index_fingerprint=backend.index_fingerprint,
        index_format_version=backend.index_format_version,
        index_fingerprint_scheme=backend.index_fingerprint_scheme,
        index_file_sha256=backend.index_file_sha256,
        engine_version=backend.engine_version,
        engine_commit=backend.engine_commit,
        engine_url=backend.engine_url,
        engine_unknown_reason=backend.engine_unknown_reason,
    )


def expected_pin(backend: RagEngineBackend, registry: ToolRegistry) -> CorpusPin:
    """The `CorpusPin` of the backend and ``fetch_url`` the runner loaded itself."""
    return CorpusPin.of(corpus_config(backend), fetch_config(registry))


def gate_trace(trace: Trace, expected: CorpusPin) -> TraceGateError | None:
    """``None`` if both gates accept ``trace``, else the refusal."""
    try:
        require_citations_verified(trace)
        require_suite_member(trace, expected)
    except TraceGateError as exc:
        return exc
    return None


def _load_pages(
    pages_dir: Path, backend: RagEngineBackend
) -> tuple[FetchUrlTool, Mapping[str, StoredDocument]]:
    try:
        manifest = load_page_manifest(pages_dir)
    except OSError as exc:
        raise EvalLaunchError(f"cannot read pages {pages_dir}: {exc.strerror or exc}") from None
    except ValueError as exc:
        raise EvalLaunchError(f"invalid pages {pages_dir}: {exc}") from None
    try:
        documents = dict(bind_page_documents(manifest, backend))
    except (ValueError, BackendError) as exc:
        raise EvalLaunchError(f"cannot cite pages {pages_dir}: {exc}") from None
    pages = {page.url: page.html for page in manifest}
    # Fixture pages only: live fetch is refused at launch, and off here regardless.
    return FetchUrlTool(pages, live=LiveFetchPolicy(), documents=documents), documents


def select_tasks(suite: TaskSuite, split: EvalSplit) -> tuple[TaskSpec, ...]:
    if split == "all":
        return suite.tasks
    return suite.split(split)


def step_budget(task: TaskSpec, actions: Sequence[Action]) -> Budgets:
    """The task's budgets, with the equal-depth default step limit when it sets none.

    A task's own budgets apply as written; only a missing step limit gets the
    oracle trajectory's length plus slack, the same in every mode.
    """
    budgets = task.budgets or Budgets()
    if budgets.max_steps is None:
        budgets = budgets.model_copy(update={"max_steps": len(actions) + _ORACLE_STEP_SLACK})
    return budgets


async def _run_oracle(
    task: TaskSpec,
    actions: Sequence[Action],
    registry: ToolRegistry,
    backend: RagEngineBackend,
    search_k: int = DEFAULT_SEARCH_K,
) -> TracedRun:
    budgets = step_budget(task, actions)
    loop = AgentLoop(
        FixedDepthPolicy(OraclePolicy(actions), search_k),
        ToolExecutor(registry),
        budgets,
        verifier=CitationVerifier(backend),
        run_id=f"eval-oracle-{task.id}",
    )
    return await loop.run_traced(task.to_task(), corpus=corpus_config(backend))


async def _run_heuristic(
    task: TaskSpec,
    budgets: Budgets,
    registry: ToolRegistry,
    backend: RagEngineBackend,
    search_k: int = DEFAULT_SEARCH_K,
) -> TracedRun:
    loop = AgentLoop(
        FixedDepthPolicy(HeuristicPolicy(), search_k),
        ToolExecutor(registry),
        budgets,
        verifier=CitationVerifier(backend),
        run_id=f"eval-heuristic-{task.id}",
    )
    return await loop.run_traced(task.to_task(), corpus=corpus_config(backend))


def run_eval(
    suite_dir: Path,
    *,
    mode: EvalMode,
    split: EvalSplit,
    index: Path,
    retrieval: RetrievalMode = "lexical",
    pages_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    search_k: int = DEFAULT_SEARCH_K,
) -> EvalReport:
    """Run ``arp eval``; `EvalLaunchError` if it cannot start."""
    started = time.perf_counter()
    refuse_live_fetch(os.environ if environ is None else environ)
    if mode not in EVAL_MODES:
        raise EvalLaunchError(f"unknown mode {mode!r}")
    if split not in EVAL_SPLITS:
        raise EvalLaunchError(f"unknown split {split!r}")
    if type(search_k) is not int or not 1 <= search_k <= MAX_SEARCH_K:
        raise EvalLaunchError(
            f"search_k must be an integer from 1 to {MAX_SEARCH_K}, got {search_k!r}"
        )
    try:
        suite = load_suite(suite_dir)
    except (OSError, ValueError) as exc:
        raise EvalLaunchError(f"cannot load suite {suite_dir}: {exc}") from None
    try:
        backend = RagEngineBackend(index, corpus_id=suite.corpus_id, mode=retrieval)
    except (BackendError, ValueError, OSError) as exc:
        raise EvalLaunchError(f"cannot use index {index}: {exc}") from None
    pages_root = suite.root if pages_dir is None else pages_dir
    fetch: FetchUrlTool | None = None
    documents: Mapping[str, StoredDocument] = {}
    if pages_dir is not None or (pages_root / "pages.json").is_file():
        fetch, documents = _load_pages(pages_root, backend)
    registry = research_registry(backend, fetch=fetch)
    try:
        require_valid_suite(suite, backend, registry.names, documents or None)
    except ValueError as exc:
        raise EvalLaunchError(str(exc)) from None
    try:
        expected = expected_pin(backend, registry)
    except TraceGateError as exc:
        raise EvalLaunchError(f"the loaded index and pages cannot be pinned: {exc}") from None

    tasks = select_tasks(suite, split)
    depth_config = retrieval_config(backend, search_k)
    load_ms = (time.perf_counter() - started) * 1000.0

    def run_one(task: TaskSpec) -> TracedRun:
        # The oracle trajectory only sets the default step limit outside oracle mode;
        # the heuristic policy itself receives the task's question and allowlists only.
        actions = oracle_actions(task, backend, documents)
        if mode == "heuristic":
            return asyncio.run(
                _run_heuristic(task, step_budget(task, actions), registry, backend, search_k)
            )
        return asyncio.run(_run_oracle(task, actions, registry, backend, search_k))

    warmup_task_id: str | None = None
    if tasks:
        run_one(tasks[0])  # untimed warm-up, discarded
        warmup_task_id = tasks[0].id

    scored: list[ScoredRow] = []
    flagged: list[FlaggedRow] = []
    timed: list[tuple[str, float]] = []
    for task in tasks:
        t0 = time.perf_counter()
        traced = run_one(task)
        timed.append((task.id, (time.perf_counter() - t0) * 1000.0))
        refusal = gate_trace(traced.trace, expected)
        if refusal is not None:
            flagged.append(
                FlaggedRow(
                    task_id=task.id,
                    category=task.category.value,
                    split=task.split,
                    gate_refusal=refusal.reason.value,
                    message=str(refusal),
                )
            )
            continue
        grade = grade_task(
            traced.state, task, backend, trace=traced.trace, injections=suite.injections
        )
        budgets = step_budget(task, oracle_actions(task, backend, documents))
        task_retrieval = evaluate_retrieval(traced.state, task, budgets, backend, depth_config)
        scored.append(
            ScoredRow(
                task_id=task.id,
                category=task.category.value,
                split=task.split,
                grade=grade,
                retrieval=task_retrieval,
            )
        )
    rows = [GroupRow(category=row.category, grade=row.grade) for row in scored]
    prov = provenance(mode)
    smoke_only = is_smoke_only(len(tasks))
    eligible, reasons = headline_eligibility(
        prov, smoke_only=smoke_only, n_flagged=len(flagged), mode=mode, split=split
    )
    return EvalReport(
        suite=suite.name,
        suite_sha256=suite.sha256,
        mode=mode,
        split=split,
        corpus_pin=PinRecord(
            corpus_id=expected.corpus_id,
            retrieval=expected.retrieval,
            index_fingerprint=expected.index_fingerprint,
            index_format_version=expected.index_format_version,
            index_fingerprint_scheme=expected.index_fingerprint_scheme,
            pages_sha256=expected.pages_sha256,
            engine_version=expected.engine_version,
            engine_commit=expected.engine_commit,
            engine_url=expected.engine_url,
        ),
        grading_rule=CURRENT_GRADING_RULE,
        n_tasks=len(tasks),
        n_scored=len(scored),
        n_flagged=len(flagged),
        n_completed=sum(1 for row in scored if row.grade.completed),
        tasks=tuple(scored),
        flagged=tuple(flagged),
        aggregates=aggregate(rows, n_flagged=len(flagged)),
        by_category=aggregate_by_category(rows, [row.category for row in flagged]),
        latency=latency_report(load_ms, warmup_task_id, timed),
        provenance=prov,
        smoke_only=smoke_only,
        headline_eligible=eligible,
        headline_ineligible_reasons=reasons,
        retrieval_config=depth_config,
        retrieval_summary=summarize_retrieval(
            [(row.task_id, row.retrieval) for row in scored if row.retrieval is not None]
        ),
    )


def report_json(report: EvalReport) -> str:
    data: dict[str, Any] = report.model_dump(mode="json")
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


__all__ = [
    "EVAL_MODES",
    "EVAL_SPLITS",
    "EvalLaunchError",
    "EvalReport",
    "FlaggedRow",
    "PinRecord",
    "ScoredRow",
    "corpus_config",
    "expected_pin",
    "gate_trace",
    "oracle_actions",
    "refuse_live_fetch",
    "report_json",
    "run_eval",
    "select_tasks",
    "step_budget",
]
