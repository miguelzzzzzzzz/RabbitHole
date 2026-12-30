"""Equal-depth, document-level retrieval reporting for `arp eval` (M4).

The agent still sees the passage results of `search_corpus`. Every evaluation
mode issues its valid searches at the same configured `search_k`. After the
timed run, the evaluator repeats each successful search with the same query and
filters over the same backend, starting every mode at the same chunk depth and
doubling it until `k` unique documents are found or the index is exhausted.
The best-ranked chunk of a document wins. These scoring searches are not shown
to the policy, do not count as tool calls and are excluded from task latency.

Several searches in one task are merged round-robin by document rank. Failed,
refused and budget-stopped searches contribute no documents and are not
repeated. A task that made no search call is reported as `no_search`, not as
underfilled.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentic_research.agent.actions import Action, FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.policy import Decision, Policy
from agentic_research.agent.state import Budgets, RunState
from agentic_research.backends.base import BackendError, Passage, StoredDocument
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.eval.tasks import TaskSpec
from agentic_research.tools.base import ToolError
from agentic_research.tools.search import (
    MAX_SEARCH_K,
    SEARCH_CORPUS,
    SearchCorpusArgs,
    passage_mismatch,
)

DEFAULT_SEARCH_K: Final = 5
CANDIDATE_DEPTH: Final = 50


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RetrievalConfig(_Frozen):
    """Depth shared by every mode of a comparable evaluation."""

    search_k: int = Field(ge=1, le=MAX_SEARCH_K)
    scoring_k: int = Field(ge=1, le=MAX_SEARCH_K)
    initial_depth: int = Field(ge=1)
    max_depth: int = Field(ge=1)


class SearchRecord(_Frozen):
    """One search call: unique documents found by the scoring search."""

    step: int = Field(ge=0)
    status: Literal["ok", "not_completed", "scoring_error"]
    query: str | None
    filters: dict[str, str] | None
    depth: int = Field(ge=0)
    n_chunks: int = Field(ge=0)
    documents: tuple[str, ...]
    n_retrieved: int = Field(ge=0)
    underfilled: bool
    error: str | None = None


class TaskRetrieval(_Frozen):
    """Effective budgets and document-level retrieval of one scored task."""

    budgets: Budgets
    k: int = Field(ge=1, le=MAX_SEARCH_K)
    status: Literal["no_search", "searched"]
    searches: tuple[SearchRecord, ...]
    documents: tuple[str, ...]
    n_retrieved: int = Field(ge=0)
    #: True when the task made search calls and `n_retrieved < k`.
    underfilled: bool
    relevant_documents: tuple[str, ...]
    recall: float | None
    reciprocal_rank: float | None


class UnderfilledTask(_Frozen):
    task_id: str
    k: int
    n_retrieved: int


class RetrievalSummary(_Frozen):
    """Counts over scored rows. Flagged rows are never included."""

    n_searched: int
    n_no_search: int
    underfilled: tuple[UnderfilledTask, ...]
    n_underfilled_searches: int
    n_failed_searches: int
    #: Searched tasks with gold evidence documents; the means below use these.
    n_relevance_scored: int
    #: Searched tasks without gold evidence documents, excluded from the means.
    n_no_relevant: int
    mean_recall: float | None
    mean_reciprocal_rank: float | None


def retrieval_config(backend: RagEngineBackend, k: int) -> RetrievalConfig:
    max_depth = max(1, backend.chunk_count)
    initial = min(max(k, CANDIDATE_DEPTH), max_depth)
    return RetrievalConfig(search_k=k, scoring_k=k, initial_depth=initial, max_depth=max_depth)


class FixedDepthPolicy:
    """Set every valid `search_corpus` call of an evaluation policy to one `k`.

    The rewritten action is what the loop records, so the trace shows the depth
    used. Invalid arguments are left unchanged for the tool to reject.
    """

    def __init__(self, policy: Policy, k: int) -> None:
        self._policy = policy
        self._k = k

    async def next_action(self, state: RunState) -> ToolCall | FinalAnswer | GiveUp | Decision:
        raw = await self._policy.next_action(state)
        action: Action
        if isinstance(raw, Decision):
            action = raw.action
        elif isinstance(raw, ToolCall | FinalAnswer | GiveUp):
            action = raw
        else:
            # The loop reports an unknown action type as invalid.
            return raw
        if not isinstance(action, ToolCall) or action.tool != SEARCH_CORPUS:
            return raw
        try:
            parsed = SearchCorpusArgs.model_validate(action.args)
        except ValidationError:
            return raw
        if parsed.k == self._k:
            return raw
        changed = action.model_copy(update={"args": {**action.args, "k": self._k}})
        if isinstance(raw, Decision):
            return raw.model_copy(update={"action": changed})
        return changed


def _check_passages(backend: RagEngineBackend, passages: Sequence[Passage]) -> str | None:
    documents: dict[str, StoredDocument] = {}
    for passage in passages:
        document = documents.get(passage.doc_id)
        if document is None:
            try:
                document = backend.document(passage.doc_id)
            except BackendError as exc:
                return f"backend_inconsistent: {exc}"
            documents[passage.doc_id] = document
        problem = passage_mismatch(passage, document)
        if problem is not None:
            return f"backend_inconsistent: {problem}"
    return None


def _failed(
    step: int,
    k: int,
    status: Literal["not_completed", "scoring_error"],
    query: str | None,
    filters: dict[str, str] | None,
    error: str,
    depth: int = 0,
) -> SearchRecord:
    return SearchRecord(
        step=step,
        status=status,
        query=query,
        filters=filters,
        depth=depth,
        n_chunks=0,
        documents=(),
        n_retrieved=0,
        underfilled=k > 0,
        error=error,
    )


def search_documents(
    backend: RagEngineBackend,
    config: RetrievalConfig,
    args: SearchCorpusArgs,
    *,
    step: int = 0,
) -> SearchRecord:
    """Retrieve up to `scoring_k` unique documents, expanding chunk depth as needed."""
    k = config.scoring_k
    depth = config.initial_depth
    documents: dict[str, None] = {}
    while True:
        try:
            hits = backend.search(args.query, depth, args.filters)
        except BackendError as exc:
            return _failed(
                step, k, "scoring_error", args.query, args.filters, f"backend_error: {exc}", depth
            )
        if len(hits) > depth:
            return _failed(
                step,
                k,
                "scoring_error",
                args.query,
                args.filters,
                f"backend_inconsistent: {len(hits)} passages returned for depth {depth}",
                depth,
            )
        problem = _check_passages(backend, hits)
        if problem is not None:
            return _failed(step, k, "scoring_error", args.query, args.filters, problem, depth)
        # Keep documents found at an earlier depth: hybrid fusion can reorder
        # results when its candidate pool grows.
        for hit in hits:
            documents.setdefault(hit.doc_id, None)
        if len(documents) >= k or len(hits) < depth or depth >= config.max_depth:
            break
        depth = min(depth * 2, config.max_depth)
    selected = tuple(documents)[:k]
    return SearchRecord(
        step=step,
        status="ok",
        query=args.query,
        filters=args.filters,
        depth=depth,
        n_chunks=len(hits),
        documents=selected,
        n_retrieved=len(selected),
        underfilled=len(selected) < k,
    )


def _merge(searches: Sequence[SearchRecord], k: int) -> tuple[str, ...]:
    merged: dict[str, None] = {}
    for rank in range(k):
        for search in searches:
            if rank < len(search.documents):
                merged.setdefault(search.documents[rank], None)
                if len(merged) == k:
                    return tuple(merged)
    return tuple(merged)


def _scores(
    documents: Sequence[str], relevant: Sequence[str], searched: bool
) -> tuple[float | None, float | None]:
    if not searched or not relevant:
        return None, None
    gold = set(relevant)
    recall = len(gold.intersection(documents)) / len(gold)
    reciprocal = next(
        (1.0 / rank for rank, doc in enumerate(documents, start=1) if doc in gold), 0.0
    )
    return recall, reciprocal


def evaluate_retrieval(
    state: RunState,
    task: TaskSpec,
    budgets: Budgets,
    backend: RagEngineBackend,
    config: RetrievalConfig,
) -> TaskRetrieval:
    """Score the search calls of one accepted run at the configured document cut."""
    k = config.scoring_k
    searches: list[SearchRecord] = []
    for step in state.steps:
        action = step.action
        if not isinstance(action, ToolCall) or action.tool != SEARCH_CORPUS:
            continue
        result = step.result
        if result is not None and result.ok:
            args = SearchCorpusArgs.model_validate(action.args)
            searches.append(search_documents(backend, config, args, step=step.index))
            continue
        error: str
        if result is not None:
            tool_error: ToolError | None = result.error
            error = tool_error.reason if tool_error is not None else "tool_error"
        elif step.guardrail is not None:
            error = step.guardrail.code
        else:
            error = "budget_exhausted"
        query = action.args.get("query")
        searches.append(
            _failed(
                step.index,
                k,
                "not_completed",
                query if isinstance(query, str) else None,
                None,
                error,
            )
        )
    documents = _merge(searches, k)
    relevant = tuple(dict.fromkeys(span.doc_id(backend.corpus_id) for span in task.gold.evidence))
    searched = bool(searches)
    recall, reciprocal = _scores(documents, relevant, searched)
    return TaskRetrieval(
        budgets=budgets,
        k=k,
        status="searched" if searched else "no_search",
        searches=tuple(searches),
        documents=documents,
        n_retrieved=len(documents),
        underfilled=searched and len(documents) < k,
        relevant_documents=relevant,
        recall=recall,
        reciprocal_rank=reciprocal,
    )


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def summarize_retrieval(rows: Sequence[tuple[str, TaskRetrieval]]) -> RetrievalSummary:
    searched = [(task_id, r) for task_id, r in rows if r.status == "searched"]
    recalls = [r.recall for _, r in searched if r.recall is not None]
    reciprocal = [r.reciprocal_rank for _, r in searched if r.reciprocal_rank is not None]
    return RetrievalSummary(
        n_searched=len(searched),
        n_no_search=len(rows) - len(searched),
        underfilled=tuple(
            UnderfilledTask(task_id=task_id, k=r.k, n_retrieved=r.n_retrieved)
            for task_id, r in searched
            if r.underfilled
        ),
        n_underfilled_searches=sum(s.underfilled for _, r in searched for s in r.searches),
        n_failed_searches=sum(s.status != "ok" for _, r in searched for s in r.searches),
        n_relevance_scored=len(recalls),
        n_no_relevant=sum(not r.relevant_documents for _, r in searched),
        mean_recall=_mean(recalls),
        mean_reciprocal_rank=_mean(reciprocal),
    )


def retrieval_problems(r: TaskRetrieval, config: RetrievalConfig) -> bool:
    """Whether a recorded per-task retrieval disagrees with its own lists or the config."""
    k = config.scoring_k
    documents = _merge(r.searches, k)
    searched = bool(r.searches)
    recall, reciprocal = _scores(documents, r.relevant_documents, searched)
    for search in r.searches:
        if (
            search.n_retrieved != len(search.documents)
            or len(search.documents) > k
            or len(set(search.documents)) != len(search.documents)
            or search.underfilled != (search.n_retrieved < k)
            or (search.status != "ok" and (bool(search.documents) or search.error is None))
        ):
            return True
    return (
        r.k != k
        or config.search_k != k
        or r.status != ("searched" if searched else "no_search")
        or r.documents != documents
        or r.n_retrieved != len(documents)
        or r.underfilled != (searched and len(documents) < k)
        or len(set(r.relevant_documents)) != len(r.relevant_documents)
        or r.recall != recall
        or r.reciprocal_rank != reciprocal
    )


__all__ = [
    "DEFAULT_SEARCH_K",
    "FixedDepthPolicy",
    "RetrievalConfig",
    "RetrievalSummary",
    "SearchRecord",
    "TaskRetrieval",
    "UnderfilledTask",
    "evaluate_retrieval",
    "retrieval_config",
    "retrieval_problems",
    "search_documents",
    "summarize_retrieval",
]
