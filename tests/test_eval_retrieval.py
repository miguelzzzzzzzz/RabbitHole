"""Equal-depth document retrieval: deduplication, shortfalls and comparable reports."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from agentic_research.agent.actions import FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.loop import AgentLoop, TracedRun
from agentic_research.agent.policy import Decision, Policy
from agentic_research.agent.state import Budgets, RunState, StepRecord, Task
from agentic_research.backends.base import BackendError, Passage, make_doc_id
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.cli import main
from agentic_research.eval import runner as runner_module
from agentic_research.eval.markdown import MarkdownError, SourceReport, render_markdown
from agentic_research.eval.retrieval import (
    FixedDepthPolicy,
    TaskRetrieval,
    evaluate_retrieval,
    retrieval_config,
    search_documents,
)
from agentic_research.eval.runner import EvalLaunchError, EvalMode, EvalReport, run_eval
from agentic_research.eval.tasks import load_suite
from agentic_research.tools.base import ErrorClass, ToolError, ToolResult
from agentic_research.tools.search import SearchCorpusArgs
from rag_index import build_index

CORPUS = "depth-fixture"
LONG_QUOTE = "Quasar observatory recorded star number 0."
SHORT_QUOTE = "Zebracorn lives alone."
SECOND = "Quasar observatory also measured the second distant planet during winter."


def _task(
    task_id: str,
    question: str,
    evidence: list[tuple[str, str]],
    *,
    category: str = "lookup",
    calculator: bool = False,
) -> dict[str, Any]:
    docs = _documents()
    tool = "calculator" if calculator else "search_corpus"
    answer: dict[str, Any] = (
        {"kind": "abstain"} if category == "unanswerable" else {"kind": "text", "answer": "quasar"}
    )
    return {
        "id": task_id,
        "version": 1,
        "category": category,
        "split": "test",
        "question": question,
        "gold": {
            "answer": answer,
            "evidence": [
                {
                    "source": source,
                    "start": docs[source].index(quote),
                    "end": docs[source].index(quote) + len(quote),
                    "quote": quote,
                }
                for source, quote in evidence
            ],
            "tools": {
                "required": [tool],
                "acceptable_sets": [[tool, "read_document"], [tool]],
                "expected_first": tool,
            },
            "min_calls": 1,
        },
    }


def _documents() -> dict[str, str]:
    # More than 100 chunks of one document precede the other documents.
    long = " ".join(f"Quasar observatory recorded star number {i}." for i in range(800))
    return {
        "a-long.md": long,
        "b-second.md": SECOND,
        "c-third.md": "Quasar observatory published a third catalogue in spring.",
        "d-fourth.md": "Quasar observatory closed the fourth building after summer.",
        "e-unique.md": SHORT_QUOTE,
    }


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("depth")
    suite = tmp / "suite"
    corpus = suite / "corpus"
    corpus.mkdir(parents=True)
    for name, text in _documents().items():
        (corpus / name).write_text(text, encoding="utf-8")
    tasks = [
        _task("multi", "Quasar observatory?", [("a-long.md", LONG_QUOTE)]),
        _task("short", "Zebracorn?", [("e-unique.md", SHORT_QUOTE)]),
        _task("empty", "Xylograph unknown?", [], category="unanswerable"),
        _task("calculate", "What is 1+1?", [], calculator=True, category="compute"),
    ]
    (suite / "suite.yaml").write_text(
        yaml.safe_dump({"suite": "depth", "corpus_id": CORPUS}), encoding="utf-8"
    )
    (suite / "test.yaml").write_text(yaml.safe_dump({"tasks": tasks}), encoding="utf-8")
    index = build_index(corpus, tmp / "index", CORPUS)
    return suite, index


@pytest.fixture(autouse=True)
def _live_fetch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)


def _run(
    fixture: tuple[Path, Path], mode: EvalMode = "oracle", *, k: int = 3, retrieval: str = "lexical"
) -> EvalReport:
    suite, index = fixture
    return run_eval(
        suite,
        mode=mode,
        split="test",
        index=index,
        search_k=k,
        retrieval=cast(Any, retrieval),
    )


def _row(report: EvalReport, task_id: str) -> TaskRetrieval:
    row = next(row for row in report.tasks if row.task_id == task_id)
    assert row.retrieval is not None
    return row.retrieval


def _clean(report: EvalReport, name: str) -> SourceReport:
    clean = report.model_copy(
        update={
            "provenance": report.provenance.model_copy(
                update={"git_sha": "a" * 40, "dirty_tree": False}
            ),
            "headline_eligible": True,
            "headline_ineligible_reasons": (),
        }
    )
    return SourceReport(Path(f"{name}.json"), clean)


def _backend(fixture: tuple[Path, Path]) -> RagEngineBackend:
    return RagEngineBackend(fixture[1], corpus_id=CORPUS, mode="lexical")


def _id(source: str) -> str:
    return make_doc_id(CORPUS, source)


@pytest.fixture(scope="module")
def reports(fixture: tuple[Path, Path]) -> dict[str, EvalReport]:
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)
        modes: tuple[EvalMode, ...] = ("oracle", "heuristic")
        return {mode: _run(fixture, mode) for mode in modes}


@pytest.mark.parametrize("retrieval", ["lexical", "hybrid"])
def test_every_mode_scores_the_same_unique_document_cut(
    fixture: tuple[Path, Path], retrieval: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = RagEngineBackend(fixture[1], corpus_id=CORPUS, mode=cast(Any, retrieval))
    first = backend.search("Quasar observatory", 3)
    assert [p.source for p in first] == ["a-long.md"] * 3
    assert len({p.doc_id for p in backend.search("Quasar observatory", 50)}) == 1

    agent_calls: list[tuple[str, int]] = []
    original = AgentLoop.run_traced

    async def capture(self: AgentLoop, *args: Any, **kwargs: Any) -> TracedRun:
        traced = await original(self, *args, **kwargs)
        for step in traced.state.steps:
            action = step.action
            if isinstance(action, ToolCall) and action.tool == "search_corpus":
                assert step.result is not None and step.result.output is not None
                agent_calls.append((action.tool, len(step.result.output["passages"])))
        return traced

    monkeypatch.setattr(AgentLoop, "run_traced", capture)
    oracle = _run(fixture, "oracle", retrieval=retrieval)
    heuristic = _run(fixture, "heuristic", retrieval=retrieval)
    assert oracle.n_flagged == heuristic.n_flagged == 0
    assert oracle.retrieval_config == heuristic.retrieval_config
    assert oracle.retrieval_config is not None
    assert oracle.retrieval_config.search_k == oracle.retrieval_config.scoring_k == 3

    for report in (oracle, heuristic):
        multi = _row(report, "multi")
        assert multi.k == 3
        assert multi.n_retrieved == 3
        assert not multi.underfilled
        assert len(set(multi.documents)) == 3
        assert multi.documents[0] == _id("a-long.md")
        assert set(multi.documents) <= {
            _id(name) for name in ("a-long.md", "b-second.md", "c-third.md", "d-fourth.md")
        }
        assert multi.searches[0].depth >= 100
        assert multi.recall == 1.0
        assert multi.reciprocal_rank == 1.0
        calc = _row(report, "calculate")
        assert calc.status == "no_search" and calc.n_retrieved == 0 and not calc.underfilled
    full = [calls for _, calls in agent_calls if calls == 3]
    assert full and max(calls for _, calls in agent_calls) == 3
    text = render_markdown([_clean(oracle, "oracle"), _clean(heuristic, "heuristic")])
    assert "Search k: 3; scoring k: 3 unique documents" in text


def test_shortfalls_are_reported_per_task(
    reports: dict[str, EvalReport],
) -> None:
    oracle = reports["oracle"]
    short = _row(oracle, "short")
    assert short.documents == (_id("e-unique.md"),)
    assert (short.k, short.n_retrieved, short.underfilled) == (3, 1, True)
    empty = _row(oracle, "empty")
    assert (empty.status, empty.n_retrieved, empty.underfilled) == ("searched", 0, True)
    assert empty.recall is None and empty.reciprocal_rank is None
    summary = oracle.retrieval_summary
    assert summary is not None
    assert [(u.task_id, u.n_retrieved, u.k) for u in summary.underfilled] == [
        ("short", 1, 3),
        ("empty", 0, 3),
    ]
    assert (summary.n_searched, summary.n_no_search) == (3, 1)
    assert (summary.n_relevance_scored, summary.n_no_relevant) == (2, 1)
    assert summary.mean_recall == 1.0

    heuristic = reports["heuristic"].retrieval_summary
    assert heuristic is not None
    assert [(u.task_id, u.n_retrieved) for u in heuristic.underfilled] == [
        ("short", 1),
        ("empty", 0),
    ]
    text = render_markdown([_clean(oracle, "oracle"), _clean(reports["heuristic"], "heuristic")])
    assert "| Tasks with n_retrieved < k | 2/3 | 2/3 |" in text
    assert "short (1/3), empty (0/3)" in text


def test_cli_sets_k_and_prints_underfilled_tasks(
    fixture: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    suite, index = fixture
    args = [
        "eval",
        "--suite",
        str(suite),
        "--mode",
        "heuristic",
        "--split",
        "test",
        "--index",
        str(index),
        "--search-k",
        "2",
    ]
    assert main(args) == 1  # the fixture's text answers are intentionally not all completed
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["retrieval_config"]["search_k"] == 2
    rows = {row["task_id"]: row["retrieval"] for row in report["tasks"]}
    assert rows["multi"]["n_retrieved"] == 2
    assert "underfilled short: n_retrieved 1 < k 2" in captured.err

    for bad in ("0", "51", "abc"):
        with pytest.raises(SystemExit) as exc:
            main([*args[:-1], bad])
        assert exc.value.code == 2


@pytest.mark.parametrize("bad", [0, 51, True, 2.5])
def test_invalid_k_is_refused_before_loading(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(EvalLaunchError, match="search_k must be"):
        run_eval(tmp_path / "missing", mode="oracle", split="all", index=tmp_path, search_k=bad)


def _replace_retrieval(report: EvalReport, task_id: str, **updates: Any) -> EvalReport:
    rows = []
    for row in report.tasks:
        if row.task_id == task_id:
            assert row.retrieval is not None
            row = row.model_copy(update={"retrieval": row.retrieval.model_copy(update=updates)})
        rows.append(row)
    return report.model_copy(update={"tasks": tuple(rows)})


def test_comparison_refuses_different_depth_budgets_and_legacy_mix(
    fixture: tuple[Path, Path], reports: dict[str, EvalReport]
) -> None:
    oracle = reports["oracle"]
    heuristic = reports["heuristic"]
    other = _run(fixture, "heuristic", k=2)
    with pytest.raises(MarkdownError, match="retrieval_config"):
        render_markdown([_clean(oracle, "a"), _clean(other, "b")])

    budgets = _row(heuristic, "multi").budgets.model_copy(update={"max_tool_calls": 9})
    changed = _replace_retrieval(heuristic, "multi", budgets=budgets)
    with pytest.raises(MarkdownError, match="budgets"):
        render_markdown([_clean(oracle, "a"), _clean(changed, "b")])

    legacy = heuristic.model_copy(
        update={
            "retrieval_config": None,
            "retrieval_summary": None,
            "tasks": tuple(row.model_copy(update={"retrieval": None}) for row in heuristic.tasks),
        }
    )
    assert "Retrieval after document deduplication" not in render_markdown([_clean(legacy, "old")])
    with pytest.raises(MarkdownError, match="retrieval_config"):
        render_markdown([_clean(oracle, "a"), _clean(legacy, "old")])


@pytest.mark.parametrize(
    "updates",
    [
        {"n_retrieved": 0},
        {"underfilled": True},
        {"k": 2},
        {"documents": ()},
        {"recall": 0.0},
    ],
)
def test_markdown_refuses_inconsistent_task_retrieval(
    reports: dict[str, EvalReport], updates: dict[str, Any]
) -> None:
    changed = _replace_retrieval(reports["oracle"], "multi", **updates)
    with pytest.raises(MarkdownError, match="retrieval of task multi"):
        render_markdown([_clean(changed, "a")])


def test_markdown_refuses_inconsistent_summaries_and_missing_data(
    reports: dict[str, EvalReport],
) -> None:
    oracle = reports["oracle"]
    assert oracle.retrieval_summary is not None
    hidden = oracle.model_copy(
        update={
            "retrieval_summary": oracle.retrieval_summary.model_copy(update={"underfilled": ()})
        }
    )
    with pytest.raises(MarkdownError, match="retrieval summary"):
        render_markdown([_clean(hidden, "a")])

    missing = oracle.model_copy(update={"retrieval_config": None})
    with pytest.raises(MarkdownError, match="retrieval config missing"):
        render_markdown([_clean(missing, "a")])

    rows = list(oracle.tasks)
    rows[0] = rows[0].model_copy(update={"retrieval": None})
    with pytest.raises(MarkdownError, match="retrieval of task multi missing"):
        render_markdown([_clean(oracle.model_copy(update={"tasks": tuple(rows)}), "a")])

    search = _row(oracle, "multi").searches[0].model_copy(update={"underfilled": True})
    with pytest.raises(MarkdownError, match="retrieval of task multi"):
        render_markdown([_clean(_replace_retrieval(oracle, "multi", searches=(search,)), "a")])


def test_filters_and_round_robin_merge(fixture: tuple[Path, Path]) -> None:
    backend = _backend(fixture)
    config = retrieval_config(backend, 3)
    filtered = search_documents(
        backend,
        config,
        SearchCorpusArgs(query="Quasar observatory", filters={"source": "b-second.md"}),
    )
    assert filtered.documents == (_id("b-second.md"),)
    assert filtered.underfilled

    suite = load_suite(fixture[0])
    task = suite.task("multi")
    success = ToolResult(tool="search_corpus", output={"corpus_id": CORPUS, "passages": []})
    calls = [
        ToolCall(tool="search_corpus", args={"query": "Quasar observatory"}),
        ToolCall(tool="search_corpus", args={"query": "Zebracorn"}),
        ToolCall(
            tool="search_corpus",
            args={"query": "Quasar", "filters": {"source": "a-long.md"}},
        ),
    ]
    state = RunState(
        task=Task(question=task.question),
        steps=[StepRecord(index=i, action=c, result=success) for i, c in enumerate(calls)],
    )
    result = evaluate_retrieval(state, task, Budgets(max_steps=9), backend, config)
    assert result.documents[:2] == (_id("a-long.md"), _id("e-unique.md"))
    assert len(result.documents) == 3
    assert result.n_retrieved == 3 and not result.underfilled
    assert result.searches[1].underfilled


@pytest.mark.parametrize("failure", ["error", "unknown", "mismatch", "too_many", "deeper"])
def test_scoring_failures_are_reported_without_documents(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    backend = _backend(fixture)
    config = retrieval_config(backend, 3)
    original = backend.search

    def broken(query: str, k: int, filters: Mapping[str, str] | None = None) -> list[Passage]:
        hits = original(query, k, filters)
        if failure == "error":
            raise BackendError("index read failed")
        if failure == "deeper":
            if k > config.initial_depth:
                raise BackendError("deeper read failed")
            return hits
        if failure == "unknown":
            return [hits[0].model_copy(update={"doc_id": "0" * 16})]
        if failure == "mismatch":
            return [hits[0].model_copy(update={"content_hash": "0" * 64})]
        return [*hits, hits[0]]

    monkeypatch.setattr(backend, "search", broken)
    record = search_documents(backend, config, SearchCorpusArgs(query="Quasar observatory"))
    assert record.status == "scoring_error"
    assert record.documents == () and record.n_retrieved == 0 and record.underfilled
    assert record.error


def test_runner_keeps_scoring_failure_visible(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = RagEngineBackend.search

    def broken(
        self: RagEngineBackend, query: str, k: int, filters: Mapping[str, str] | None = None
    ) -> list[Passage]:
        if k > 3:
            raise BackendError("scoring unavailable")
        return original(self, query, k, filters)

    monkeypatch.setattr(RagEngineBackend, "search", broken)
    report = _run(fixture, "heuristic")
    multi = _row(report, "multi")
    assert multi.underfilled and multi.n_retrieved == 0
    assert multi.recall == 0.0
    assert multi.searches[0].status == "scoring_error"
    assert report.retrieval_summary is not None
    assert report.retrieval_summary.n_failed_searches == 3


def test_failed_and_refused_searches_are_not_replayed(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _backend(fixture)
    task = load_suite(fixture[0]).task("multi")
    original = runner_module.oracle_actions

    def actions(*args: Any, **kwargs: Any) -> Any:
        return [
            ToolCall(tool="search_corpus", args={"query": "   "}),
            ToolCall(tool="search_corpus", args={"query": "Quasar", "k": 0}),
            GiveUp(reason="not_in_corpus"),
        ]

    monkeypatch.setattr(runner_module, "oracle_actions", actions)
    report = _run(fixture, "oracle", k=3)
    multi = _row(report, "multi")
    assert [s.status for s in multi.searches] == ["not_completed", "not_completed"]
    assert multi.underfilled and multi.n_retrieved == 0
    monkeypatch.setattr(runner_module, "oracle_actions", original)

    from agentic_research.agent.state import Guardrail

    state = RunState(
        task=Task(question=task.question),
        steps=[
            StepRecord(
                index=0,
                action=ToolCall(tool="search_corpus", args={"query": "Quasar"}),
                guardrail=Guardrail(code="tool_not_allowed"),
            ),
            StepRecord(
                index=1,
                action=ToolCall(tool="search_corpus", args={"query": ["bad"]}),
            ),
            StepRecord(
                index=2,
                action=ToolCall(tool="search_corpus", args={"query": "Quasar"}),
                result=ToolResult.failure(
                    "search_corpus",
                    ToolError(
                        error_class=ErrorClass.PERMANENT, reason="backend_error", message="x"
                    ),
                ),
            ),
        ],
    )

    def unexpected(*args: Any, **kwargs: Any) -> list[Passage]:
        raise AssertionError("a failed or refused search was replayed")

    monkeypatch.setattr(backend, "search", unexpected)
    result = evaluate_retrieval(
        state, task, Budgets(max_steps=4), backend, retrieval_config(backend, 3)
    )
    assert [s.error for s in result.searches] == [
        "tool_not_allowed",
        "budget_exhausted",
        "backend_error",
    ]
    assert result.searches[1].query is None
    assert result.underfilled


def test_flagged_rows_do_not_feed_retrieval_summary(
    fixture: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_research.trace.gate import GateRefusal, TraceGateError

    original = runner_module.gate_trace
    seen: list[Any] = []

    def gate(trace: Any, expected: Any) -> Any:
        seen.append(trace)
        if len(seen) == 2:  # the second task is "short"
            return TraceGateError(GateRefusal.UNPINNED_CORPUS, "refused for test")
        return original(trace, expected)

    monkeypatch.setattr(runner_module, "gate_trace", gate)
    report = _run(fixture)
    assert [row.task_id for row in report.flagged] == ["short"]
    assert report.retrieval_summary is not None
    assert [u.task_id for u in report.retrieval_summary.underfilled] == ["empty"]


class _Script:
    def __init__(self, action: Any) -> None:
        self.action = action

    async def next_action(self, state: RunState) -> Any:
        return self.action


@pytest.mark.asyncio
async def test_fixed_depth_policy_normalizes_only_valid_searches() -> None:
    state = RunState(task=Task(question="Quasar?"))

    async def act(action: Any) -> Any:
        policy: Policy = _Script(action)
        return await FixedDepthPolicy(policy, 7).next_action(state)

    search = ToolCall(
        tool="search_corpus", args={"query": "Quasar", "k": 2, "filters": {"source": "a-long.md"}}
    )
    changed = await act(search)
    assert changed.args == {"query": "Quasar", "k": 7, "filters": {"source": "a-long.md"}}
    decision = Decision(action=search, tokens=4)
    decided = await act(decision)
    assert isinstance(decided, Decision)
    assert decided.tokens == 4
    assert isinstance(decided.action, ToolCall) and decided.action.args["k"] == 7
    for unchanged in (
        ToolCall(tool="search_corpus", args={"query": "Quasar", "k": 7}),
        ToolCall(tool="search_corpus", args={"query": "Quasar", "k": 0}),
        ToolCall(tool="calculator", args={"expression": "1+1"}),
        FinalAnswer(answer="done"),
        "invalid",
    ):
        assert await act(unchanged) == unchanged
