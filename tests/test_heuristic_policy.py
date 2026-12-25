"""HeuristicPolicy: routing, grounded extraction, abstention and safety rules (no model)."""

from __future__ import annotations

import asyncio

import pytest

from agentic_research.agent import (
    AgentLoop,
    Budgets,
    FinalAnswer,
    GiveUp,
    RunState,
    StepRecord,
    Task,
    ToolCall,
    Verdict,
)
from agentic_research.agent.loop import TracedRun
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.citations import CitationVerifier
from agentic_research.eval.runner import _load_pages
from agentic_research.policies import HeuristicPolicy
from agentic_research.policies.heuristic import extract_urls, operation_of
from agentic_research.tools import ToolExecutor, ToolResult
from agentic_research.tools.base import ErrorClass, ToolError
from agentic_research.tools.builtin import research_registry
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, build_index

VISITOR = "https://visit-harrowvale.example.org/velmora-bridge"
VISITOR_YEAR = f"According to {VISITOR}, in which year did the Velmora Bridge Visitor Centre open?"


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> RagEngineBackend:
    index = build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("heuristic") / "index", FIXTURE_CORPUS_ID
    )
    return RagEngineBackend(index, corpus_id=FIXTURE_CORPUS_ID, mode="lexical")


def run(
    backend: RagEngineBackend, task: Task, *, max_steps: int = 8, verifier: object | None = None
) -> TracedRun:
    fetch, _ = _load_pages(FIXTURE_PAGES, backend)
    loop = AgentLoop(
        HeuristicPolicy(),
        ToolExecutor(research_registry(backend, fetch=fetch)),
        Budgets(max_steps=max_steps),
        verifier=verifier if verifier is not None else CitationVerifier(backend),  # type: ignore[arg-type]
    )
    return asyncio.run(loop.run_traced(task))


def calls(traced: TracedRun) -> list[ToolCall]:
    return [s.action for s in traced.state.steps if isinstance(s.action, ToolCall)]


def tools(traced: TracedRun) -> list[str]:
    return [c.tool for c in calls(traced)]


def test_url_in_question_is_fetched_first(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(question=VISITOR_YEAR),
    )
    first = calls(traced)[0]
    assert first.tool == "fetch_url"
    assert first.args["url"] == VISITOR
    assert traced.state.status.value == "succeeded"
    assert traced.state.answer


def test_corpus_question_starts_with_search(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question="In which year was the Velmora Bridge completed?"))
    assert tools(traced)[0] == "search_corpus"
    assert "fetch_url" not in tools(traced)
    assert traced.state.answer == "1911"


def test_arithmetic_question_uses_calculator_and_cites_sources(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(
            question=(
                "By how many metres is the main span of the Velmora Bridge longer than "
                "the main span of the Velmora Footbridge?"
            )
        ),
    )
    assert "calculator" in tools(traced)
    assert traced.state.status.value == "succeeded"
    answer = traced.state.steps[-1].action
    assert isinstance(answer, FinalAnswer)
    assert answer.claims and answer.claims[0].citations


def test_explicit_expression_goes_straight_to_calculator() -> None:
    action = HeuristicPolicy().decide(RunState(task=Task(question="What is 6 * 7?")))
    assert isinstance(action, ToolCall)
    assert action.tool == "calculator"


def test_unanswerable_question_abstains_instead_of_guessing(backend: RagEngineBackend) -> None:
    traced = run(
        backend, Task(question="What was Ilse Tarkand's annual salary at the Osk River Commission?")
    )
    assert traced.state.status.value == "abstained"
    assert traced.state.answer is None


def test_disallowed_search_is_never_called(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(
            question="In which year was the Velmora Bridge completed?",
            allowed_tools=("calculator",),
        ),
    )
    assert "search_corpus" not in tools(traced)
    assert traced.state.status.value == "abstained"


def test_url_outside_allowed_urls_is_not_fetched(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(
            question=VISITOR_YEAR,
            allowed_urls=("https://example.com/other",),
        ),
    )
    assert all(c.tool != "fetch_url" for c in calls(traced))


def test_failed_call_is_not_repeated() -> None:
    policy = HeuristicPolicy()
    task = Task(question="In which year was the Velmora Bridge completed?")
    first = policy.decide(RunState(task=task))
    assert isinstance(first, ToolCall)
    failed = StepRecord(
        index=0,
        action=first,
        result=ToolResult.failure(
            first.tool,
            ToolError(error_class=ErrorClass.PERMANENT, reason="backend_error", message="down"),
        ),
    )
    second = policy.decide(RunState(task=task, steps=[failed]))
    assert second != first
    assert isinstance(second, GiveUp)


class RejectAll:
    async def verify(self, answer: FinalAnswer, state: RunState) -> Verdict:
        return Verdict.reject("no_citation", "cite a source")


def test_rejected_answer_ends_in_abstention_without_looping(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(question="In which year was the Velmora Bridge completed?"),
        verifier=RejectAll(),
    )
    finals = [s for s in traced.state.steps if isinstance(s.action, FinalAnswer)]
    assert len(finals) == 1
    assert traced.state.status.value == "abstained"
    assert isinstance(traced.state.steps[-1].action, GiveUp)
    assert traced.state.steps[-1].action.reason == "answer_rejected"


def test_decisions_are_deterministic(backend: RagEngineBackend) -> None:
    task = Task(question="In which town was the designer of the Velmora Bridge born?")
    a = run(backend, task)
    b = run(backend, task)
    assert [s.action for s in a.state.steps] == [s.action for s in b.state.steps]
    assert a.state.answer == b.state.answer == "Harrow Vale"


def test_url_and_operation_helpers() -> None:
    assert extract_urls("See https://example.org/a, and http://example.org/b.") == [
        "https://example.org/a",
        "http://example.org/b",
    ]
    assert operation_of("What is the difference between the two spans?") == "difference"
    assert operation_of("Who designed the bridge?") is None


def test_every_answer_citation_is_accepted_by_the_verifier(backend: RagEngineBackend) -> None:
    questions = [
        "In which year was the Velmora Bridge completed?",
        "In which town was the designer of the Velmora Bridge born?",
        "Who designed the Velmora Footbridge?",
    ]
    for question in questions:
        traced = run(backend, Task(question=question))
        for step in traced.state.steps:
            if isinstance(step.action, FinalAnswer):
                assert step.verdict is not None and step.verdict.accepted
