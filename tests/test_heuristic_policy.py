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
from agentic_research.agent.observations import ObservationShaper
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.citations import CitationVerifier
from agentic_research.eval.runner import _load_pages
from agentic_research.policies import HeuristicPolicy
from agentic_research.policies.heuristic import (
    answer_span,
    content_terms,
    explicit_expression,
    extract_urls,
)
from agentic_research.tools import ToolExecutor, ToolResult
from agentic_research.tools.base import ErrorClass, ToolError
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.calculator import CalculatorOutput
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, build_index

VISITOR = "https://visit-harrowvale.example.org/velmora-bridge"
VISITOR_YEAR = f"According to {VISITOR}, in which year did the Velmora Bridge Visitor Centre open?"
LOOKUP = "In which year was the Velmora Bridge completed?"


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> RagEngineBackend:
    index = build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("heuristic") / "index", FIXTURE_CORPUS_ID
    )
    return RagEngineBackend(index, corpus_id=FIXTURE_CORPUS_ID, mode="lexical")


def run(
    backend: RagEngineBackend,
    task: Task,
    *,
    max_steps: int = 8,
    verifier: object | None = None,
    shaper: ObservationShaper | None = None,
) -> TracedRun:
    fetch, _ = _load_pages(FIXTURE_PAGES, backend)
    loop = AgentLoop(
        HeuristicPolicy(),
        ToolExecutor(research_registry(backend, fetch=fetch)),
        Budgets(max_steps=max_steps),
        verifier=verifier if verifier is not None else CitationVerifier(backend),  # type: ignore[arg-type]
        shaper=shaper,
    )
    return asyncio.run(loop.run_traced(task))


def calls(traced: TracedRun) -> list[ToolCall]:
    return [s.action for s in traced.state.steps if isinstance(s.action, ToolCall)]


def tools(traced: TracedRun) -> list[str]:
    return [c.tool for c in calls(traced)]


def last(traced: TracedRun) -> ToolCall | FinalAnswer | GiveUp:
    return traced.state.steps[-1].action


# --- routing ------------------------------------------------------------------------


def test_url_in_question_is_fetched_and_answered_from_the_page(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=VISITOR_YEAR))
    assert tools(traced) == ["fetch_url"]
    assert calls(traced)[0].args["url"] == VISITOR
    assert traced.state.status.value == "succeeded"
    assert traced.state.answer == "1986"


def test_corpus_question_starts_with_search(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=LOOKUP))
    assert tools(traced)[0] == "search_corpus"
    assert "fetch_url" not in tools(traced)
    assert traced.state.answer == "1911"


def test_explicit_expression_goes_to_calculator_and_its_value_is_the_answer() -> None:
    policy = HeuristicPolicy()
    task = Task(question="What is 6 * 7?")
    first = policy.decide(RunState(task=task))
    assert isinstance(first, ToolCall)
    assert first.tool == "calculator" and first.args == {"expression": "6 * 7"}
    done = StepRecord(
        index=0, action=first, result=ToolResult.success("calculator", CalculatorOutput(value=42))
    )
    second = policy.decide(RunState(task=task, steps=[done]))
    assert isinstance(second, FinalAnswer) and second.answer == "42"


def test_failed_calculator_call_abstains_without_repeating() -> None:
    policy = HeuristicPolicy()
    task = Task(question="What is 6 * 7?")
    first = policy.decide(RunState(task=task))
    assert isinstance(first, ToolCall)
    failed = StepRecord(
        index=0,
        action=first,
        result=ToolResult.failure(
            "calculator",
            ToolError(error_class=ErrorClass.PERMANENT, reason="backend_error", message="down"),
        ),
    )
    second = policy.decide(RunState(task=task, steps=[failed]))
    assert isinstance(second, GiveUp) and second.reason == "no_evidence"


def test_uncited_calculator_answer_is_rejected_then_abstains(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question="What is (12 + 30) / 2?"))
    assert tools(traced) == ["calculator"]
    finals = [s.action for s in traced.state.steps if isinstance(s.action, FinalAnswer)]
    assert len(finals) == 1 and finals[0].answer == "21.0"
    end = last(traced)
    assert isinstance(end, GiveUp) and end.reason == "answer_rejected"


def test_word_problem_is_not_turned_into_arithmetic(backend: RagEngineBackend) -> None:
    traced = run(
        backend,
        Task(
            question=(
                "By how many metres is the main span of the Velmora Bridge longer than "
                "the main span of the Velmora Footbridge?"
            )
        ),
    )
    assert "calculator" not in tools(traced)
    assert tools(traced)[0] == "search_corpus"


def test_top_search_passage_not_shown_is_read_once(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=LOOKUP), shaper=ObservationShaper(max_chars=400))
    assert tools(traced)[:2] == ["search_corpus", "read_document"]
    assert tools(traced).count("read_document") == 1
    assert traced.state.answer == "1911"
    answer = last(traced)
    assert isinstance(answer, FinalAnswer)
    assert answer.claims[0].citations[0].quote == (
        "It was completed in 1911 and has a main span of 412 metres."
    )


# --- answers and abstention ---------------------------------------------------------


def test_answer_is_cited_at_the_exact_sentence_offsets(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question="Who designed the Velmora Footbridge?"))
    answer = last(traced)
    assert isinstance(answer, FinalAnswer)
    assert answer.answer == "Aldo Venn"
    citation = answer.claims[0].citations[0]
    document = backend.document(citation.doc_id)
    assert document.text[citation.start : citation.end] == citation.quote
    assert "Aldo Venn" in citation.quote
    assert traced.state.steps[-1].verdict is not None
    assert traced.state.steps[-1].verdict.accepted


def test_every_answer_citation_is_accepted_by_the_verifier(backend: RagEngineBackend) -> None:
    questions = [
        LOOKUP,
        VISITOR_YEAR,
        "In which village did Ilse Tarkand die?",
        "How many residents did the 2020 census count in Harrow Vale?",
        "Over which body of water does the Velmora Footbridge cross?",
    ]
    for question in questions:
        traced = run(backend, Task(question=question))
        finals = [s for s in traced.state.steps if isinstance(s.action, FinalAnswer)]
        assert finals, question
        assert all(s.verdict is not None and s.verdict.accepted for s in finals), question


class AcceptAll:
    async def verify(self, answer: FinalAnswer, state: RunState) -> Verdict:
        return Verdict.accept()


def test_date_and_name_and_sentence_answers() -> None:
    assert answer_span("On which day does it close?", "It runs daily except 25 December.") == (
        "25 December"
    )
    assert answer_span("Who wrote it?", "It was written by Ada Byron in spring.") == "Ada Byron"
    # A sentence-initial single capitalised word is not taken as a name.
    assert answer_span("What happened?", "Nothing happened here.") == "Nothing happened here."
    assert answer_span("Which colour is it?", "It is painted blue.") == "It is painted blue."
    assert answer_span("How many seats?", "The hall has 12 seats.") == "12"
    assert answer_span("How many seats were added?", "It has 12 seats, 4 of them new.") in {
        "12",
        "4",
    }
    assert answer_span("How many seats did the 8 seat hall gain?", "From 8 seats it grew.") == "8"
    assert answer_span("When does it open?", "It opens at 07:30 sharp.") == "07:30"


def test_unanswerable_questions_abstain_below_the_overlap_floor(
    backend: RagEngineBackend,
) -> None:
    for question in (
        "What was Ilse Tarkand's annual salary at the Osk River Commission?",
        "Who designed the Hale Ferry Bridge?",
        "How many residents did Harrow Vale have in 1950?",
    ):
        traced = run(backend, Task(question=question))
        assert traced.state.status.value == "abstained", question
        end = last(traced)
        assert isinstance(end, GiveUp) and end.reason == "insufficient_evidence", question


def test_question_without_content_words_abstains_without_searching(
    backend: RagEngineBackend,
) -> None:
    traced = run(backend, Task(question="What is it?"))
    assert tools(traced) == []
    end = last(traced)
    assert isinstance(end, GiveUp) and end.reason == "no_evidence"


def test_search_failure_abstains_with_no_evidence() -> None:
    policy = HeuristicPolicy()
    task = Task(question=LOOKUP)
    first = policy.decide(RunState(task=task))
    assert isinstance(first, ToolCall) and first.tool == "search_corpus"
    failed = StepRecord(
        index=0,
        action=first,
        result=ToolResult.failure(
            first.tool,
            ToolError(error_class=ErrorClass.PERMANENT, reason="backend_error", message="down"),
        ),
    )
    second = policy.decide(RunState(task=task, steps=[failed]))
    assert isinstance(second, GiveUp) and second.reason == "no_evidence"


# --- allowlists, repeats, rejection, determinism -------------------------------------


def test_disallowed_search_is_never_called(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=LOOKUP, allowed_tools=("calculator",)))
    assert "search_corpus" not in tools(traced)
    assert traced.state.status.value == "abstained"


def test_disallowed_calculator_is_never_called(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question="What is 6 * 7?", allowed_tools=("search_corpus",)))
    assert "calculator" not in tools(traced)


def test_disallowed_fetch_falls_back_to_search(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=VISITOR_YEAR, allowed_tools=("search_corpus",)))
    assert "fetch_url" not in tools(traced)
    assert tools(traced)[0] == "search_corpus"


def test_url_outside_allowed_urls_is_not_fetched(backend: RagEngineBackend) -> None:
    traced = run(backend, Task(question=VISITOR_YEAR, allowed_urls=("https://example.com/other",)))
    assert all(c.tool != "fetch_url" for c in calls(traced))


def test_failed_call_is_not_repeated() -> None:
    policy = HeuristicPolicy()
    task = Task(question=LOOKUP)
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
    traced = run(backend, Task(question=LOOKUP), verifier=RejectAll())
    finals = [s for s in traced.state.steps if isinstance(s.action, FinalAnswer)]
    assert len(finals) == 1
    assert traced.state.status.value == "abstained"
    end = last(traced)
    assert isinstance(end, GiveUp) and end.reason == "answer_rejected"


def test_decisions_are_deterministic(backend: RagEngineBackend) -> None:
    for question in (
        LOOKUP,
        VISITOR_YEAR,
        "In which town was the designer of the Velmora Bridge born?",
    ):
        a = run(backend, Task(question=question))
        b = run(backend, Task(question=question))
        assert [s.action for s in a.state.steps] == [s.action for s in b.state.steps]
        assert a.state.answer == b.state.answer


async def test_next_action_matches_decide() -> None:
    state = RunState(task=Task(question=LOOKUP))
    assert await HeuristicPolicy().next_action(state) == HeuristicPolicy().decide(state)


# --- helpers ------------------------------------------------------------------------


def test_url_expression_and_term_helpers() -> None:
    assert extract_urls("See https://example.org/a, and http://example.org/b.") == [
        "https://example.org/a",
        "http://example.org/b",
    ]
    assert extract_urls("See https://example.org/a again: https://example.org/a") == [
        "https://example.org/a"
    ]
    assert extract_urls("no link here") == []
    assert explicit_expression("What is 6 * 7?") == "6 * 7"
    assert explicit_expression("Compute (12 + 30) / 2") == "(12 + 30) / 2"
    assert explicit_expression("How old was she (completion year minus birth year)?") is None
    assert explicit_expression("Who worked there from 1899 to 1920?") is None
    assert explicit_expression("What is 1 / 0?") is None
    assert content_terms("In which year was the Velmora Bridge completed?") == [
        "velmora",
        "bridge",
        "completed",
    ]
    assert content_terms("the census of 2020") == ["census", "2020"]


# --- edge cases of the helpers ------------------------------------------------------


def test_malformed_and_unbalanced_expressions_are_skipped() -> None:
    assert extract_urls("see https://example.com:99999/x and https://example.org/ok") == [
        "https://example.org/ok"
    ]
    assert explicit_expression("What is 2 + 3) ?") == "2 + 3"


def test_date_question_without_a_month_falls_back_to_a_name_or_number() -> None:
    assert answer_span("On which date did it open?", "It opened in 1986 in Riverton.") == "Riverton"
    assert answer_span("On which date did it open?", "It opened in 1986.") == "1986"


def _search_step(output: dict[str, object] | None, *, ok: bool = True) -> StepRecord:
    call = ToolCall(tool="search_corpus", args={"query": "velmora bridge completed", "k": 5})
    if not ok:
        return StepRecord(
            index=0,
            action=call,
            result=ToolResult.failure(
                "search_corpus",
                ToolError(error_class=ErrorClass.PERMANENT, reason="backend_error", message="x"),
            ),
        )
    return StepRecord(index=0, action=call, result=ToolResult(tool="search_corpus", output=output))


def test_unread_top_passage_edge_cases() -> None:
    from agentic_research.agent.state import Observation
    from agentic_research.policies.heuristic import unread_top_passage

    task = Task(question=LOOKUP)
    assert unread_top_passage(RunState(task=task)) is None
    assert unread_top_passage(RunState(task=task, steps=[_search_step(None, ok=False)])) is None
    empty = _search_step({"corpus_id": "c", "passages": []})
    assert unread_top_passage(RunState(task=task, steps=[empty])) is None

    passage = {
        "rank": 1,
        "score": 1.0,
        "doc_id": "0123456789abcdef",
        "chunk_id": "c0",
        "source": "a.md",
        "content_hash": "0" * 64,
        "start_char": 0,
        "end_char": 25,
        "text": "It was completed in 1911.",
    }
    step = _search_step({"corpus_id": "c", "passages": [passage]})
    # No observation recorded: the passage counts as not shown.
    assert unread_top_passage(RunState(task=task, steps=[step])) == ("0123456789abcdef", 0, 25)
    # An observation without a passage count that was not truncated showed everything.
    whole = Observation(step=0, source="tool", text="search_corpus ok", summary="s")
    assert unread_top_passage(RunState(task=task, steps=[step], observations=[whole])) is None
    cut = Observation(
        step=0, source="tool", text="search_corpus ok", summary="s", truncated_chars=5
    )
    assert unread_top_passage(RunState(task=task, steps=[step], observations=[cut])) is not None


def test_read_is_not_retried_when_it_fails() -> None:
    from agentic_research.policies.heuristic import unread_top_passage

    policy = HeuristicPolicy()
    task = Task(question=LOOKUP)
    passage = {
        "rank": 1,
        "score": 1.0,
        "doc_id": "0123456789abcdef",
        "chunk_id": "c0",
        "source": "a.md",
        "content_hash": "0" * 64,
        "start_char": 0,
        "end_char": 25,
        "text": "It was completed in 1911.",
    }
    search = _search_step({"corpus_id": "c", "passages": [passage]})
    state = RunState(task=task, steps=[search])
    top = unread_top_passage(state)
    assert top is not None
    read = ToolCall(tool="read_document", args={"doc_id": top[0], "start": top[1], "end": top[2]})
    failed = StepRecord(
        index=1,
        action=read,
        result=ToolResult.failure(
            "read_document",
            ToolError(error_class=ErrorClass.PERMANENT, reason="backend_error", message="x"),
        ),
    )
    action = policy.decide(RunState(task=task, steps=[search, failed]))
    assert isinstance(action, GiveUp) and action.reason == "no_evidence"


def test_repeated_sentences_are_considered_once() -> None:
    from agentic_research.policies.heuristic import ShownSpan, sentences_of

    text = "Title\nAlpha beta gamma.\nDelta epsilon."
    span = ShownSpan(0, "0123456789abcdef", "0" * 64, 0, text, (), 1)
    twice = ShownSpan(1, "0123456789abcdef", "0" * 64, 0, text, (), 1)
    sentences = sentences_of([span, twice])
    assert [s.text for s in sentences] == ["Alpha beta gamma.", "Delta epsilon."]
    # A sentence overlapping a flagged (injected) range is left out.
    flagged = ShownSpan(0, "0123456789abcdef", "0" * 64, 0, text, ((24, 38),), 1)
    assert [s.text for s in sentences_of([flagged])] == ["Alpha beta gamma."]


def test_unread_top_passage_is_not_read_when_read_is_disallowed(
    backend: RagEngineBackend,
) -> None:
    traced = run(
        backend,
        Task(question=LOOKUP, allowed_tools=("search_corpus",)),
        shaper=ObservationShaper(max_chars=400),
    )
    assert tools(traced) == ["search_corpus"]
    end = last(traced)
    assert isinstance(end, GiveUp) and end.reason == "no_evidence"
