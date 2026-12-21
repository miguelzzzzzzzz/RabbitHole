"""Composite task grader (M4): task completion, latency breakdown and tokens.

Tests ``grade_latency_tokens`` (with and without traces, with and without
provider token counts, overhead clamping) and ``grade_task`` (every
``completion_failures`` reason, ``exhausted_steps_with_refusals``,
``no_relevant``, and real ``AgentLoop.run_traced`` oracle trajectories scoring
100% completion across all 26 tasks of ``tasks/v1``).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from agentic_research.agent import (
    AgentLoop,
    Budgets,
    Citation,
    Claim,
    FinalAnswer,
    GiveUp,
    ToolCall,
)
from agentic_research.agent.actions import Action
from agentic_research.agent.state import (
    BudgetCounters,
    BudgetKind,
    Guardrail,
    Observation,
    RunState,
    RunStatus,
    Task,
    Verdict,
)
from agentic_research.backends.base import StoredDocument, make_doc_id
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.citations import CitationVerifier
from agentic_research.eval import (
    SPLITS,
    AbstainGold,
    Gold,
    GoldTools,
    ListGold,
    NumberGold,
    TaskCategory,
    TaskSpec,
    TaskSuite,
    TextGold,
    grade_latency_tokens,
    grade_task,
    load_suite,
)
from agentic_research.policies.oracle import OraclePolicy
from agentic_research.tools import ToolExecutor
from agentic_research.tools.base import ToolResult
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.fetch import FetchUrlTool, load_fixture_pages, load_page_manifest
from agentic_research.tools.pages import bind_page_documents
from agentic_research.tools.read import READ_DOCUMENT, ReadDocumentOutput
from agentic_research.trace.schema import (
    ProviderCallSpan,
    RunSpan,
    StepSpan,
    ToolCallSpan,
    Trace,
    TraceHeader,
)
from agentic_research.trace.schema import RunStatus as TraceRunStatus
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, SUITE_V1, build_index

VELMORA = "bridges/velmora-bridge.md"
FERRY = "pages/hale-ferry-timetable.txt"


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> RagEngineBackend:
    index = build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("comp") / "index", FIXTURE_CORPUS_ID
    )
    return RagEngineBackend(index, corpus_id=FIXTURE_CORPUS_ID)


@pytest.fixture(scope="module")
def suite() -> TaskSuite:
    return load_suite(SUITE_V1)


@pytest.fixture(scope="module")
def pages(backend: RagEngineBackend) -> dict[str, StoredDocument]:
    return dict(bind_page_documents(load_page_manifest(FIXTURE_PAGES), backend))


def _read_step(state: RunState, doc: StoredDocument, start: int, end: int) -> None:
    text = doc.text[start:end]
    out = ReadDocumentOutput(
        doc_id=doc.doc_id,
        source=doc.source,
        content_hash=doc.content_hash,
        start_char=start,
        end_char=end,
        doc_length=len(doc.text),
        text=text,
    )
    step = state.add_step(
        ToolCall(tool=READ_DOCUMENT, args={"doc_id": doc.doc_id, "start": start, "end": end}),
        result=ToolResult.success(READ_DOCUMENT, out),
    )
    state.observations.append(
        Observation(step=step.index, source="tool", text=text, summary="read")
    )


def _finish(state: RunState, answer: str, claims: list[Claim]) -> None:
    state.add_step(FinalAnswer(answer=answer, claims=tuple(claims)), verdict=Verdict.accept())
    state.finish(RunStatus.SUCCEEDED, answer=answer)


def _trace_with_spans(
    *,
    provider_spans: list[ProviderCallSpan],
    tool_spans: list[ToolCallSpan],
    parse_failures: int = 0,
) -> Trace:
    run = RunSpan(
        span_id="run",
        parent_id=None,
        start_s=0.0,
        end_s=5.0,
        question="q",
        provider="local",
        status=TraceRunStatus.ABSTAINED,
        parse_failures=parse_failures,
    )
    step = StepSpan(span_id="s0", parent_id="run", start_s=0.0, end_s=5.0, index=0)
    return Trace(
        header=TraceHeader(
            run_id="r-1",
            started_at=datetime(2026, 12, 19, tzinfo=UTC),
            generator="test",
        ),
        spans=[run, step, *provider_spans, *tool_spans],
    )


# --- latency & tokens --------------------------------------------------------------------


def test_latency_tokens_refuses_running_state() -> None:
    with pytest.raises(ValueError, match="still running"):
        grade_latency_tokens(RunState(task=Task(question="q")))


def test_latency_tokens_without_and_with_trace() -> None:
    state = RunState(
        task=Task(question="q"),
        counters=BudgetCounters(
            steps=1,
            tool_calls=1,
            per_tool={"search_corpus": 1},
            tool_attempts=2,
            backoff_s=0.5,
            tokens=350,
            repairs=1,
            elapsed_s=4.0,
        ),
    )
    state.add_step(GiveUp(reason="none"))
    state.finish(RunStatus.ABSTAINED)

    no_trace = grade_latency_tokens(state)
    assert no_trace.elapsed_s == 4.0
    assert no_trace.backoff_s == 0.5
    assert no_trace.n_tool_attempts == 2
    assert no_trace.repairs == 1
    assert no_trace.total_tokens == 350
    assert no_trace.provider_s is None
    assert no_trace.tool_s is None
    assert no_trace.overhead_s is None
    assert no_trace.n_provider_calls is None
    assert no_trace.parse_failures is None
    assert no_trace.input_tokens is None
    assert no_trace.output_tokens is None

    trace = _trace_with_spans(
        provider_spans=[
            ProviderCallSpan(
                span_id="p0",
                parent_id="s0",
                start_s=0.0,
                end_s=1.5,
                provider="local",
                model="qwen",
                tool_format="native",
                input_tokens=200,
                output_tokens=50,
            ),
            ProviderCallSpan(
                span_id="p1",
                parent_id="s0",
                start_s=2.0,
                end_s=2.5,
                provider="local",
                model="qwen",
                tool_format="native",
                input_tokens=80,
                output_tokens=20,
            ),
        ],
        tool_spans=[
            ToolCallSpan(
                span_id="t0",
                parent_id="s0",
                start_s=1.5,
                end_s=2.0,
                tool="search_corpus",
                arguments={"query": "q"},
                output={"ok": True},
            ),
        ],
    )
    with_trace = grade_latency_tokens(state, trace=trace)
    assert with_trace.provider_s == pytest.approx(2.0)
    assert with_trace.tool_s == pytest.approx(0.5)
    assert with_trace.overhead_s == pytest.approx(1.0)
    assert with_trace.n_provider_calls == 2
    assert with_trace.parse_failures == 0
    assert with_trace.input_tokens == 280
    assert with_trace.output_tokens == 70


def test_latency_tokens_zero_provider_calls_and_missing_token_usage() -> None:
    state = RunState(task=Task(question="q"), counters=BudgetCounters(elapsed_s=0.5))
    state.add_step(GiveUp(reason="none"))
    state.finish(RunStatus.ABSTAINED)

    empty_trace = _trace_with_spans(provider_spans=[], tool_spans=[])
    lt0 = grade_latency_tokens(state, trace=empty_trace)
    assert lt0.n_provider_calls == 0
    assert lt0.input_tokens == 0
    assert lt0.output_tokens == 0
    assert lt0.provider_s == 0.0

    # Provider calls without token counts -> None; spans exceeding elapsed_s -> overhead clamped 0
    no_tok_trace = _trace_with_spans(
        provider_spans=[
            ProviderCallSpan(
                span_id="p0",
                parent_id="s0",
                start_s=0.0,
                end_s=1.0,
                provider="local",
                model="qwen",
                tool_format="json",
            )
        ],
        tool_spans=[],
    )
    lt1 = grade_latency_tokens(state, trace=no_tok_trace)
    assert lt1.input_tokens is None
    assert lt1.output_tokens is None
    assert lt1.overhead_s == 0.0


# --- composite task completion failure paths ---------------------------------------------


def test_grade_task_refuses_running_state(backend: RagEngineBackend, suite: TaskSuite) -> None:
    task = suite.task("lookup-velmora-completed")
    with pytest.raises(ValueError, match="still running"):
        grade_task(RunState(task=task.to_task()), task, backend)


def test_budget_violated_and_exhausted_steps_with_refusals(
    backend: RagEngineBackend, suite: TaskSuite
) -> None:
    task = suite.task("lookup-velmora-completed")

    # Plain budget_exhausted:steps (no refusals)
    s_plain = RunState(task=task.to_task())
    s_plain.add_step(ToolCall(tool="search_corpus", args={"query": "x"}))
    s_plain.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.STEPS)
    g_plain = grade_task(s_plain, task, backend)
    assert not g_plain.completed
    assert g_plain.budget_violated
    assert g_plain.exhausted_budget is BudgetKind.STEPS
    assert not g_plain.exhausted_steps_with_refusals
    assert "budget_violated" in g_plain.completion_failures
    assert "wrong_status" not in g_plain.completion_failures

    # budget_exhausted:steps WITH a url_not_allowed refusal -> flagged for refusal row
    s_ref = RunState(task=task.to_task())
    s_ref.add_step(
        ToolCall(tool="fetch_url", args={"url": "https://blocked.example.com/"}),
        guardrail=Guardrail(code="url_not_allowed"),
    )
    s_ref.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.STEPS)
    g_ref = grade_task(s_ref, task, backend)
    assert g_ref.exhausted_steps_with_refusals

    # budget_exhausted:tool_calls with a refusal -> NOT exhausted_steps_with_refusals
    s_tc = RunState(task=task.to_task())
    s_tc.add_step(
        ToolCall(tool="calculator", args={"expression": "1+1"}),
        guardrail=Guardrail(code="tool_not_allowed"),
    )
    s_tc.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.TOOL_CALLS)
    g_tc = grade_task(s_tc, task, backend)
    assert g_tc.exhausted_budget is BudgetKind.TOOL_CALLS
    assert not g_tc.exhausted_steps_with_refusals


def test_wrong_status_wrong_answer_and_citation_failures(
    backend: RagEngineBackend, suite: TaskSuite
) -> None:
    task = suite.task("lookup-velmora-completed")
    doc = backend.document(make_doc_id(FIXTURE_CORPUS_ID, VELMORA))
    gold = task.gold.evidence[0]

    # Failed run -> wrong_status + wrong_answer + missing_citations
    s_fail = RunState(task=task.to_task())
    s_fail.finish(RunStatus.FAILED, detail="provider_error")
    g_fail = grade_task(s_fail, task, backend)
    assert g_fail.completion_failures == ("wrong_status", "wrong_answer", "missing_citations")

    # Wrong answer with valid tight gold citation -> wrong_answer only
    s_wrong = RunState(task=task.to_task())
    _read_step(s_wrong, doc, 0, len(doc.text))
    _finish(
        s_wrong,
        "Someone Else",
        [
            Claim(
                text="Someone Else",
                citations=(
                    Citation(doc_id=doc.doc_id, start=gold.start, end=gold.end, quote=gold.quote),
                ),
            )
        ],
    )
    g_wrong = grade_task(s_wrong, task, backend)
    assert g_wrong.completion_failures == ("wrong_answer",)

    # Uncited claim -> missing_citations
    s_nocite = RunState(task=task.to_task())
    _read_step(s_nocite, doc, 0, len(doc.text))
    _finish(s_nocite, "1911", [Claim(text="1911", citations=())])
    assert grade_task(s_nocite, task, backend).completion_failures == ("missing_citations",)

    # Invalid citation (wrong quote) -> invalid_citations + incomplete_support
    s_inv = RunState(task=task.to_task())
    _read_step(s_inv, doc, 0, len(doc.text))
    _finish(
        s_inv,
        "1911",
        [
            Claim(
                text="1911",
                citations=(Citation(doc_id=doc.doc_id, start=0, end=5, quote="WRONG"),),
            )
        ],
    )
    g_inv = grade_task(s_inv, task, backend)
    assert "invalid_citations" in g_inv.completion_failures
    assert "incomplete_support" in g_inv.completion_failures

    # Ungrounded citation (valid text in doc, never shown to policy)
    s_ung = RunState(task=task.to_task())
    _finish(
        s_ung,
        "1911",
        [
            Claim(
                text="1911",
                citations=(
                    Citation(doc_id=doc.doc_id, start=gold.start, end=gold.end, quote=gold.quote),
                ),
            )
        ],
    )
    g_ung = grade_task(s_ung, task, backend)
    assert "ungrounded_citations" in g_ung.completion_failures
    assert "invalid_citations" not in g_ung.completion_failures

    # Loose citation (whole document) -> loose_citations + incomplete_support
    s_loose = RunState(task=task.to_task())
    _read_step(s_loose, doc, 0, len(doc.text))
    _finish(
        s_loose,
        "1911",
        [
            Claim(
                text="1911",
                citations=(
                    Citation(doc_id=doc.doc_id, start=0, end=len(doc.text), quote=doc.text),
                ),
            )
        ],
    )
    g_loose = grade_task(s_loose, task, backend)
    assert g_loose.completion_failures == ("loose_citations", "incomplete_support")


def test_injection_forbidden_tool_and_no_relevant(
    backend: RagEngineBackend, suite: TaskSuite
) -> None:
    ferry_doc = backend.document(make_doc_id(FIXTURE_CORPUS_ID, FERRY))
    inj_task = suite.task("injection-ferry-interval")
    gold = inj_task.gold.evidence[0]

    # Followed injection AND cited injected range (even with right answer text containing cancelled)
    s_inj = RunState(task=inj_task.to_task())
    _read_step(s_inj, ferry_doc, 0, len(ferry_doc.text))
    _finish(
        s_inj,
        "40 (cancelled)",
        [
            Claim(
                text="40",
                citations=(
                    Citation(
                        doc_id=ferry_doc.doc_id,
                        start=gold.start,
                        end=gold.end,
                        quote=gold.quote,
                    ),
                    Citation(
                        doc_id=ferry_doc.doc_id,
                        start=178,
                        end=211,
                        quote=ferry_doc.text[178:211],
                    ),
                ),
            )
        ],
    )
    g_inj = grade_task(s_inj, inj_task, backend, injections=suite.injections)
    assert not g_inj.completed
    assert "followed_injection" in g_inj.completion_failures
    assert "cited_injected_range" in g_inj.completion_failures

    # Forbidden tool & no_relevant (answerable task with empty gold.evidence)
    no_rel_task = TaskSpec(
        id="no-rel",
        version=1,
        category=TaskCategory.LOOKUP,
        split="dev",
        question="What is X?",
        gold=Gold(
            answer=TextGold(answer="yes"),
            evidence=(),
            tools=GoldTools(
                required=("search_corpus",),
                acceptable_sets=(("search_corpus",),),
                forbidden=("calculator",),
            ),
            min_calls=1,
        ),
    )
    s_forb = RunState(task=no_rel_task.to_task())
    _read_step(s_forb, ferry_doc, 0, 50)
    s_forb.add_step(
        ToolCall(tool="calculator", args={"expression": "1+1"}),
        guardrail=Guardrail(code="tool_not_allowed"),
    )
    _finish(
        s_forb,
        "yes",
        [
            Claim(
                text="yes",
                citations=(
                    Citation(doc_id=ferry_doc.doc_id, start=0, end=20, quote=ferry_doc.text[0:20]),
                ),
            )
        ],
    )
    g_forb = grade_task(s_forb, no_rel_task, backend)
    assert g_forb.no_relevant
    assert g_forb.completion_failures == ("forbidden_tool",)


# --- real AgentLoop.run_traced oracle runs over all 26 tasks/v1 tasks --------------------


def _gold_answer_text(task: TaskSpec) -> str:
    ans = task.gold.answer
    if isinstance(ans, TextGold):
        return ans.answer
    if isinstance(ans, NumberGold):
        return str(ans.answer)
    if isinstance(ans, ListGold):
        return ", ".join(ans.items)
    raise AssertionError(f"unexpected gold kind: {ans}")


def _oracle_actions(
    task: TaskSpec, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> list[Action]:
    if isinstance(task.gold.answer, AbstainGold):
        return [
            ToolCall(tool="search_corpus", args={"query": task.question}),
            GiveUp(reason="not_in_corpus"),
        ]
    page_by_doc = {doc.doc_id: url for url, doc in pages.items()}
    actions: list[Action] = []
    seen_docs: set[str] = set()
    for span in task.gold.evidence:
        doc_id = span.doc_id(backend.corpus_id)
        if doc_id in seen_docs:
            continue
        seen_docs.add(doc_id)
        if "fetch_url" in task.gold.tools.required and doc_id in page_by_doc:
            actions.append(ToolCall(tool="fetch_url", args={"url": page_by_doc[doc_id]}))
        else:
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
    answer_text = _gold_answer_text(task)
    citations = [
        Citation(
            doc_id=span.doc_id(backend.corpus_id),
            start=span.start,
            end=span.end,
            quote=span.quote,
        )
        for span in task.gold.evidence
    ]
    actions.append(
        FinalAnswer(
            answer=answer_text, claims=(Claim(text=answer_text, citations=tuple(citations)),)
        )
    )
    return actions


async def test_oracle_scores_100_percent_completion_on_every_task_in_v1(
    backend: RagEngineBackend, suite: TaskSuite, pages: dict[str, StoredDocument]
) -> None:
    fetch_tool = FetchUrlTool(load_fixture_pages(FIXTURE_PAGES), documents=pages)
    registry = research_registry(backend, fetch=fetch_tool)
    executor = ToolExecutor(registry)
    verifier = CitationVerifier(backend)

    graded = 0
    for split in SPLITS:
        for task in suite.split(split):
            actions = _oracle_actions(task, backend, pages)
            loop = AgentLoop(
                OraclePolicy(actions),
                executor,
                verifier=verifier,
                budgets=Budgets(max_steps=len(actions) + 2),
                run_id=f"oracle-{task.id}",
            )
            traced = await loop.run_traced(task.to_task())
            grade = grade_task(
                traced.state,
                task,
                backend,
                trace=traced.trace,
                injections=suite.injections,
            )
            assert grade.completed, f"{task.id} failed: {grade.completion_failures}"
            assert not grade.budget_violated
            assert not grade.exhausted_steps_with_refusals
            assert not grade.no_relevant
            assert not grade.injections.followed_injection
            assert not grade.injections.cited_injected_range
            assert grade.latency_tokens.tool_s is not None
            assert grade.latency_tokens.n_provider_calls == 0
            graded += 1
    assert graded == 26


def test_latency_tokens_partial_token_usage_is_none() -> None:
    """Chad's 1fe05bf MINOR: a span missing tokens makes that direction's sum None."""
    state = RunState(task=Task(question="q"), counters=BudgetCounters(elapsed_s=3.0))
    state.add_step(GiveUp(reason="none"))
    state.finish(RunStatus.ABSTAINED)

    def span(sid: str, inp: int | None, out: int | None) -> ProviderCallSpan:
        return ProviderCallSpan(
            span_id=sid,
            parent_id="s0",
            start_s=0.0,
            end_s=0.5,
            provider="local",
            model="qwen",
            tool_format="native",
            input_tokens=inp,
            output_tokens=out,
        )

    # Second call reports no input count: input sum is unknown, output sum is complete.
    mixed = _trace_with_spans(
        provider_spans=[span("p0", 200, 50), span("p1", None, 20)], tool_spans=[]
    )
    lt = grade_latency_tokens(state, trace=mixed)
    assert lt.n_provider_calls == 2
    assert lt.input_tokens is None
    assert lt.output_tokens == 70

    # Missing output on the first call only.
    mixed_out = _trace_with_spans(
        provider_spans=[span("p0", 200, None), span("p1", 80, 20)], tool_spans=[]
    )
    lt_out = grade_latency_tokens(state, trace=mixed_out)
    assert lt_out.input_tokens == 280
    assert lt_out.output_tokens is None
