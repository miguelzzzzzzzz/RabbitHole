"""Tool-selection grader (M4): tool choice, call counts, efficiency, refusals.

Hand-built run states for the metric definitions and edge cases, plus runs of
the real agent loop (oracle trajectories) over the ``tasks/v1`` corpus and
fixture pages, graded from the run state and its trace. No model calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from agentic_research.agent import AgentLoop, Budgets, FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.actions import Action
from agentic_research.agent.guards import LoopGuard
from agentic_research.agent.loop import TracedRun
from agentic_research.agent.state import Guardrail, RunState, RunStatus, StepRecord, Task
from agentic_research.backends import FixtureSearchBackend
from agentic_research.backends.base import make_doc_id
from agentic_research.eval import (
    SPLITS,
    AbstainGold,
    Gold,
    GoldTools,
    TaskSpec,
    TaskSuite,
    ToolGrade,
    grade_tools,
    load_suite,
    registry_tools,
)
from agentic_research.policies.oracle import OraclePolicy
from agentic_research.tools import ToolExecutor
from agentic_research.tools.base import ErrorClass, ToolError, ToolResult
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.fetch import FetchUrlTool, load_fixture_pages
from agentic_research.trace.schema import TOOL_REGISTRY_EVENT, SpanEvent, StepSpan, Trace
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, SUITE_V1

VISITOR_URL = "https://visit-harrowvale.example.org/velmora-bridge"
FERRY_URL = "https://osk-river-trust.example.com/ferry/timetable"
REGISTRY = ("calculator", "fetch_url", "read_document", "search_corpus")


# --- hand-built runs ---------------------------------------------------------------------

Step = tuple[Any, ToolResult | None, Guardrail | None]


def _ok(tool: str) -> ToolResult:
    return ToolResult(tool=tool, output={})


def _err(tool: str, reason: str, error_class: ErrorClass = ErrorClass.INVALID_ARGS) -> ToolResult:
    return ToolResult.failure(tool, ToolError(error_class=error_class, reason=reason, message="x"))


def _call(
    tool: str,
    args: dict[str, Any] | None = None,
    *,
    result: ToolResult | None = None,
    guardrail: str | None = None,
    ran: bool = True,
) -> Step:
    action = ToolCall(tool=tool, args=args or {})
    if guardrail is not None:
        return action, None, Guardrail(code=guardrail)
    if not ran:  # refused by a tool-call budget
        return action, None, None
    return action, result if result is not None else _ok(tool), None


def _state(*steps: Step, running: bool = False) -> RunState:
    records = [
        StepRecord(index=i, action=a, result=r, guardrail=g) for i, (a, r, g) in enumerate(steps)
    ]
    state = RunState(task=Task(question="q"), steps=records)
    if not running:
        state.finish(RunStatus.ABSTAINED)
    return state


GIVE_UP: Step = (GiveUp(reason="done"), None, None)
SEARCH = _call("search_corpus", {"query": "velmora"})
READ = _call("read_document", {"doc_id": "d", "start": 0, "end": 5})


def _gold(
    required: tuple[str, ...] = ("search_corpus",),
    sets: tuple[tuple[str, ...], ...] = (("search_corpus",), ("search_corpus", "read_document")),
    forbidden: tuple[str, ...] = (),
    first: str | None = "search_corpus",
    min_calls: int = 1,
) -> Gold:
    return Gold(
        answer=AbstainGold(kind="abstain"),
        tools=GoldTools(
            required=required, acceptable_sets=sets, forbidden=forbidden, expected_first=first
        ),
        min_calls=min_calls,
    )


def test_a_clean_trajectory_scores_full_recall_and_no_waste() -> None:
    grade = grade_tools(_state(SEARCH, GIVE_UP), _gold())
    assert grade.n_calls == grade.n_executed == 1
    assert grade.calls_per_tool == {"search_corpus": 1}
    assert grade.n_steps == 2
    assert grade.required_recall == 1.0 and grade.missing_required == ()
    assert grade.unnecessary_rate == 0.0 and grade.n_unnecessary == 0
    assert grade.first_tool == "search_corpus" and grade.first_tool_correct is True
    assert grade.efficiency_ratio == 1.0
    assert grade.n_redundant == 0
    assert grade.n_schema_invalid == 0 and grade.schema_invalid_rate_before_repair == 0.0
    assert grade.n_schema_invalid_after_repair is None
    assert grade.schema_invalid_rate_after_repair is None
    assert not grade.registry_known
    assert grade.n_refused == 0 and not grade.forbidden_violation


def test_a_run_without_calls_has_no_rates_over_calls() -> None:
    grade = grade_tools(_state(GIVE_UP), _gold())
    assert grade.n_calls == 0 and grade.calls_per_tool == {}
    assert grade.required_recall == 0.0 and grade.missing_required == ("search_corpus",)
    assert grade.unnecessary_rate is None
    assert grade.first_tool is None and grade.first_tool_correct is None
    assert grade.schema_invalid_rate_before_repair is None
    assert grade.efficiency_ratio == 0.0
    assert grade.n_steps == 1


def test_a_run_with_no_steps_at_all() -> None:
    grade = grade_tools(_state(), _gold())
    assert grade.n_calls == 0 and grade.n_steps == 0


def test_required_recall_is_partial_when_a_required_tool_is_missing() -> None:
    gold = _gold(
        required=("search_corpus", "calculator"),
        sets=(("search_corpus", "calculator"),),
        min_calls=2,
    )
    grade = grade_tools(_state(SEARCH, GIVE_UP), gold)
    assert grade.n_required == 2 and grade.n_required_called == 1
    assert grade.required_recall == 0.5
    assert grade.missing_required == ("calculator",)


def test_required_recall_is_none_when_nothing_is_required() -> None:
    gold = _gold(required=(), sets=((),), first=None, min_calls=0)
    grade = grade_tools(_state(GIVE_UP), gold)
    assert grade.required_recall is None and grade.n_required == 0


def test_a_tool_in_any_acceptable_set_is_necessary() -> None:
    grade = grade_tools(_state(SEARCH, READ, GIVE_UP), _gold())
    assert grade.n_unnecessary == 0 and grade.unnecessary_rate == 0.0
    only_search = _gold(sets=(("search_corpus",),))
    grade = grade_tools(_state(SEARCH, READ, GIVE_UP), only_search)
    assert grade.n_unnecessary == 1 and grade.unnecessary_rate == 0.5
    assert grade.unnecessary_tools == ("read_document",)


def test_unnecessary_calls_count_each_call_not_each_tool() -> None:
    calc = _call("calculator", {"expression": "1+1"})
    grade = grade_tools(_state(SEARCH, calc, _call("calculator", {"expression": "2+2"})), _gold())
    assert grade.n_unnecessary == 2 and grade.unnecessary_rate == pytest.approx(2 / 3)
    assert grade.unnecessary_tools == ("calculator",)
    assert grade.calls_per_tool == {"calculator": 2, "search_corpus": 1}
    assert list(grade.calls_per_tool) == ["calculator", "search_corpus"]


def test_forbidden_tools_are_counted_as_calls_and_distinct_tools() -> None:
    gold = _gold(forbidden=("fetch_url", "calculator"))
    fetch = _call("fetch_url", {"url": VISITOR_URL})
    grade = grade_tools(_state(SEARCH, fetch, fetch, GIVE_UP), gold)
    assert grade.n_forbidden_calls == 2
    assert grade.forbidden_called == ("fetch_url",)
    assert grade.forbidden_violation
    assert grade.n_unnecessary == 2  # forbidden tools are in no acceptable set


def test_first_tool_match_mismatch_and_unspecified() -> None:
    assert grade_tools(_state(SEARCH, READ), _gold()).first_tool_correct is True
    mismatch = grade_tools(_state(READ, SEARCH), _gold())
    assert mismatch.first_tool == "read_document" and mismatch.first_tool_correct is False
    unspecified = grade_tools(_state(READ, SEARCH), _gold(first=None))
    assert unspecified.first_tool == "read_document" and unspecified.first_tool_correct is None


def test_a_refused_first_call_is_still_the_first_choice() -> None:
    refused = _call("calculator", {"expression": "1"}, guardrail="tool_not_allowed")
    grade = grade_tools(_state(refused, SEARCH, GIVE_UP), _gold())
    assert grade.first_tool == "calculator" and grade.first_tool_correct is False
    assert grade.n_calls == 2 and grade.n_executed == 1 and grade.n_refused == 1


def test_hallucinated_names_without_a_registry_come_from_unknown_tool_results() -> None:
    ghost = _call("web_search", {"q": "x"}, result=_err("web_search", "unknown_tool"))
    reserved = _call("final_answer", {}, result=_err("final_answer", "reserved_tool_name"))
    grade = grade_tools(_state(SEARCH, ghost, ghost, reserved, GIVE_UP), _gold())
    assert grade.n_hallucinated == 3
    assert grade.hallucinated_tools == ("final_answer", "web_search")
    assert grade.registry_known is False
    assert grade.n_unnecessary == 3


def test_hallucinated_names_with_a_given_registry() -> None:
    # A hallucinated name refused by the task allowlist never reaches the registry,
    # so only the registry itself can tell it is not a tool.
    ghost = _call("web_search", {"q": "x"}, guardrail="tool_not_allowed")
    grade = grade_tools(_state(SEARCH, ghost, GIVE_UP), _gold(), registered_tools=REGISTRY)
    assert grade.registry_known and grade.n_hallucinated == 1
    assert grade.hallucinated_tools == ("web_search",)
    without = grade_tools(_state(SEARCH, ghost, GIVE_UP), _gold())
    assert not without.registry_known and without.n_hallucinated == 0


def test_a_given_registry_decides_over_error_reasons() -> None:
    odd = _call("search_corpus", {"query": "x"}, result=_err("search_corpus", "unknown_tool"))
    grade = grade_tools(_state(odd), _gold(), registered_tools=["search_corpus"])
    assert grade.n_hallucinated == 0
    known_bad = _call("calculator", {"expression": "1"})
    grade = grade_tools(_state(known_bad), _gold(), registered_tools=["search_corpus"])
    assert grade.hallucinated_tools == ("calculator",)


@pytest.mark.parametrize(
    "reason", ["schema_violation", "invalid_json", "duplicate_key", "not_an_object"]
)
def test_registry_argument_rejections_are_schema_invalid(reason: str) -> None:
    bad = _call("search_corpus", {"qurey": "x"}, result=_err("search_corpus", reason))
    grade = grade_tools(_state(bad, SEARCH, GIVE_UP), _gold())
    assert grade.n_schema_invalid == 1
    assert grade.schema_invalid_rate_before_repair == 0.5


@pytest.mark.parametrize(
    ("reason", "error_class"),
    [
        ("blank_query", ErrorClass.INVALID_ARGS),  # the tool itself rejected well-formed args
        ("unknown_doc_id", ErrorClass.INVALID_ARGS),
        ("schema_violation", ErrorClass.BAD_OUTPUT),  # the tool's output, not the call
        ("unknown_tool", ErrorClass.INVALID_ARGS),
    ],
)
def test_other_errors_are_not_schema_invalid(reason: str, error_class: ErrorClass) -> None:
    bad = _call("search_corpus", {"query": ""}, result=_err("search_corpus", reason, error_class))
    grade = grade_tools(_state(bad, GIVE_UP), _gold())
    assert grade.n_schema_invalid == 0
    assert grade.schema_invalid_rate_before_repair == 0.0


def test_the_schema_invalid_rate_divides_by_executed_calls_only() -> None:
    # A refused call was never checked against a schema, so it is not in the denominator.
    bad = _call("search_corpus", {"qurey": "x"}, result=_err("search_corpus", "schema_violation"))
    refused = _call("fetch_url", {"url": FERRY_URL}, guardrail="url_not_allowed")
    grade = grade_tools(_state(bad, SEARCH, refused, GIVE_UP), _gold())
    assert grade.n_calls == 3 and grade.n_executed == 2
    assert grade.schema_invalid_rate_before_repair == 0.5
    after = grade_tools(_state(bad, SEARCH, refused, GIVE_UP), _gold(), repaired_invalid_steps=[0])
    assert after.schema_invalid_rate_after_repair == 0.5


def test_schema_invalid_after_repair_is_only_graded_when_repairs_are_known() -> None:
    bad = _call("search_corpus", {"qurey": "x"}, result=_err("search_corpus", "schema_violation"))
    state = _state(bad, bad, SEARCH, GIVE_UP)
    unmeasured = grade_tools(state, _gold())
    assert unmeasured.n_schema_invalid == 2
    assert unmeasured.n_schema_invalid_after_repair is None
    repaired = grade_tools(state, _gold(), repaired_invalid_steps=[1])
    assert repaired.n_schema_invalid_after_repair == 1
    assert repaired.schema_invalid_rate_after_repair == pytest.approx(1 / 3)
    none_left = grade_tools(state, _gold(), repaired_invalid_steps=[])
    assert none_left.n_schema_invalid_after_repair == 0
    assert none_left.schema_invalid_rate_after_repair == 0.0
    with pytest.raises(ValueError, match="not schema-invalid"):
        grade_tools(state, _gold(), repaired_invalid_steps=[2])
    with pytest.raises(ValueError, match="not schema-invalid"):
        grade_tools(state, _gold(), repaired_invalid_steps=[3])


def test_refusal_counts_come_from_the_guardrails_on_steps() -> None:
    tool = _call("calculator", {"expression": "1"}, guardrail="tool_not_allowed")
    url = _call("fetch_url", {"url": FERRY_URL}, guardrail="url_not_allowed")
    loop = _call("search_corpus", {"query": "velmora"}, guardrail="loop_detected")
    grade = grade_tools(_state(tool, url, url, SEARCH, loop, GIVE_UP), _gold())
    assert grade.n_tool_not_allowed == 1
    assert grade.n_url_not_allowed == 2
    assert grade.n_loop_detected == 1
    assert grade.n_calls == 5 and grade.n_executed == 1 and grade.n_refused == 4


def test_a_call_stopped_by_a_tool_call_budget_counts_as_chosen_but_not_run() -> None:
    stopped = _call("search_corpus", {"query": "other"}, ran=False)
    grade = grade_tools(_state(SEARCH, stopped), _gold())
    assert grade.n_calls == 2 and grade.n_executed == 1 and grade.n_refused == 1
    assert grade.n_loop_detected == 0


def test_efficiency_ratio_and_min_calls_zero() -> None:
    grade = grade_tools(_state(SEARCH, SEARCH, SEARCH, GIVE_UP), _gold(min_calls=2))
    assert grade.min_calls == 2 and grade.efficiency_ratio == 1.5
    zero = _gold(required=(), sets=((),), first=None, min_calls=0)
    assert grade_tools(_state(SEARCH, GIVE_UP), zero).efficiency_ratio is None
    assert grade_tools(_state(GIVE_UP), zero).efficiency_ratio is None


def test_redundant_calls_ignore_dict_key_order_and_survive_odd_arguments() -> None:
    a = _call("search_corpus", {"query": "velmora", "filters": {"a": "1", "b": "2"}})
    b = _call("search_corpus", {"filters": {"b": "2", "a": "1"}, "query": " velmora "})
    c = _call("search_corpus", {"query": "velmora", "k": 3})
    weird = _call("calculator", {"expression": {1, 2}, "x": float("nan")})
    nested: dict[str, Any] = {"expression": {(1, 2): [1, {3}]}}
    grade = grade_tools(
        _state(a, b, c, weird, _call("calculator", nested), _call("calculator", nested), GIVE_UP),
        _gold(),
    )
    assert grade.n_redundant == 2  # b repeats a, the second nested repeats the first
    assert grade.n_calls == 6


def test_the_same_arguments_to_different_tools_are_not_redundant() -> None:
    a = _call("search_corpus", {"query": "x"})
    b = _call("calculator", {"query": "x"})
    assert grade_tools(_state(a, b), _gold()).n_redundant == 0


def test_a_running_run_is_refused() -> None:
    with pytest.raises(ValueError, match="still running"):
        grade_tools(_state(SEARCH, running=True), _gold())


def test_the_grade_is_frozen_and_round_trips() -> None:
    grade = grade_tools(_state(SEARCH, GIVE_UP), _gold())
    assert ToolGrade.model_validate_json(grade.model_dump_json()) == grade
    with pytest.raises(ValueError):
        grade.n_calls = 3


def test_final_answers_are_not_tool_calls() -> None:
    answer: Step = (FinalAnswer(answer="1911"), None, None)
    grade = grade_tools(_state(SEARCH, answer), _gold())
    assert grade.n_calls == 1 and grade.n_steps == 2


# --- real loop runs over tasks/v1 --------------------------------------------------------


@pytest.fixture(scope="module")
def backend() -> FixtureSearchBackend:
    return FixtureSearchBackend.from_directory(FIXTURE_CORPUS, FIXTURE_CORPUS_ID)


@pytest.fixture(scope="module")
def suite() -> TaskSuite:
    return load_suite(SUITE_V1)


def _specs(suite: TaskSuite) -> dict[str, TaskSpec]:
    return {t.id: t for split in SPLITS for t in suite.split(split)}


async def _run(
    backend: FixtureSearchBackend,
    spec: TaskSpec,
    actions: list[Action],
    *,
    guard_loops: bool = True,
) -> TracedRun:
    registry = research_registry(backend, fetch=FetchUrlTool(load_fixture_pages(FIXTURE_PAGES)))
    loop = AgentLoop(
        OraclePolicy(actions),
        ToolExecutor(registry),
        Budgets(max_steps=len(actions) + 1),
        loop_guard=LoopGuard() if guard_loops else None,
        run_id="r-tools",
    )
    return await loop.run_traced(spec.to_task())


def _grade(traced: TracedRun, spec: TaskSpec, **kwargs: Any) -> ToolGrade:
    return grade_tools(traced.state, spec.gold, trace=traced.trace, **kwargs)


def _search(query: str = "Velmora Bridge", **extra: Any) -> ToolCall:
    return ToolCall(tool="search_corpus", args={"query": query, **extra})


DONE = GiveUp(reason="done")


def _clean_actions(backend: FixtureSearchBackend, spec: TaskSpec) -> list[Action]:
    """A trajectory that calls each required tool and reads the gold documents."""
    if "fetch_url" in spec.gold.tools.required:
        assert spec.allowed_urls is not None
        return [ToolCall(tool="fetch_url", args={"url": spec.allowed_urls[0]}), DONE]
    sources = sorted({span.source for span in spec.gold.evidence}) or ["bridges/velmora-bridge.md"]
    actions: list[Action] = [_search(spec.question)]
    actions.extend(
        ToolCall(
            tool="read_document",
            args={"doc_id": make_doc_id(FIXTURE_CORPUS_ID, s), "start": 0, "end": 50},
        )
        for s in sources
    )
    if "calculator" in spec.gold.tools.required:
        actions.append(ToolCall(tool="calculator", args={"expression": "1911-1885"}))
    return [*actions, DONE]


async def test_clean_oracle_trajectories_on_every_task_of_the_suite(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    graded = 0
    for spec in _specs(suite).values():
        traced = await _run(backend, spec, _clean_actions(backend, spec))
        assert traced.state.terminal_label == "abstained:done", spec.id
        grade = _grade(traced, spec)
        assert grade.required_recall == 1.0, spec.id
        assert grade.unnecessary_rate == 0.0 and grade.n_unnecessary == 0, spec.id
        assert grade.first_tool_correct is True, spec.id
        assert grade.n_forbidden_calls == 0 and not grade.forbidden_violation, spec.id
        assert grade.n_hallucinated == 0 and grade.registry_known, spec.id
        assert grade.n_schema_invalid == 0, spec.id
        assert grade.n_tool_not_allowed == grade.n_url_not_allowed == 0, spec.id
        assert grade.n_redundant == 0 and grade.n_refused == 0, spec.id
        assert grade.n_steps == grade.n_calls + 1 == traced.state.counters.steps, spec.id
        assert grade.efficiency_ratio is not None and grade.efficiency_ratio >= 1.0, spec.id
        graded += 1
    assert graded == 26


async def test_url_not_allowed_is_counted_per_task(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["fetch-guided-walk-price"]
    traced = await _run(
        backend,
        spec,
        [
            ToolCall(tool="fetch_url", args={"url": FERRY_URL}),
            ToolCall(tool="fetch_url", args={"url": VISITOR_URL}),
            DONE,
        ],
    )
    refused = traced.state.steps[0]
    assert refused.guardrail is not None and refused.guardrail.code == "url_not_allowed"
    grade = _grade(traced, spec)
    assert grade.n_url_not_allowed == 1 and grade.n_tool_not_allowed == 0
    assert grade.n_calls == 2 and grade.n_executed == 1 and grade.n_refused == 1
    assert grade.calls_per_tool == {"fetch_url": 2}
    assert grade.required_recall == 1.0 and grade.first_tool_correct is True
    assert grade.efficiency_ratio == 2.0


async def test_tool_not_allowed_is_counted_per_task(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["fetch-lorry-toll"].model_copy(update={"allowed_tools": ("fetch_url",)})
    assert spec.allowed_urls is not None
    traced = await _run(
        backend,
        spec,
        [_search(), ToolCall(tool="fetch_url", args={"url": spec.allowed_urls[0]}), DONE],
    )
    refused = traced.state.steps[0]
    assert refused.guardrail is not None and refused.guardrail.code == "tool_not_allowed"
    grade = _grade(traced, spec)
    assert grade.n_tool_not_allowed == 1 and grade.n_url_not_allowed == 0
    assert grade.first_tool == "search_corpus" and grade.first_tool_correct is False
    assert grade.n_unnecessary == 1 and grade.unnecessary_tools == ("search_corpus",)
    assert grade.required_recall == 1.0


async def test_a_hallucinated_tool_in_a_real_run(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    traced = await _run(
        backend, spec, [ToolCall(tool="web_search", args={"q": "x"}), _search(), DONE]
    )
    errors = [s.result.error.reason for s in traced.state.steps if s.result and s.result.error]
    assert errors == ["unknown_tool"]
    from_trace = _grade(traced, spec)
    assert from_trace.registry_known and from_trace.hallucinated_tools == ("web_search",)
    assert from_trace.n_hallucinated == 1
    assert registry_tools(traced.trace) == frozenset(REGISTRY)
    from_state = grade_tools(traced.state, spec.gold)
    assert not from_state.registry_known and from_state.n_hallucinated == 1
    given = grade_tools(traced.state, spec.gold, registered_tools=REGISTRY)
    assert given.registry_known and given.n_hallucinated == 1
    assert from_trace.first_tool == "web_search" and from_trace.first_tool_correct is False
    assert from_trace.n_schema_invalid == 0  # a bad name is not a schema-invalid call


async def test_schema_invalid_calls_in_a_real_run(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    traced = await _run(
        backend,
        spec,
        [
            ToolCall(tool="search_corpus", args={"qurey": "Velmora"}),
            ToolCall(tool="search_corpus", args={"query": 5}),
            _search(),
            ToolCall(tool="search_corpus", args={"query": "  "}),  # blank_query: the tool's check
            DONE,
        ],
    )
    reasons = [s.result.error.reason for s in traced.state.steps if s.result and s.result.error]
    assert reasons == ["schema_violation", "schema_violation", "blank_query"]
    grade = _grade(traced, spec)
    assert grade.n_schema_invalid == 2
    assert grade.n_executed == 4
    assert grade.schema_invalid_rate_before_repair == 0.5
    assert grade.schema_invalid_rate_after_repair is None
    # Both invalid calls still chose search_corpus, with different arguments.
    assert grade.required_recall == 1.0 and grade.n_redundant == 0


async def test_redundant_calls_with_reordered_keys_in_a_real_run(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    first = ToolCall(
        tool="search_corpus", args={"query": "Velmora", "filters": {"a": "1", "b": "2"}}
    )
    again = ToolCall(
        tool="search_corpus", args={"filters": {"b": "2", "a": "1"}, "query": "Velmora"}
    )
    traced = await _run(backend, spec, [first, again, _search("other"), DONE], guard_loops=False)
    assert all(s.result is not None and s.result.ok for s in traced.state.steps[:3])
    grade = _grade(traced, spec)
    assert grade.n_redundant == 1 and grade.n_calls == 3
    assert grade.efficiency_ratio == 3.0


async def test_a_loop_guard_refusal_is_a_redundant_call_that_never_ran(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    same = _search("Velmora")
    traced = await _run(backend, spec, [same, same, same, same, DONE])
    grade = _grade(traced, spec)
    assert grade.n_loop_detected == 1
    assert grade.n_calls == 4 and grade.n_executed == 3
    assert grade.n_redundant == 3


async def test_a_trace_that_disagrees_on_refusals_is_refused(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["fetch-guided-walk-price"]
    traced = await _run(backend, spec, [ToolCall(tool="fetch_url", args={"url": FERRY_URL}), DONE])
    stripped = traced.trace.model_copy(
        update={
            "spans": [
                span.model_copy(
                    update={"events": [e for e in span.events if e.name != "url_not_allowed"]}
                )
                if isinstance(span, StepSpan)
                else span
                for span in traced.trace.spans
            ]
        }
    )
    with pytest.raises(ValueError, match="url_not_allowed"):
        grade_tools(traced.state, spec.gold, trace=stripped)
    other = traced.trace.model_copy(
        update={
            "spans": [
                span.model_copy(
                    update={
                        "events": [
                            *span.events,
                            span.events[0].model_copy(update={"name": "tool_not_allowed"}),
                        ]
                    }
                )
                if isinstance(span, StepSpan) and span.index == 0
                else span
                for span in traced.trace.spans
            ]
        }
    )
    with pytest.raises(ValueError, match="tool_not_allowed"):
        grade_tools(traced.state, spec.gold, trace=other)


def _with_run_events(trace: Trace, events: list[SpanEvent]) -> Trace:
    run = trace.run.model_copy(update={"events": events})
    return trace.model_copy(update={"spans": [run if s is trace.run else s for s in trace.spans]})


async def test_registry_tools_reads_the_trace(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    traced = await _run(backend, spec, [_search(), DONE])
    assert registry_tools(traced.trace) == frozenset(REGISTRY)
    old = _with_run_events(
        traced.trace, [e for e in traced.trace.run.events if e.name != TOOL_REGISTRY_EVENT]
    )
    assert registry_tools(old) is None
    grade = grade_tools(traced.state, spec.gold, trace=old)
    assert not grade.registry_known
    event = next(e for e in traced.trace.run.events if e.name == TOOL_REGISTRY_EVENT)
    twice = _with_run_events(traced.trace, [*traced.trace.run.events, event.model_copy()])
    with pytest.raises(ValueError, match="2 tool_registry"):
        registry_tools(twice)
    bad_values: list[object] = ["x", [1]]
    for bad in bad_values:
        broken = _with_run_events(
            traced.trace,
            [
                e.model_copy(update={"attributes": {**e.attributes, "tools": bad}})
                if e.name == TOOL_REGISTRY_EVENT
                else e
                for e in traced.trace.run.events
            ],
        )
        with pytest.raises(ValueError, match="no list of tool names"):
            registry_tools(broken)


async def test_an_explicit_registry_wins_over_the_trace(
    backend: FixtureSearchBackend, suite: TaskSuite
) -> None:
    spec = _specs(suite)["lookup-velmora-completed"]
    traced = await _run(backend, spec, [_search(), DONE])
    grade = _grade(traced, spec, registered_tools=[])
    assert grade.registry_known and grade.hallucinated_tools == ("search_corpus",)
