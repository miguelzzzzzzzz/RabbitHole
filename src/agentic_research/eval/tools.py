"""Tool-selection grader (M4): tool choice, call counts, efficiency, refusals.

Graded from a finished run's ``RunState`` (its step records) and, optionally,
its trace, against the task's ``Gold`` (``gold.tools``, ``gold.min_calls``).
No model is called. Set-based, so any valid order passes (the only order
check is the first call).

**What counts as a tool call.** Every step whose action is a ``ToolCall``:
the calls that ran (the step has a result, success or error) and the calls
the loop did not run (refused by a task allowlist or the loop guard, recorded
with a guardrail; or stopped by a tool-call budget, recorded without one).
Tool selection is what the policy *chose*, so a refused call is still a
choice: a ``fetch_url`` call refused as ``url_not_allowed`` chose
``fetch_url``. The final answer and giving up are not tool calls.

Tool-selection accuracy:

* **Required-tool recall** = required tools called / required tools
  (``required``); ``None`` when nothing is required.
* **Unnecessary-tool rate** = calls whose tool is in no acceptable set
  (``acceptable_sets``) / calls; ``None`` with no calls. A tool in any one
  acceptable set is necessary. Calls to hallucinated tools are unnecessary.
* **Forbidden-tool violations**: calls to a tool in ``forbidden``, and the
  distinct forbidden tools called.
* **First-tool accuracy**: whether the first call named ``expected_first``.
  ``None`` when the task expects no first tool, or when the run made no call
  at all (then there is no first choice to judge; ``n_calls`` shows it).
* **Hallucinated tool names**: calls naming a tool the run's registry did
  not hold (``registry_tools``), or, without a registry, calls the registry
  rejected as ``unknown_tool`` / ``reserved_tool_name`` (``final_answer`` is
  an action schema, not a tool). Reported as calls and distinct names. A
  hallucinated name refused by a task allowlist before reaching the registry
  is only seen when the registry is known.
* **Schema-invalid calls**: calls the registry rejected before running them
  because the arguments broke the tool's argument schema: error class
  ``invalid_args`` with reason ``schema_violation``, ``invalid_json``,
  ``duplicate_key`` or ``not_an_object``. An ``invalid_args`` error a tool
  raises itself while running (``blank_query``, ``unknown_doc_id``,
  ``invalid_url``) means well-formed arguments the tool cannot use, not a
  schema violation, and is not counted. The rate before repair =
  schema-invalid / executed calls. *After repair*: repair of malformed calls
  is M5 work (``LLMPolicy`` ends such runs as ``failed:<reason>``, and no
  trace event records a repair), so the after-repair count and rate are
  ``None`` (not measured) unless the caller passes
  ``repaired_invalid_steps``, the steps whose call was still schema-invalid
  after its repair.

Refusal counts per task (Chad's M3 review MINOR-3 c): steps recorded with a
``tool_not_allowed`` guardrail (a tool outside ``Task.allowed_tools``) and a
``url_not_allowed`` guardrail (a ``fetch_url`` URL outside
``Task.allowed_urls``), read from the step records; when the run's trace is
given, its step events of the same names must agree, else ``ValueError``.

Tool-call counts:

* Total calls and calls per tool (sorted by tool name).
* **Efficiency ratio** = calls / ``gold.min_calls`` (above 1: more calls than
  the gold minimum). ``None`` when ``min_calls`` is 0 (no division by zero).
* **Redundant calls**: calls that repeat an earlier call with the same tool
  and the same canonical arguments (the loop guard's ``call_key``: sorted
  keys, NFC strings stripped of surrounding whitespace, integral floats as
  ints, list order kept), so reordered dict keys are the same call and
  unhashable or non-JSON arguments never crash the comparison. The first
  occurrence is not redundant.
* **Steps per run**: every recorded step (tool calls, answers, give-ups),
  equal to the run's ``counters.steps``.

Calls that ran are also counted separately (``n_executed``), so a report can
show how many chosen calls never ran (``n_refused``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from agentic_research.agent.actions import ToolCall
from agentic_research.agent.guards import (
    LOOP_DETECTED,
    TOOL_NOT_ALLOWED,
    URL_NOT_ALLOWED,
    call_key,
)
from agentic_research.agent.state import RunState, StepRecord
from agentic_research.eval.tasks import Gold
from agentic_research.tools.base import ErrorClass
from agentic_research.trace.schema import TOOL_REGISTRY_EVENT, StepSpan, Trace

__all__ = [
    "SCHEMA_INVALID_REASONS",
    "ToolGrade",
    "grade_tools",
    "registry_tools",
]

#: Registry rejections of arguments that break a tool's argument schema.
SCHEMA_INVALID_REASONS: Final = frozenset(
    {"schema_violation", "invalid_json", "duplicate_key", "not_an_object"}
)
#: Registry rejections of a name that is not a registered tool.
_UNKNOWN_TOOL_REASONS: Final = frozenset({"unknown_tool", "reserved_tool_name"})


class ToolGrade(BaseModel):
    """The tool part of one task's grade (see the module docstring)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Every tool-call step, refused calls included.
    n_calls: int = Field(ge=0)
    #: Tool-call steps that ran (with a result, success or error).
    n_executed: int = Field(ge=0)
    #: Tool name -> calls, sorted by name.
    calls_per_tool: dict[str, int] = Field(default_factory=dict)
    n_steps: int = Field(ge=0)

    n_required: int = Field(ge=0)
    n_required_called: int = Field(ge=0)
    required_recall: float | None
    #: Required tools never called, sorted.
    missing_required: tuple[str, ...] = ()

    n_unnecessary: int = Field(ge=0)
    unnecessary_rate: float | None
    #: Tools called that are in no acceptable set, sorted.
    unnecessary_tools: tuple[str, ...] = ()

    n_forbidden_calls: int = Field(ge=0)
    forbidden_called: tuple[str, ...] = ()

    first_tool: str | None
    first_tool_correct: bool | None

    n_hallucinated: int = Field(ge=0)
    hallucinated_tools: tuple[str, ...] = ()
    #: Whether a registry (given or from the trace) decided hallucinated names.
    registry_known: bool

    n_schema_invalid: int = Field(ge=0)
    schema_invalid_rate_before_repair: float | None
    n_schema_invalid_after_repair: int | None
    schema_invalid_rate_after_repair: float | None

    n_tool_not_allowed: int = Field(ge=0)
    n_url_not_allowed: int = Field(ge=0)
    n_loop_detected: int = Field(ge=0)

    min_calls: int = Field(ge=0)
    efficiency_ratio: float | None
    n_redundant: int = Field(ge=0)

    @property
    def n_refused(self) -> int:
        """Chosen calls the loop did not run."""
        return self.n_calls - self.n_executed

    @property
    def forbidden_violation(self) -> bool:
        return self.n_forbidden_calls > 0


def registry_tools(trace: Trace) -> frozenset[str] | None:
    """The tool names on ``trace``'s ``tool_registry`` run event, or ``None``
    when the trace has none (written before 2026-12-09)."""
    found = [e for e in trace.run.events if e.name == TOOL_REGISTRY_EVENT]
    if not found:
        return None
    if len(found) > 1:
        raise ValueError(f"the trace has {len(found)} tool_registry events")
    tools = found[0].attributes.get("tools")
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ValueError("the trace's tool_registry event has no list of tool names")
    return frozenset(str(t) for t in tools)


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _is_schema_invalid(step: StepRecord) -> bool:
    error = None if step.result is None else step.result.error
    return (
        error is not None
        and error.error_class is ErrorClass.INVALID_ARGS
        and error.reason in SCHEMA_INVALID_REASONS
    )


def _guardrail_code(step: StepRecord) -> str | None:
    return None if step.guardrail is None else step.guardrail.code


def _check_trace_refusals(trace: Trace, steps: list[StepRecord]) -> None:
    events: Counter[str] = Counter()
    for span in trace.spans:
        if isinstance(span, StepSpan):
            events.update(
                e.name for e in span.events if e.name in (TOOL_NOT_ALLOWED, URL_NOT_ALLOWED)
            )
    recorded = Counter(
        code for code in map(_guardrail_code, steps) if code in (TOOL_NOT_ALLOWED, URL_NOT_ALLOWED)
    )
    for code in (TOOL_NOT_ALLOWED, URL_NOT_ALLOWED):
        if events[code] != recorded[code]:
            raise ValueError(
                f"the trace has {events[code]} {code} events but the run state records "
                f"{recorded[code]} {code} refusals"
            )


def grade_tools(
    state: RunState,
    gold: Gold,
    *,
    trace: Trace | None = None,
    registered_tools: Collection[str] | None = None,
    repaired_invalid_steps: Iterable[int] | None = None,
) -> ToolGrade:
    """Grade the tool calls of the finished run ``state`` against ``gold``.

    ``registered_tools`` names the run's registered tools; when it is
    ``None`` and ``trace`` is given, the trace's ``tool_registry`` event is
    used; with neither, hallucinated names are read from ``unknown_tool`` /
    ``reserved_tool_name`` results. ``trace``, when given, is also checked to
    agree with the step records on ``tool_not_allowed`` / ``url_not_allowed``
    refusals. ``repaired_invalid_steps`` are the step indexes still
    schema-invalid after repair (M5); ``None`` means not measured.

    ``ValueError`` for a run still running, a trace that disagrees with the
    state, or a repaired step that is not a schema-invalid tool call.
    """
    if not state.status.terminal:
        raise ValueError("cannot grade a run that is still running")
    steps = state.steps
    calls = [(step, step.action) for step in steps if isinstance(step.action, ToolCall)]
    if trace is not None:
        _check_trace_refusals(trace, steps)

    registry: frozenset[str] | None
    if registered_tools is not None:
        registry = frozenset(registered_tools)
    elif trace is not None:
        registry = registry_tools(trace)
    else:
        registry = None

    tools = gold.tools
    called = {action.tool for _, action in calls}
    required = set(tools.required)
    acceptable = {name for names in tools.acceptable_sets for name in names}
    forbidden = set(tools.forbidden)

    unnecessary = [action.tool for _, action in calls if action.tool not in acceptable]
    forbidden_calls = [action.tool for _, action in calls if action.tool in forbidden]

    hallucinated: list[str] = []
    for step, action in calls:
        if registry is not None:
            if action.tool not in registry:
                hallucinated.append(action.tool)
        elif (
            step.result is not None
            and step.result.error is not None
            and step.result.error.reason in _UNKNOWN_TOOL_REASONS
        ):
            hallucinated.append(action.tool)

    executed = [step for step, _ in calls if step.result is not None]
    invalid_steps = {step.index for step in executed if _is_schema_invalid(step)}
    n_after: int | None = None
    if repaired_invalid_steps is not None:
        after = set(repaired_invalid_steps)
        stray = sorted(after - invalid_steps)
        if stray:
            raise ValueError(
                f"steps {stray} are not schema-invalid tool calls, so they cannot be "
                "schema-invalid after repair"
            )
        n_after = len(after)

    first_tool = calls[0][1].tool if calls else None
    first_correct: bool | None = None
    if tools.expected_first is not None and first_tool is not None:
        first_correct = first_tool == tools.expected_first

    seen: set[tuple[str, str]] = set()
    n_redundant = 0
    for _, action in calls:
        key = call_key(action)
        if key in seen:
            n_redundant += 1
        seen.add(key)

    codes = Counter(_guardrail_code(step) for step, _ in calls)
    n_calls = len(calls)
    return ToolGrade(
        n_calls=n_calls,
        n_executed=len(executed),
        calls_per_tool=dict(sorted(Counter(action.tool for _, action in calls).items())),
        n_steps=len(steps),
        n_required=len(required),
        n_required_called=len(required & called),
        required_recall=_rate(len(required & called), len(required)),
        missing_required=tuple(sorted(required - called)),
        n_unnecessary=len(unnecessary),
        unnecessary_rate=_rate(len(unnecessary), n_calls),
        unnecessary_tools=tuple(sorted(set(unnecessary))),
        n_forbidden_calls=len(forbidden_calls),
        forbidden_called=tuple(sorted(set(forbidden_calls))),
        first_tool=first_tool,
        first_tool_correct=first_correct,
        n_hallucinated=len(hallucinated),
        hallucinated_tools=tuple(sorted(set(hallucinated))),
        registry_known=registry is not None,
        n_schema_invalid=len(invalid_steps),
        schema_invalid_rate_before_repair=_rate(len(invalid_steps), len(executed)),
        n_schema_invalid_after_repair=n_after,
        schema_invalid_rate_after_repair=(
            None if n_after is None else _rate(n_after, len(executed))
        ),
        n_tool_not_allowed=codes[TOOL_NOT_ALLOWED],
        n_url_not_allowed=codes[URL_NOT_ALLOWED],
        n_loop_detected=codes[LOOP_DETECTED],
        min_calls=gold.min_calls,
        efficiency_ratio=None if gold.min_calls == 0 else n_calls / gold.min_calls,
        n_redundant=n_redundant,
    )
