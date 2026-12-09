"""The budgeted agent loop (ADR-0001, ADR-0006).

One iteration is: budget check, policy (bounded by the step timeout and the
run deadline), then either the verifier hook (`FinalAnswer`, bounded the
same way), abstention (`GiveUp`) or, for a `ToolCall`, the budget re-check,
the loop guard and the tool executor. Each recorded step is then shaped into
an observation for the policy (`agentic_research.agent.observations`). The
loop owns every state transition and never raises for a policy, verifier or
tool failure: each run ends in a terminal `RunState`.

Budget rules:

- Before each policy call, `Budgets.exhausted` is checked; the first
  exhausted budget ends the run as ``budget_exhausted:<kind>``.
- A `ToolCall` is checked again (now including the per-tool limit and any
  tokens or time the policy just used) before it runs. A refused call is
  recorded as a step without a result.
- ``max_tokens`` is soft: usage is charged after the policy returns
  (`Decision.tokens`, or `PolicyFailure.tokens` for a reply that failed to
  parse), so the counter can pass the limit by at most one policy call's
  usage. A `FinalAnswer` or `GiveUp` from that call is still honoured (it
  costs nothing more); a `ToolCall` is refused.
- The deadline is hard for everything the loop awaits. The policy call and
  the verifier each run under ``asyncio.timeout`` of the step timeout or the
  time left before the deadline, whichever is shorter; when the deadline is
  the bound that fired, the run ends as ``budget_exhausted:deadline``,
  otherwise as ``failed:policy_timeout`` / ``failed:verifier_timeout``. An
  answer accepted by a verifier that returned at or after the deadline (on
  the loop's clock) is not honoured: the run ends as
  ``budget_exhausted:deadline``. The deadline is passed to the executor as an
  absolute time on the executor's clock, so tool timeouts are shortened to
  it and a retry whose backoff would cross it is skipped. Policy, verifier
  and tool time, backoff sleeps included, is charged to ``elapsed_s`` (plus
  ``tool_attempts``/``backoff_s``). Overshoot past the deadline is limited
  to cancellation latency.
- Once a time limit has fired, the call's outcome never counts: a policy or
  verifier that catches the cancellation and then returns, or raises
  something else, ends the run exactly as if it had let the cancellation
  through (``budget_exhausted:deadline`` or ``failed:*_timeout``), with a
  ``late_result_ignored`` step event saying what came back. Usage a late
  `Decision` or `PolicyFailure` reports is still charged. A call that
  swallows the cancellation and keeps running is not cancelled again, so
  its overshoot is unbounded: policies and verifiers must let
  ``CancelledError`` propagate.
- A rejected answer costs one repair; the run ends as
  ``budget_exhausted:repairs`` once repairs exceed ``max_repairs``.

Time: budgets and tool deadlines use the executor's clock, while policy and
tool timeouts run on the event loop's clock via ``asyncio.timeout``. In
production both are monotonic seconds; tests inject a fake executor clock.

Per-task allowlists (`agentic_research.agent.guards.task_refusal`,
ADR-0007): a `ToolCall` that passed the budget re-check but names a tool
outside ``Task.allowed_tools``, or is a ``fetch_url`` call whose ``url`` no
``Task.allowed_urls`` entry allows, is not run: it is recorded with a
``tool_not_allowed`` / ``url_not_allowed`` guardrail (one step, no tool-call
budget, no executor attempt) and a step event of the same name (``tool``,
and for a URL refusal ``url``, the requested URL flattened to one line and
cut to `MAX_TRACED_URL_CHARS`, or null when it is not a string). The run
continues, so the policy can use an allowed tool, answer or give up; a
policy that keeps calling outside the allowlist runs into ``max_steps``.
The check comes before loop detection, so refused calls never count as
having run.

Loop detection (`agentic_research.agent.guards`): a `ToolCall` that passed
the budget re-check and the task allowlists but repeats an identical call that already ran
``max_identical_calls`` times is not run; it is recorded with a
``loop_detected`` guardrail (one step, no tool-call budget). Repeating it once
more ends the run as ``failed:loop``. ``loop_guard=None`` disables this.

A policy that raises `PolicyFailure` ends the run as ``failed:<reason>``
with its reason code; any other policy exception is ``failed:policy_error``.

Tracing (`agentic_research.agent.tracing`, ADR-0008): `AgentLoop.run_traced`
returns the final state plus a trace with a span for the run, every step,
every provider call the policy reports and every tool attempt; `run` is the
same loop without returning the trace.
When the registry's ``fetch_url`` is the built-in `FetchUrlTool`, the run
span also gets a ``fetch_config`` event (`fetch_config`: fixture page count
and digest, how many pages are citable corpus documents, live-fetch switch
and host allowlist, read when the run starts);
a custom tool registered under that name gets none. Every traced run's span
also gets a ``tool_registry`` event (the sorted names of every registered
tool), so the M4 gate can refuse a run that had ``fetch_url`` but no
``fetch_config`` (`agentic_research.trace.gate`).
A tool step whose evidence result returned spans the policy was not shown in
full (passages dropped from a cut ``search_corpus`` observation, a truncated
``read_document`` or citable ``fetch_url`` slice, a result with no observation;
`agentic_research.agent.evidence`) gets an ``evidence_dropped_truncated``
step event with ``tool``, ``shown`` and ``dropped`` counts and a ``reason``
(``truncated`` or ``no_observation``; ADR-0004), so a trace shows when and
why truncation cost grounding.

Injection flags (`agentic_research.guardrails`, ADR-0007): every tool result
that ran (success or error) is scanned by the pattern-based injection
detector. A result with matches gets an ``injection_flagged`` step event with
``tool``, ``count``, the sorted distinct ``patterns`` and up to
`MAX_TRACED_FLAGS` ``flags`` (``pattern``, ``field``, ``start``, ``end``;
offsets into that field's string). The whole result is scanned, so the
event's ``count`` and ``flags`` can include text the policy was never shown
(passages dropped from a cut observation, text past the limit); the evidence
store's ``injection_ranges`` cover only spans shown in full, in document
offsets. A flag is recorded, never acted on: the run continues exactly as it
would have.

Evidence tools: the loop refuses to start (``ValueError``) if the executor's
registry has a tool named ``search_corpus`` or ``read_document`` whose
``output_model`` is not that tool's output model, since the evidence store
reads results by tool name. A run must not end ``abstained`` (the policy
gave up) or ``succeeded`` when its evidence could not be read. If such a
tool is registered after the loop was built, its first successful result
gets an ``evidence_unreadable`` step event and ends the run as
``failed:evidence_unreadable`` at once.
"""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from agentic_research.agent.actions import FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.evidence import (
    drop_reason,
    misconfigured_evidence_tools,
    step_evidence,
)
from agentic_research.agent.guards import (
    LOOP,
    LOOP_DETECTED,
    URL_NOT_ALLOWED,
    LoopCheck,
    LoopGuard,
    task_refusal,
)
from agentic_research.agent.observations import ObservationShaper, one_line
from agentic_research.agent.policy import Decision, Policy, PolicyFailure, ProviderCallInfo
from agentic_research.agent.state import (
    BudgetKind,
    Budgets,
    Guardrail,
    Observation,
    RunState,
    RunStatus,
    StepRecord,
    Task,
    Verdict,
)
from agentic_research.agent.tracing import TraceRecorder
from agentic_research.agent.verifier import AcceptAll, Verifier, verifier_label
from agentic_research.guardrails import scan_result
from agentic_research.tools.base import ErrorClass, ToolContext, ToolResult
from agentic_research.tools.executor import ToolExecutor
from agentic_research.tools.fetch import FETCH_URL, FetchUrlTool
from agentic_research.tools.registry import ToolRegistry
from agentic_research.trace.schema import (
    ANSWER_ACCEPTED_EVENT,
    ANSWER_AFTER_DEADLINE_EVENT,
    ConfiguredBudgets,
    CorpusConfig,
    FetchConfig,
    RunConfig,
    ToolFormat,
    ToolRegistryConfig,
    Trace,
)

POLICY_TIMEOUT = "policy_timeout"
POLICY_ERROR = "policy_error"
INVALID_ACTION = "invalid_action"
VERIFIER_ERROR = "verifier_error"
VERIFIER_TIMEOUT = "verifier_timeout"
#: Step events: the verifier accepted the answer (attributes: ``claims``,
#: ``citations``), and an accepted answer that came at or after the deadline.
ANSWER_ACCEPTED = ANSWER_ACCEPTED_EVENT
ANSWER_AFTER_DEADLINE = ANSWER_AFTER_DEADLINE_EVENT
ANSWER_REJECTED = "answer_rejected"
LATE_RESULT_IGNORED = "late_result_ignored"
#: Step event: an evidence tool returned spans the policy was not shown in full.
EVIDENCE_DROPPED_TRUNCATED = "evidence_dropped_truncated"
#: Step event: the injection detector flagged instruction-like text in a tool result.
INJECTION_FLAGGED = "injection_flagged"
#: At most this many flags are listed on one ``injection_flagged`` event (``count``
#: always has the total).
MAX_TRACED_FLAGS = 16
#: Most characters of a refused ``fetch_url`` URL recorded on its ``url_not_allowed`` event.
MAX_TRACED_URL_CHARS = 200
#: Step event and failure reason: a result under an evidence tool's name does not
#: fit that tool's output model.
EVIDENCE_UNREADABLE = "evidence_unreadable"
DEFAULT_LOOP_GUARD = LoopGuard()
_RUN_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


@dataclass(frozen=True)
class _Stop:
    status: RunStatus
    detail: str | BudgetKind
    error_class: ErrorClass = ErrorClass.PERMANENT
    message: str = ""
    tokens: int = 0


@dataclass(frozen=True)
class TracedRun:
    """A finished run and its trace."""

    state: RunState
    trace: Trace


class AgentLoop:
    """Runs one task to a terminal state under `Budgets`.

    ``max_steps`` is required so that every run terminates whatever the
    policy does. ``step_timeout_s`` bounds each policy call and each
    verifier call; the deadline bounds them too when it is closer.
    """

    def __init__(
        self,
        policy: Policy,
        executor: ToolExecutor,
        budgets: Budgets,
        *,
        verifier: Verifier | None = None,
        step_timeout_s: float | None = None,
        run_id: str = "run",
        loop_guard: LoopGuard | None = DEFAULT_LOOP_GUARD,
        shaper: ObservationShaper | None = None,
    ) -> None:
        if budgets.max_steps is None:
            raise ValueError("AgentLoop needs budgets.max_steps so every run terminates")
        valid_timeout = step_timeout_s is None or (
            math.isfinite(step_timeout_s) and step_timeout_s > 0
        )
        if not valid_timeout:
            raise ValueError("step_timeout_s must be a finite number > 0")
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ValueError("run_id must be 1-64 characters from [A-Za-z0-9_.:-] (a trace id)")
        problems = misconfigured_evidence_tools(executor.registry)
        if problems:
            raise ValueError("AgentLoop refuses the tool registry: " + "; ".join(problems))
        self._policy = policy
        self._executor = executor
        self._budgets = budgets
        self._verifier: Verifier = verifier if verifier is not None else AcceptAll()
        self._step_timeout_s = step_timeout_s
        self._run_id = run_id
        self._loop_guard = loop_guard
        self._shaper = shaper if shaper is not None else ObservationShaper()

    async def run(self, task: Task) -> RunState:
        """Run ``task`` to a terminal state (the trace is built and dropped)."""
        return (await self.run_traced(task)).state

    async def run_traced(
        self,
        task: Task,
        *,
        provider: str = "none",
        model: str | None = None,
        tool_format: ToolFormat | None = None,
        started_at: datetime | None = None,
        corpus: CorpusConfig | None = None,
    ) -> TracedRun:
        """Run ``task`` and return the final state with its trace.

        ``provider``, ``model`` and ``tool_format`` describe the policy on the
        run span (``none`` for policies that call no model); ``started_at``
        is the header's wall-clock start (now, in UTC, by default).
        ``corpus`` names the corpus the research tools search, if any. The
        run span's ``run_config`` event records it with the verifier label,
        the executor's seed, the step timeout and every budget limit; a
        ``tool_registry`` event records the sorted names of every registered
        tool, and a built-in ``fetch_url`` adds a ``fetch_config`` event
        (`fetch_config`).
        """
        started_at = started_at if started_at is not None else datetime.now(UTC)
        config = RunConfig(
            verifier=verifier_label(self._verifier),
            corpus=corpus,
            seed=self._executor.seed,
            step_timeout_s=self._step_timeout_s,
            budgets=ConfiguredBudgets(**self._budgets.model_dump()),
        )
        registry = ToolRegistryConfig(tools=sorted(self._executor.registry.names))
        fetch = fetch_config(self._executor.registry)
        state = RunState(task=task, seed=self._executor.seed)
        clock = self._executor.clock
        start = clock()
        deadline = None if self._budgets.deadline_s is None else start + self._budgets.deadline_s
        rec = TraceRecorder(start)

        def tick() -> None:
            state.counters.elapsed_s = max(0.0, clock() - start)

        while not state.terminal:
            tick()
            kind = self._budgets.exhausted(state.counters)
            if kind is not None:
                state.finish(RunStatus.BUDGET_EXHAUSTED, detail=kind)
                break
            policy_start = clock()
            rec.begin_step(len(state.steps), policy_start)
            decision, calls = await self._decide(state, deadline, rec)
            rec.provider_calls(calls, policy_start, clock())
            tick()
            state.counters.tokens += decision.tokens
            if isinstance(decision, _Stop):
                if decision.status is RunStatus.FAILED:
                    rec.fail(decision.error_class, decision.message)
                state.finish(decision.status, detail=decision.detail)
                break
            action = decision.action
            if isinstance(action, GiveUp):
                self._record(state, action)
                state.finish(RunStatus.ABSTAINED, detail=action.reason)
            elif isinstance(action, FinalAnswer):
                await self._answer(state, action, deadline, rec)
            else:
                await self._call_tool(state, action, deadline, rec)
            tick()
            rec.end_step(clock())
        trace = rec.build(
            state,
            self._budgets,
            at=clock(),
            run_id=self._run_id,
            started_at=started_at,
            provider=provider,
            model=model,
            tool_format=tool_format,
            config=config,
            registry=registry,
            fetch=fetch,
        )
        return TracedRun(state=state, trace=trace)

    async def _decide(
        self, state: RunState, deadline: float | None, rec: TraceRecorder
    ) -> tuple[Decision | _Stop, tuple[ProviderCallInfo, ...]]:
        """The policy's decision (or why the run stops) and the provider calls it reported.

        Once the time limit has fired, whatever the policy does next (return a
        decision after swallowing the cancellation, or raise something other
        than ``CancelledError``) is a timeout: the result is not used, and a
        ``late_result_ignored`` step event records what came back.
        """
        bound = self._time_limit(deadline)
        if bound is None:
            return _Stop(RunStatus.BUDGET_EXHAUSTED, BudgetKind.DEADLINE), ()
        limit, deadline_binds = bound
        try:
            async with asyncio.timeout(limit) as scope:
                raw = await self._policy.next_action(state.model_copy(deep=True))
        except TimeoutError:
            if scope.expired():
                return _policy_timed_out(limit, deadline_binds), ()
            # the policy raised its own TimeoutError
            return _Stop(RunStatus.FAILED, POLICY_ERROR, message="policy raised TimeoutError"), ()
        except PolicyFailure as exc:  # the policy's own classified failure
            if scope.expired():  # raised after its call was cancelled
                rec.step_event(LATE_RESULT_IGNORED, at=None, outcome=f"raised {exc.reason}")
                return _policy_timed_out(limit, deadline_binds, tokens=exc.tokens), exc.calls
            stop = _Stop(
                RunStatus.FAILED,
                exc.reason,
                _failure_class(exc),
                exc.message or exc.reason,
                tokens=exc.tokens,
            )
            return stop, exc.calls
        except Exception as exc:  # a broken policy must not crash the loop
            if scope.expired():  # e.g. caught the cancellation, then raised something else
                rec.step_event(LATE_RESULT_IGNORED, at=None, outcome=f"raised {type(exc).__name__}")
                return _policy_timed_out(limit, deadline_binds), ()
            message = f"policy raised {type(exc).__name__}"
            return _Stop(RunStatus.FAILED, POLICY_ERROR, message=message), ()
        if scope.expired():  # the policy swallowed the cancellation and returned anyway
            rec.step_event(LATE_RESULT_IGNORED, at=None, outcome="returned")
            if isinstance(raw, Decision):  # its usage was still spent
                return _policy_timed_out(limit, deadline_binds, tokens=raw.tokens), raw.calls
            return _policy_timed_out(limit, deadline_binds), ()
        if isinstance(raw, Decision):
            return raw, raw.calls
        if isinstance(raw, ToolCall | FinalAnswer | GiveUp):
            return Decision(action=raw), ()
        message = f"policy returned {type(raw).__name__}, not an action"
        return _Stop(RunStatus.FAILED, INVALID_ACTION, message=message), ()

    def _time_limit(self, deadline: float | None) -> tuple[float | None, bool] | None:
        """The bound for one awaited policy or verifier call.

        ``(limit, deadline_binds)``: the step timeout, or the time left before
        the deadline when that is shorter (``deadline_binds`` is then true).
        None when no time is left.
        """
        limit = self._step_timeout_s
        if deadline is None:
            return limit, False
        remaining = deadline - self._executor.clock()
        if remaining <= 0:
            return None
        if limit is None or remaining < limit:
            return remaining, True
        return limit, False

    async def _answer(
        self, state: RunState, action: FinalAnswer, deadline: float | None, rec: TraceRecorder
    ) -> None:
        bound = self._time_limit(deadline)
        if bound is None:  # the policy used up the deadline; the answer is not verified
            self._record(state, action)
            state.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.DEADLINE)
            return
        limit, deadline_binds = bound
        try:
            async with asyncio.timeout(limit) as scope:
                verdict = await self._verifier.verify(action, state.model_copy(deep=True))
        except TimeoutError:
            self._record(state, action)
            if scope.expired():
                _verifier_timed_out(state, rec, limit, deadline_binds)
            else:  # the verifier raised its own TimeoutError
                rec.fail(ErrorClass.PERMANENT, "verifier raised TimeoutError")
                state.finish(RunStatus.FAILED, detail=VERIFIER_ERROR)
            return
        except Exception as exc:
            self._record(state, action)
            if scope.expired():  # e.g. caught the cancellation, then raised something else
                rec.step_event(LATE_RESULT_IGNORED, at=None, outcome=f"raised {type(exc).__name__}")
                _verifier_timed_out(state, rec, limit, deadline_binds)
            else:
                rec.fail(ErrorClass.PERMANENT, f"verifier raised {type(exc).__name__}")
                state.finish(RunStatus.FAILED, detail=VERIFIER_ERROR)
            return
        if scope.expired():  # the verifier swallowed the cancellation and returned anyway
            self._record(state, action)
            rec.step_event(LATE_RESULT_IGNORED, at=None, outcome="returned")
            _verifier_timed_out(state, rec, limit, deadline_binds)
            return
        if not isinstance(verdict, Verdict):
            self._record(state, action)
            rec.fail(ErrorClass.PERMANENT, f"verifier returned {type(verdict).__name__}")
            state.finish(RunStatus.FAILED, detail=VERIFIER_ERROR)
            return
        self._record(state, action, verdict=verdict)
        if verdict.accepted:
            rec.step_event(
                ANSWER_ACCEPTED,
                at=None,
                claims=len(action.claims),
                citations=sum(len(claim.citations) for claim in action.claims),
            )
        if verdict.accepted and deadline is not None and self._executor.clock() >= deadline:
            # Accepted, but only at or after the deadline (cancellation latency, or a
            # verifier that advanced the loop's clock without the event loop seeing it).
            rec.step_event(ANSWER_AFTER_DEADLINE, at=None)
            state.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.DEADLINE)
        elif verdict.accepted:
            state.finish(RunStatus.SUCCEEDED, answer=action.answer)
        else:
            rec.step_event(ANSWER_REJECTED, at=None, reason=verdict.reason)
            state.counters.repairs += 1

    async def _call_tool(
        self, state: RunState, action: ToolCall, deadline: float | None, rec: TraceRecorder
    ) -> None:
        kind = self._budgets.exhausted(state.counters, tool=action.tool)
        if kind is not None:
            self._record(state, action)
            state.finish(RunStatus.BUDGET_EXHAUSTED, detail=kind)
            return
        refusal = task_refusal(state.task, action)
        if refusal is not None:
            self._record(state, action, guardrail=refusal)
            if refusal.code == URL_NOT_ALLOWED:
                url = action.args.get("url")
                shown = one_line(url, MAX_TRACED_URL_CHARS) if isinstance(url, str) else None
                rec.step_event(refusal.code, at=None, tool=action.tool, url=shown)
            else:
                rec.step_event(refusal.code, at=None, tool=action.tool)
            return
        if self._loop_guard is not None:
            check = self._loop_guard.check(state.steps, action)
            if check is not LoopCheck.OK:
                guardrail = Guardrail(code=LOOP_DETECTED, message=self._loop_guard.message(action))
                self._record(state, action, guardrail=guardrail)
                rec.step_event(LOOP_DETECTED, at=None, tool=action.tool)
                if check is LoopCheck.STOP:
                    rec.fail(ErrorClass.PERMANENT, guardrail.message or LOOP)
                    state.finish(RunStatus.FAILED, detail=LOOP)
                return
        ctx = ToolContext(run_id=self._run_id, step=len(state.steps))
        handed_over = self._executor.clock()
        execution = await self._executor.execute(action.tool, action.args, ctx, deadline=deadline)
        rec.tool_execution(action, execution, handed_over)
        counters = state.counters
        counters.count_tool_call(action.tool)
        counters.tool_attempts += len(execution.attempts)
        counters.backoff_s += execution.total_backoff_s
        record, observation = self._record(state, action, result=execution.result)
        flags = scan_result(execution.result)
        if flags:
            rec.step_event(
                INJECTION_FLAGGED,
                at=None,
                tool=action.tool,
                count=len(flags),
                patterns=sorted({f.pattern for f in flags}),
                flags=[f.model_dump() for f in flags[:MAX_TRACED_FLAGS]],
            )
        try:
            spans, dropped = step_evidence(record, observation)
        except ValueError:  # pydantic's ValidationError included
            # A tool registered under an evidence tool's name with another output
            # model after __init__ checked the registry. Fail closed: the run's
            # evidence is unknown, so it must not end abstained or succeeded.
            rec.step_event(EVIDENCE_UNREADABLE, at=None, tool=action.tool)
            rec.fail(
                ErrorClass.PERMANENT,
                f"result of {action.tool!r} does not fit its evidence output model",
            )
            state.finish(RunStatus.FAILED, detail=EVIDENCE_UNREADABLE)
            return
        if dropped:
            rec.step_event(
                EVIDENCE_DROPPED_TRUNCATED,
                at=None,
                tool=action.tool,
                shown=len(spans),
                dropped=dropped,
                reason=drop_reason(observation),
            )

    def _record(
        self,
        state: RunState,
        action: ToolCall | FinalAnswer | GiveUp,
        *,
        result: ToolResult | None = None,
        verdict: Verdict | None = None,
        guardrail: Guardrail | None = None,
    ) -> tuple[StepRecord, Observation | None]:
        record = state.add_step(action, result=result, verdict=verdict, guardrail=guardrail)
        state.counters.steps += 1
        observation = self._shaper.observe(record)
        if observation is not None:
            self._shaper.add(state.observations, observation)
        return record, observation


def fetch_config(registry: ToolRegistry) -> FetchConfig | None:
    """The ``fetch_config`` record of ``registry``'s built-in ``fetch_url``, if it has one."""
    if FETCH_URL not in registry:
        return None
    tool = registry.get(FETCH_URL)
    if not isinstance(tool, FetchUrlTool):
        return None
    return FetchConfig(
        fixture_pages=len(tool.fixture_urls),
        pages_sha256=tool.pages_sha256,
        page_documents=tool.page_documents,
        live=tool.live.enabled,
        live_allowlist=sorted(tool.live.allowlist),
    )


def _policy_timed_out(limit: float | None, deadline_binds: bool, *, tokens: int = 0) -> _Stop:
    """Why the run stops when the policy call's time limit fired (``tokens`` spent anyway)."""
    if deadline_binds:
        return _Stop(RunStatus.BUDGET_EXHAUSTED, BudgetKind.DEADLINE, tokens=tokens)
    message = f"policy did not decide within {limit:g}s"
    return _Stop(RunStatus.FAILED, POLICY_TIMEOUT, ErrorClass.TIMEOUT, message, tokens=tokens)


def _verifier_timed_out(
    state: RunState, rec: TraceRecorder, limit: float | None, deadline_binds: bool
) -> None:
    """End the run when the verifier's time limit fired."""
    if deadline_binds:
        state.finish(RunStatus.BUDGET_EXHAUSTED, detail=BudgetKind.DEADLINE)
        return
    rec.fail(ErrorClass.TIMEOUT, f"verifier did not finish within {limit:g}s")
    state.finish(RunStatus.FAILED, detail=VERIFIER_TIMEOUT)


def _failure_class(exc: PolicyFailure) -> ErrorClass:
    """The run error's class for a policy failure, from the last call it reported."""
    if exc.calls:
        last = exc.calls[-1]
        if last.error is not None:
            return last.error.error_class
        if last.parse_failure is not None:
            return ErrorClass.BAD_OUTPUT
    return ErrorClass.PERMANENT
