"""`LLMPolicy` skeleton: ask a `ChatProvider` for the next action.

Each call builds the conversation from the run state, makes one provider
call and turns the reply into one action:

- Messages: the system prompt, the task question, then for every recorded
  step the action as an assistant message followed by its shaped
  observation (`RunState.observations`; old ones are already one-line
  summaries). In ``native`` format a tool step is an assistant ``tool_calls``
  message plus a ``tool`` message with id ``call_<step>``; in ``json`` format
  the action is the JSON envelope and the observation a user message.
  Guardrail and verifier feedback are sent the same way.
- Tools offered: every registered tool, or only those in the task's
  ``allowed_tools`` (`offered_schemas`; the default ``json`` system prompt
  lists the same set). The loop refuses calls outside the allowlist anyway.
- Tool observations (``source == "tool"``, elided summaries included) are
  wrapped in the untrusted-data envelope (`agentic_research.guardrails`,
  ADR-0007; its ids come from ``RunState.seed`` and the step, so reruns
  send identical prompts) and both system prompts end with `UNTRUSTED_DATA_RULE`;
  guardrail and verifier feedback is the loop's own fixed text and is sent
  unwrapped.
- ``native`` replies: a leaked think block (non-empty ``reasoning_content``
  or a non-empty/unclosed leading ``<think>``) is rejected; exactly one tool
  call becomes a `ToolCall` (its arguments must be a JSON object; the tool
  name and argument schema are left to the registry, so the model sees a
  structured tool error rather than a dead run); no tool call makes the
  content, after one empty leading think block, the final answer.
- ``json`` replies go through `parse_toolcall_json` with the registry's
  argument models; native ``tool_calls`` in this mode are rejected.
- Token usage is ``usage.total_tokens``, else prompt + completion tokens,
  else 0 when the server reported none (the soft token budget then
  undercounts; the provider-call trace span records what was reported). A
  reply that does not parse is charged the same way (`PolicyFailure.tokens`).
- Every call is reported as a `ProviderCallInfo` (on the `Decision`, or on
  the `PolicyFailure` when the call failed or its reply did not parse) so the
  loop can trace it.

A reply that cannot become an action increments `parse_failures` and raises
`PolicyFailure` with the parse reason code, so the run ends as
``failed:<reason>``; provider errors end it as ``failed:<provider reason>``.
Repairing malformed replies, recording/replay, and ``GiveUp`` from a model
are M5 work. No prompt here has been tuned against a model.
"""

from __future__ import annotations

import json
from typing import Any, Final, Literal, NoReturn

from pydantic import BaseModel

from agentic_research.agent.actions import FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.policy import (
    Decision,
    PolicyFailure,
    ProviderCallInfo,
    is_reason_code,
)
from agentic_research.agent.state import Observation, RunState
from agentic_research.guardrails import UNTRUSTED_DATA_RULE, wrap_untrusted
from agentic_research.providers.errors import (
    LocalServerUnavailableError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
)
from agentic_research.providers.toolcall_json import (
    REASON_EMPTY_REPLY,
    ParsedToolCall,
    ParseFailureCounter,
    leaked_think_reason,
    parse_toolcall_json,
    strip_empty_think,
)
from agentic_research.providers.types import (
    ChatMessage,
    ChatProvider,
    ChatRequest,
    ChatResponse,
    FunctionCall,
    TokenUsage,
)
from agentic_research.providers.types import ToolCall as WireToolCall
from agentic_research.tools.base import ErrorClass
from agentic_research.tools.registry import ToolRegistry
from agentic_research.trace.schema import MAX_MESSAGE_CHARS, ParseFailure, SpanError

ToolFormat = Literal["native", "json"]

MULTIPLE_TOOL_CALLS: Final = "multiple_tool_calls"
UNEXPECTED_TOOL_CALLS: Final = "unexpected_tool_calls"
EMPTY_ANSWER: Final = "empty_answer"
PROVIDER_ERROR: Final = "provider_error"
INVALID_ARGUMENTS: Final = "invalid_arguments"

NATIVE_SYSTEM_PROMPT: Final = (
    "You are a research agent. Answer the user's question. Use the provided "
    "tools when they help, one tool call at a time, and read each tool result "
    "before deciding what to do next. When you can answer, reply with the "
    "answer as plain text and no tool call.\n" + UNTRUSTED_DATA_RULE
)

JSON_SYSTEM_PROMPT: Final = (
    "You are a research agent. Answer the user's question. Use the tools "
    "below when they help, one tool call at a time, and read each "
    "observation before deciding what to do next.\n"
    "Reply with exactly one JSON object, optionally inside a single ```json "
    "fence, and nothing else. Either\n"
    '{"action":"tool_call","tool":"<name>","arguments":{...}}\n'
    "or, when you can answer,\n"
    '{"action":"final_answer","answer":"..."}\n'
    + UNTRUSTED_DATA_RULE
    + "\nTools (OpenAI function schemas):\n"
)

OBSERVATION_PREFIX: Final = "Observation: "


def _render(observation: Observation, seed: int) -> str:
    """An observation as the model sees it: tool output inside the untrusted-data
    envelope (ids from the run's ``seed``); the loop's own guardrail and
    verifier text as is."""
    if observation.source == "tool":
        return wrap_untrusted(observation.text, observation.step, seed=seed)
    return observation.text


def _compact(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def provider_error_class(exc: ProviderError) -> ErrorClass:
    """How a provider failure is classified on its trace span.

    Only a label for the trace (provider retries are M5 work): an unreachable
    server, HTTP 429 and 5xx are ``transient``; an unusable reply body is
    ``bad_output``; anything else (other 4xx, exhausted scripts) is
    ``permanent``.
    """
    if isinstance(exc, LocalServerUnavailableError):
        return ErrorClass.TRANSIENT
    if isinstance(exc, ProviderHTTPError):
        transient = exc.status_code == 429 or exc.status_code >= 500
        return ErrorClass.TRANSIENT if transient else ErrorClass.PERMANENT
    if isinstance(exc, ProviderResponseError):
        return ErrorClass.BAD_OUTPUT
    return ErrorClass.PERMANENT


def _non_negative(value: int | None) -> int | None:
    return None if value is None else max(0, value)


def charged_tokens(usage: TokenUsage | None) -> int:
    """Tokens to charge for one reply (0 when the server reported none)."""
    if usage is None:
        return 0
    if usage.total_tokens is not None:
        return max(0, usage.total_tokens)
    if usage.prompt_tokens is not None and usage.completion_tokens is not None:
        return max(0, usage.prompt_tokens + usage.completion_tokens)
    return 0


class LLMPolicy:
    """A `Policy` backed by a chat provider (one call per step)."""

    def __init__(
        self,
        provider: ChatProvider,
        registry: ToolRegistry,
        *,
        tool_format: ToolFormat = "native",
        model: str | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> None:
        if tool_format not in ("native", "json"):
            raise ValueError(f"unknown tool format {tool_format!r}")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.provider = provider
        self.registry = registry
        self.tool_format: ToolFormat = tool_format
        self.model = model
        self.max_tokens = max_tokens
        self._schemas = tuple(registry.openai_schemas())
        self._custom_prompt = system_prompt is not None
        if system_prompt is None:
            system_prompt = self._default_prompt(self._schemas)
        self.system_prompt = system_prompt
        self.parse_failures = ParseFailureCounter()

    def _default_prompt(self, schemas: tuple[dict[str, Any], ...]) -> str:
        if self.tool_format == "native":
            return NATIVE_SYSTEM_PROMPT
        return JSON_SYSTEM_PROMPT + _compact(list(schemas))

    def offered_schemas(self, state: RunState) -> tuple[dict[str, Any], ...]:
        """The tool schemas offered for ``state``'s task.

        All registered tools, or only those in ``Task.allowed_tools`` when the
        task has a tool allowlist (the loop refuses the others anyway).
        """
        allowed = state.task.allowed_tools
        if allowed is None:
            return self._schemas
        return tuple(s for s in self._schemas if s["function"]["name"] in allowed)

    def system_prompt_for(self, state: RunState) -> str:
        """The system prompt for ``state``'s task.

        A custom prompt is used as given. The default ``json`` prompt lists
        the offered tools, so it is rebuilt for a task with a tool allowlist.
        """
        if self._custom_prompt or state.task.allowed_tools is None:
            return self.system_prompt
        return self._default_prompt(self.offered_schemas(state))

    def build_request(self, state: RunState) -> ChatRequest:
        """The chat request for the next action (pure; no provider call)."""
        schemas = self.offered_schemas(state)
        return ChatRequest(
            messages=self.build_messages(state),
            tools=schemas if self.tool_format == "native" and schemas else None,
            model=self.model,
            max_tokens=self.max_tokens,
        )

    def build_messages(self, state: RunState) -> tuple[ChatMessage, ...]:
        messages = [
            ChatMessage(role="system", content=self.system_prompt_for(state)),
            ChatMessage(role="user", content=state.task.question),
        ]
        observed = {o.step: o for o in state.observations}
        for step in state.steps:
            messages.extend(
                self._step_messages(step.index, step.action, observed.get(step.index), state.seed)
            )
        return tuple(messages)

    def _step_messages(
        self,
        index: int,
        action: ToolCall | FinalAnswer | GiveUp,
        observation: Observation | None,
        seed: int,
    ) -> list[ChatMessage]:
        if isinstance(action, GiveUp):  # ends the run; never followed by another call
            return []
        if self.tool_format == "native" and isinstance(action, ToolCall):
            call_id = f"call_{index}"
            call = WireToolCall(
                id=call_id,
                function=FunctionCall(
                    name=action.tool, arguments=action.args, arguments_raw=_compact(action.args)
                ),
            )
            text = _render(observation, seed) if observation is not None else "(no result)"
            return [
                ChatMessage(role="assistant", tool_calls=(call,)),
                ChatMessage(role="tool", tool_call_id=call_id, content=text),
            ]
        if self.tool_format == "native":
            assert isinstance(action, FinalAnswer)
            content = action.answer
        elif isinstance(action, ToolCall):
            envelope = {"action": "tool_call", "tool": action.tool, "arguments": action.args}
            content = _compact(envelope)
        else:
            content = _compact({"action": "final_answer", "answer": action.answer})
        out = [ChatMessage(role="assistant", content=content)]
        if observation is not None:
            out.append(
                ChatMessage(role="user", content=OBSERVATION_PREFIX + _render(observation, seed))
            )
        return out

    def _model_label(self) -> str:
        """The model name to trace when the reply does not name one."""
        configured = self.model or getattr(self.provider, "model", None)
        return configured if isinstance(configured, str) and configured else "unknown"

    def _call_info(
        self, response: ChatResponse | None = None, **outcome: object
    ) -> ProviderCallInfo:
        usage = response.usage if response is not None else None
        model = response.model if response is not None and response.model else None
        return ProviderCallInfo.model_validate(
            {
                "provider": self.provider.name or "unknown",
                "model": model or self._model_label(),
                "tool_format": self.tool_format,
                "input_tokens": _non_negative(usage.prompt_tokens) if usage else None,
                "output_tokens": _non_negative(usage.completion_tokens) if usage else None,
                "finish_reason": response.finish_reason if response is not None else None,
                **outcome,
            }
        )

    async def next_action(self, state: RunState) -> Decision:
        """One provider call, one action; the call is reported for the trace either way."""
        request = self.build_request(state)
        try:
            response = await self.provider.complete(request)
        except ProviderError as exc:
            reason = exc.reason if is_reason_code(exc.reason) else PROVIDER_ERROR
            error = SpanError(
                error_class=provider_error_class(exc),
                reason=reason,
                message=exc.message[:MAX_MESSAGE_CHARS],
            )
            raise PolicyFailure(reason, exc.message, calls=(self._call_info(error=error),)) from exc
        try:
            action = self.parse_reply(response)
        except PolicyFailure as exc:
            failure = ParseFailure(reason=exc.reason, detail=exc.message[:MAX_MESSAGE_CHARS])
            info = self._call_info(response, parse_failure=failure)
            tokens = charged_tokens(response.usage)  # an unparseable reply still cost tokens
            raise PolicyFailure(exc.reason, exc.message, calls=(info,), tokens=tokens) from exc
        info = self._call_info(response)
        return Decision(action=action, tokens=charged_tokens(response.usage), calls=(info,))

    def parse_reply(self, response: ChatResponse) -> ToolCall | FinalAnswer:
        """One action from a reply, or `PolicyFailure` (counted in `parse_failures`)."""
        message = response.message
        think = leaked_think_reason(message)
        if think is not None:
            self._fail(think, "reasoning leaked into the reply")
        if self.tool_format == "json":
            return self._parse_json(message)
        calls = message.tool_calls or ()
        if len(calls) > 1:
            self._fail(MULTIPLE_TOOL_CALLS, f"{len(calls)} tool calls; one per step")
        if calls:
            fn = calls[0].function
            if fn.arguments is None or fn.parse_error is not None:
                detail = fn.parse_error or "missing_arguments"
                reason = detail.split(":", 1)[0]
                if not is_reason_code(reason):
                    reason = INVALID_ARGUMENTS
                self._fail(reason, f"{fn.name}: {detail}")
            assert fn.arguments is not None
            return ToolCall(tool=fn.name, args=fn.arguments)
        answer = strip_empty_think(message.content or "").strip()
        if not answer:
            self._fail(REASON_EMPTY_REPLY, "no tool call and no content")
        return FinalAnswer(answer=answer)

    def _parse_json(self, message: ChatMessage) -> ToolCall | FinalAnswer:
        if message.tool_calls:
            self._fail(UNEXPECTED_TOOL_CALLS, "native tool_calls in json tool format")
        models: dict[str, type[BaseModel]] = {t.name: t.args_model for t in self.registry}
        result = parse_toolcall_json(message.content or "", models, failures=self.parse_failures)
        if result.failure is not None:
            raise PolicyFailure(result.failure.reason, result.failure.detail)
        parsed = result.action
        if isinstance(parsed, ParsedToolCall):
            return ToolCall(tool=parsed.tool, args=parsed.arguments)
        assert parsed is not None
        if not parsed.answer.strip():
            self._fail(EMPTY_ANSWER, "final_answer with an empty answer")
        return FinalAnswer(answer=parsed.answer.strip())

    def _fail(self, reason: str, detail: str) -> NoReturn:
        failure = ParseFailure(reason=reason, detail=detail[:MAX_MESSAGE_CHARS])
        self.parse_failures.record(failure)
        raise PolicyFailure(failure.reason, failure.detail)
