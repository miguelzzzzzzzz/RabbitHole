"""Trace schema (v1 and v2): the records in one run's JSONL trace (ADR-0008).

A trace file is one JSON object per line. The first line is a
`TraceHeader` carrying ``schema_version``; every following line is a span:

- `RunSpan` (exactly one, the root): the question, provider/model, final
  status, budget usage and limits, and the run's ``parse_failures`` count.
  Traces written since 2026-11-24 carry one ``run_config`` event on it
  (`RunConfig`: verifier, corpus and retrieval mode, retry seed, step
  timeout and every budget limit); older traces have none.
- `StepSpan`: one agent-loop step, child of the run.
- `ProviderCallSpan`: one model call, child of a step. A reply that could
  not be parsed into an action carries a `ParseFailure` with a reason code.
- `ToolCallSpan`: one tool attempt, child of a step: arguments plus exactly
  one of ``output`` or ``error``.

Spans are written when they end, so children usually precede their parent
and the run span is the last line. Timings (``start_s``/``end_s``) are
seconds since the run started, read from a monotonic clock; the only
wall-clock value is ``TraceHeader.started_at``.

`Trace` checks the cross-span invariants (one root, unique ids, parents
exist and have the right kind, contiguous step indexes, and the run's
``parse_failures`` equals the number of provider calls with a parse
failure, and at most one ``run_config`` event on the run span, which must
be its first event, at 0 s, and a valid `RunConfig`). Which traces may feed
answer and citation scores is `agentic_research.trace.gate`. Any change to
these models that an older reader would reject is a new schema version.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from agentic_research.backends.index_pin import INDEX_FINGERPRINT_SCHEME, index_fingerprint
from agentic_research.backends.rag_engine import MAX_ENGINE_URL_CHARS, EngineUnknownReason
from agentic_research.tools.base import ErrorClass, ToolError
from agentic_research.tools.registry import TOOL_NAME_PATTERN

#: The trace schema version this code writes.
SCHEMA_VERSION: Final = 2

#: Trace schema versions this reader accepts. Version 2 (2026-12-20) adds
#: ``corpus.engine_url`` and ``corpus.engine_unknown_reason``; version 1 traces
#: (without them) still read.
READABLE_SCHEMA_VERSIONS: Final = (1, 2)

#: Upper bound on free-text messages and details stored in a span.
MAX_MESSAGE_CHARS = 2000

_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_CODE_PATTERN = r"^[a-z][a-z0-9_]*$"

SpanId = Annotated[str, Field(pattern=_ID_PATTERN)]
ReasonCode = Annotated[str, Field(min_length=1, max_length=64, pattern=_CODE_PATTERN)]
Seconds = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
JsonObject = dict[str, JsonValue]
ToolFormat = Literal["native", "json"]


def _require_finite_json(value: JsonObject) -> JsonObject:
    """Reject values JSON cannot round-trip (NaN/inf would be written as null)."""
    try:
        json.dumps(value, allow_nan=False)
    except ValueError as exc:
        raise ValueError("must be JSON-serializable without NaN or infinity") from exc
    return value


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TraceHeader(_Record):
    """First line of every trace file."""

    kind: Literal["trace"] = "trace"
    schema_version: Literal[1, 2] = SCHEMA_VERSION
    run_id: SpanId
    started_at: AwareDatetime
    generator: str = Field(min_length=1, max_length=200)


class SpanError(_Record):
    """A classified failure recorded on a span (same classes as tool errors)."""

    error_class: ErrorClass
    reason: ReasonCode
    message: str = Field(max_length=MAX_MESSAGE_CHARS)

    @classmethod
    def from_tool_error(cls, error: ToolError) -> SpanError:
        """Copy a tool error, truncating its message to the span limit."""
        message = error.message[:MAX_MESSAGE_CHARS]
        return cls(error_class=error.error_class, reason=error.reason, message=message)


class SpanEvent(_Record):
    """A point-in-time event on a span (for example a guardrail flag)."""

    name: ReasonCode
    at_s: Seconds
    attributes: JsonObject = Field(default_factory=dict)

    @field_validator("attributes")
    @classmethod
    def _finite_attributes(cls, value: JsonObject) -> JsonObject:
        return _require_finite_json(value)


class ParseFailure(_Record):
    """Why a model reply could not be turned into an action."""

    reason: ReasonCode
    detail: str = Field(default="", max_length=MAX_MESSAGE_CHARS)


class _Span(_Record):
    span_id: SpanId
    parent_id: SpanId | None
    start_s: Seconds
    end_s: Seconds
    events: list[SpanEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        if self.end_s < self.start_s:
            raise ValueError(f"span {self.span_id}: end_s < start_s")
        for event in self.events:
            if not self.start_s <= event.at_s <= self.end_s:
                raise ValueError(f"span {self.span_id}: event {event.name} outside the span")
        return self

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class RunStatus(StrEnum):
    """How a run ended."""

    ANSWERED = "answered"
    ABSTAINED = "abstained"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED = "failed"


class BudgetUsage(_Record):
    """What a run consumed."""

    steps: Count = 0
    tool_calls: Count = 0
    tokens: Count = 0
    time_s: Seconds = 0.0


class BudgetLimits(_Record):
    """Behaviour limits of the agent loop; ``None`` means unlimited."""

    steps: Annotated[int, Field(ge=1)] | None = None
    tool_calls: Count | None = None
    tokens: Annotated[int, Field(ge=1)] | None = None
    time_s: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None = None


#: Name of the run span's configuration event (attributes: `RunConfig`).
RUN_CONFIG_EVENT: Final = "run_config"

#: Run-span event (at 0 s, right after ``run_config``) on runs whose task had a
#: per-task allowlist: attributes ``tools`` and ``urls``, each the task's sorted
#: list or null when the task set none (`agentic_research.allowlists`). A
#: separate event rather than a `RunConfig` field, so v1 readers still accept
#: the trace.
TASK_ALLOWLISTS_EVENT: Final = "task_allowlists"

#: Run-span event (at 0 s, after ``run_config`` and any ``task_allowlists``) on
#: every run since 2026-12-09: attributes are a `ToolRegistryConfig`, the sorted
#: names of the tools the run's registry held. It lets the M4 gate refuse a run
#: whose registry had ``fetch_url`` but whose trace has no ``fetch_config``
#: (Bogart's M4 rules patch, Chad's M3 review MINOR-3 b). A separate event for
#: the same reason as ``task_allowlists``.
TOOL_REGISTRY_EVENT: Final = "tool_registry"

#: Run-span event (at 0 s, after ``tool_registry``) on
#: runs whose registry has the built-in ``fetch_url`` tool: attributes are a
#: `FetchConfig` (fixture page count and served-pages digest, live-fetch switch and host
#: allowlist). A separate event for the same reason as ``task_allowlists``.
FETCH_CONFIG_EVENT: Final = "fetch_config"

#: Step event: the final-answer verifier accepted the step's answer
#: (attributes: ``claims`` and ``citations`` counts).
ANSWER_ACCEPTED_EVENT: Final = "answer_accepted"

#: Step event: the verifier accepted the answer, but only at or after the run
#: deadline, so the run ended ``budget_exhausted`` instead.
ANSWER_AFTER_DEADLINE_EVENT: Final = "answer_after_deadline"

#: The verifier label of `agentic_research.citations.CitationVerifier`.
CITATION_VERIFIER: Final = "citations"

RetrievalMode = Literal["lexical", "hybrid"]


_SHA256: Final = r"^[0-9a-f]{64}$"
_GIT_COMMIT: Final = r"^[0-9a-f]{40}([0-9a-f]{24})?$"


class CorpusConfig(_Record):
    """The corpus a run's research tools searched.

    ``index_fingerprint`` pins the index the run searched and cited
    (`agentic_research.backends.index_pin.index_fingerprint`: format version
    and the bytes of every index file, `INDEX_FILES`) and
    ``index_format_version`` is its ``format_version`` (Chad's M3 review
    MINOR-2). Both are set for every `RagEngineBackend` run and both are
    ``None`` in traces written before them (or with another backend); one
    without the other is invalid. Two traces with equal fingerprints searched
    the same index bytes (documents, chunks, vectors, BM25 statistics); the
    retrieval mode is not part of it.

    ``index_fingerprint_scheme`` numbers the recipe (`INDEX_FINGERPRINT_SCHEME`,
    2: all seven files) and ``index_file_sha256`` holds the per-file digests it
    was computed from (MINOR-3, 2026-12-08). Traces written 2026-12-05 to
    2026-12-07 have a fingerprint but neither field; those from 2026-12-05 to
    2026-12-06 hashed only ``index.json`` and ``documents.jsonl``, and the
    trace cannot say which recipe it used, so the M4 gate refuses both as
    ``unpinned_corpus``. A scheme needs a fingerprint; scheme 2 needs the
    per-file digests, naming exactly `INDEX_FILES`, and its fingerprint must
    be the one they give; per-file digests need scheme 2.

    ``engine_version`` (``rag_engine.__version__``) and ``engine_commit`` (the
    git commit the installed CitationNeeded was built from) name the code
    that tokenized queries and embedded them at search time, which the index
    bytes do not pin (MINOR-3, 2026-12-10). Both are ``None`` in traces
    written before them; ``engine_commit`` is also ``None`` when the commit
    was unknown (`agentic_research.backends.rag_engine.installed_engine_commit`)
    and needs an ``engine_version``. The M4 gate refuses a ``None`` commit.
    """

    corpus_id: str = Field(min_length=1, max_length=200)
    retrieval: RetrievalMode
    index_fingerprint: str | None = Field(default=None, pattern=_SHA256)
    index_format_version: Annotated[int, Field(ge=1)] | None = None
    index_fingerprint_scheme: Annotated[int, Field(ge=1)] | None = None
    index_file_sha256: dict[str, Annotated[str, Field(pattern=_SHA256)]] | None = None
    engine_version: str | None = Field(default=None, min_length=1, max_length=100)
    engine_commit: str | None = Field(default=None, pattern=_GIT_COMMIT)
    engine_url: str | None = Field(default=None, min_length=1, max_length=MAX_ENGINE_URL_CHARS)
    engine_unknown_reason: EngineUnknownReason | None = None

    @model_validator(mode="after")
    def _check_fingerprint(self) -> Self:
        if self.engine_commit is not None and self.engine_version is None:
            raise ValueError("engine_commit needs an engine_version")
        if self.engine_url is not None and self.engine_commit is None:
            raise ValueError("engine_url needs an engine_commit")
        if self.engine_unknown_reason is not None and self.engine_commit is not None:
            raise ValueError("engine_unknown_reason needs a None engine_commit")
        if (self.index_fingerprint is None) != (self.index_format_version is None):
            raise ValueError("index_fingerprint and index_format_version go together")
        scheme = self.index_fingerprint_scheme
        if scheme is not None and self.index_fingerprint is None:
            raise ValueError("index_fingerprint_scheme needs an index_fingerprint")
        files = self.index_file_sha256
        if files is not None and scheme != INDEX_FINGERPRINT_SCHEME:
            raise ValueError(
                f"index_file_sha256 needs index_fingerprint_scheme {INDEX_FINGERPRINT_SCHEME}"
            )
        if scheme == INDEX_FINGERPRINT_SCHEME:
            if files is None:
                raise ValueError(
                    f"index_fingerprint_scheme {scheme} needs index_file_sha256 (one digest "
                    "per index file)"
                )
            try:
                expected = index_fingerprint(self.index_format_version or 0, files)
            except ValueError as exc:
                raise ValueError(f"index_file_sha256: {exc}") from None
            if expected != self.index_fingerprint:
                raise ValueError(
                    "index_fingerprint is not the scheme-2 digest of index_file_sha256 "
                    "and index_format_version"
                )
        return self


class FetchConfig(_Record):
    """How a run's ``fetch_url`` was set up: the attributes of ``fetch_config``.

    ``fixture_pages`` counts the fixture map's pages and ``pages_sha256`` is a
    digest of what ``fetch_url`` serves for them (normalized URL, corpus
    ``doc_id`` or null, title and the SHA-256 of the served text of every
    page, see `agentic_research.tools.fetch.FetchUrlTool.pages_sha256`), so
    two traces with the same digest could be shown the same fixture pages.
    A markup-only HTML edit that leaves every title and text alone keeps it
    (Chad's M3 review MINOR-2, 2026-12-05). Traces written before it carry
    ``fixtures_sha256`` instead (a digest of the raw HTML, which changed with
    any markup edit); exactly one of the two is set.
    ``page_documents`` counts the fixture pages served from (and citable as)
    corpus documents (ADR-0007 amendment, 2026-12-03; 0 in traces written
    before it). ``live`` is the
    ``ARP_ALLOW_LIVE_FETCH`` switch and ``live_allowlist`` the sorted host or
    ``host:port`` entries; a live page is not pinned by any digest.
    """

    fixture_pages: Annotated[int, Field(ge=0)]
    pages_sha256: str | None = Field(default=None, pattern=_SHA256)
    fixtures_sha256: str | None = Field(default=None, pattern=_SHA256)
    page_documents: Annotated[int, Field(ge=0)] = 0
    live: bool
    live_allowlist: list[str]

    @model_validator(mode="after")
    def _check_digest(self) -> Self:
        if (self.pages_sha256 is None) == (self.fixtures_sha256 is None):
            raise ValueError("need exactly one of pages_sha256 and fixtures_sha256 (legacy)")
        return self


class ToolRegistryConfig(_Record):
    """The attributes of ``tool_registry``: the run's registered tool names.

    ``tools`` is every name in the run's `ToolRegistry`, sorted, each once;
    the task's own allowlist (``task_allowlists``) is recorded separately and
    does not narrow it. An empty registry is an empty list.
    """

    tools: list[Annotated[str, Field(pattern=TOOL_NAME_PATTERN.pattern)]]

    @field_validator("tools")
    @classmethod
    def _sorted_unique(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)):
            raise ValueError("tools must be sorted and name each tool once")
        return value


class ConfiguredBudgets(_Record):
    """Every `agentic_research.agent.Budgets` limit as configured; ``None`` is unlimited.

    `BudgetLimits` on the run span keeps its four v1 fields; this is the full
    set, including the per-tool and repair limits.
    """

    max_steps: Annotated[int, Field(ge=1)] | None = None
    max_tool_calls: Annotated[int, Field(ge=1)] | None = None
    max_tool_calls_per_tool: Annotated[int, Field(ge=1)] | None = None
    deadline_s: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None = None
    max_tokens: Annotated[int, Field(ge=1)] | None = None
    max_repairs: Annotated[int, Field(ge=0)] | None = None


class RunConfig(_Record):
    """How a run was set up: the attributes of the run span's ``run_config`` event.

    ``verifier`` names the final-answer verifier: ``citations`` only for
    `CitationVerifier` itself, ``accept-all`` only for `AcceptAll` itself,
    and ``custom:<module>.<qualname>`` for every other class, subclasses and
    classes declaring a reserved label included
    (`agentic_research.agent.verifier.verifier_label`). It records the
    configuration; it is not an attestation (a trace file can be edited), so
    a grader that needs verified answers checks it and refuses or flags
    anything but ``citations``.
    ``corpus`` is ``None`` when the run had no corpus.
    """

    verifier: str = Field(min_length=1, max_length=200)
    corpus: CorpusConfig | None
    seed: int
    step_timeout_s: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] | None
    budgets: ConfiguredBudgets

    @property
    def citations_verified(self) -> bool:
        """Whether final answers went through the citation verifier."""
        return self.verifier == CITATION_VERIFIER


class RunSpan(_Span):
    """The root span: one per trace."""

    kind: Literal["run"] = "run"
    parent_id: None = None
    question: str = Field(min_length=1)
    task_id: str | None = None
    provider: str = Field(min_length=1)
    model: str | None = None
    tool_format: ToolFormat | None = None
    status: RunStatus
    answer: str | None = None
    error: SpanError | None = None
    budget_used: BudgetUsage = Field(default_factory=BudgetUsage)
    budget_limits: BudgetLimits = Field(default_factory=BudgetLimits)
    parse_failures: Count = 0

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        if self.status is RunStatus.FAILED and self.error is None:
            raise ValueError("a failed run needs an error")
        if self.status is not RunStatus.FAILED and self.error is not None:
            raise ValueError(f"a run with status {self.status.value} cannot carry an error")
        if self.status is RunStatus.ANSWERED and self.answer is None:
            raise ValueError("an answered run needs an answer")
        return self


class StepSpan(_Span):
    """One iteration of the agent loop."""

    kind: Literal["step"] = "step"
    parent_id: SpanId
    index: Count


class ProviderCallSpan(_Span):
    """One chat-completion call (one attempt)."""

    kind: Literal["provider_call"] = "provider_call"
    parent_id: SpanId
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    tool_format: ToolFormat
    attempt: Annotated[int, Field(ge=1)] = 1
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    finish_reason: str | None = None
    parse_failure: ParseFailure | None = None
    error: SpanError | None = None

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if self.error is not None and self.parse_failure is not None:
            raise ValueError("a failed provider call has no reply to fail parsing")
        return self


class ToolCallSpan(_Span):
    """One tool attempt: exactly one of ``output`` or ``error``."""

    kind: Literal["tool_call"] = "tool_call"
    parent_id: SpanId
    tool: str = Field(min_length=1)
    attempt: Annotated[int, Field(ge=1)] = 1
    arguments: JsonObject
    output: JsonObject | None = None
    error: SpanError | None = None

    @field_validator("arguments")
    @classmethod
    def _finite_arguments(cls, value: JsonObject) -> JsonObject:
        return _require_finite_json(value)

    @field_validator("output")
    @classmethod
    def _finite_output(cls, value: JsonObject | None) -> JsonObject | None:
        return None if value is None else _require_finite_json(value)

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.output is None) == (self.error is None):
            raise ValueError("a tool call span needs exactly one of output or error")
        return self


Span = Annotated[RunSpan | StepSpan | ProviderCallSpan | ToolCallSpan, Field(discriminator="kind")]

#: Which span kind each kind's parent must be.
_PARENT_KIND: dict[str, str] = {
    "step": "run",
    "provider_call": "step",
    "tool_call": "step",
}


class Trace(_Record):
    """A complete, internally consistent run trace."""

    header: TraceHeader
    spans: list[Span]

    @model_validator(mode="after")
    def _check_tree(self) -> Self:
        by_id: dict[str, Any] = {}
        for span in self.spans:
            if span.span_id in by_id:
                raise ValueError(f"duplicate span_id {span.span_id!r}")
            by_id[span.span_id] = span

        runs = [s for s in self.spans if isinstance(s, RunSpan)]
        if len(runs) != 1:
            raise ValueError(f"a trace needs exactly one run span, found {len(runs)}")

        for span in self.spans:
            if isinstance(span, RunSpan):
                continue
            parent = by_id.get(span.parent_id)
            if parent is None:
                raise ValueError(f"span {span.span_id!r}: parent {span.parent_id!r} not found")
            expected = _PARENT_KIND[span.kind]
            if parent.kind != expected:
                raise ValueError(
                    f"span {span.span_id!r} ({span.kind}): parent must be a {expected} span, "
                    f"got {parent.kind}"
                )

        indexes = sorted(s.index for s in self.spans if isinstance(s, StepSpan))
        if indexes != list(range(len(indexes))):
            raise ValueError(f"step indexes must be 0..n-1 without gaps, got {indexes}")

        failures = sum(
            1 for s in self.spans if isinstance(s, ProviderCallSpan) and s.parse_failure is not None
        )
        if runs[0].parse_failures != failures:
            raise ValueError(
                f"run.parse_failures is {runs[0].parse_failures} but {failures} provider "
                "call(s) have a parse_failure"
            )

        events = runs[0].events
        configs = [e for e in events if e.name == RUN_CONFIG_EVENT]
        if len(configs) > 1:
            raise ValueError(f"the run span has {len(configs)} {RUN_CONFIG_EVENT} events")
        if configs:
            if events[0] is not configs[0] or configs[0].at_s != 0.0:
                raise ValueError(f"{RUN_CONFIG_EVENT} must be the run span's first event, at 0 s")
            try:
                RunConfig.model_validate(configs[0].attributes)
            except ValidationError as exc:
                first = exc.errors(include_url=False, include_input=False)[0]
                where = ".".join(str(part) for part in first["loc"]) or "attributes"
                raise ValueError(
                    f"invalid {RUN_CONFIG_EVENT} event: {where}: {first['msg']}"
                ) from None
        return self

    @property
    def run(self) -> RunSpan:
        return next(s for s in self.spans if isinstance(s, RunSpan))

    @property
    def run_config(self) -> RunConfig | None:
        """The run's `RunConfig`, or ``None`` for a trace written before it existed."""
        for event in self.run.events:
            if event.name == RUN_CONFIG_EVENT:
                return RunConfig.model_validate(event.attributes)
        return None

    def children(self, span_id: str) -> list[RunSpan | StepSpan | ProviderCallSpan | ToolCallSpan]:
        """Direct children of ``span_id``, in file order."""
        return [s for s in self.spans if s.parent_id == span_id]
