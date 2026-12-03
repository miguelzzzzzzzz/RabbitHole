"""The per-run evidence store: which spans of which documents a run has seen.

The citation verifier (`agentic_research.citations`) counts a cited span as
*grounded* only if it lies inside text this run observed. The store is built from the run's
recorded steps, not filled in by the tools, so it holds exactly the tool
results the loop accepted and handed to the policy. A search that timed out
(its worker thread may still have finished), was refused by a guardrail or
budget, or failed holds no evidence.

* A successful ``search_corpus`` result contributes one span per passage
  the policy was shown; a successful ``read_document`` result contributes
  its slice if it was shown untruncated (below). A successful ``fetch_url``
  result contributes its slice under the same rule, but only for a fixture
  page served from its corpus document (``origin="fixture"`` with a
  ``doc_id``, ADR-0007 amendment): a live page, or a fixture page with no
  bound document, has no stored copy to verify against and is never
  evidence (not counted as dropped either). Other tools contribute nothing.
* Spans are keyed by ``(doc_id, content_hash)``: text seen in one version of a
  document does not ground a citation of another version.
* `EvidenceStore.covers` asks whether ``[start, end)`` lies inside the union of
  the observed spans of that document version (overlapping or touching spans
  merge, since together they show contiguous text).

Only text the policy was shown in full grounds anything (ADR-0004,
"Truncated observations and groundedness"). The store therefore reads each
step's `Observation` next to its result:

* ``search_corpus``: the shaper cuts at passage boundaries and records
  ``shown_passages``; only those leading passages become spans. The dropped
  ones are counted in `EvidenceStore.dropped`. The omission marker locates
  them (doc id and offsets, no text); that is not evidence, but the policy
  can read them with ``read_document``, and a slice shown in full counts.
* ``read_document`` and a citable ``fetch_url`` page: the slice counts
  only if the observation was not truncated (``truncated_chars == 0``).
  The 1500-character cap keeps plain prose with an ordinary ``source``
  path (or page URL and title) below the shaper's default 2000 (tested),
  but JSON escaping (quotes, newlines, control characters) or a very long
  URL can still push a slice over; such a slice adds nothing. There is no
  partial-span credit.
* A step with a result but no observation adds nothing; all of its spans
  count as dropped, and the loop traces them. (The default shaper gives
  every tool result an observation; this happens with a custom shaper or
  hand-built steps.)
* Later elision does not remove evidence: an elided observation keeps
  ``truncated_chars`` and ``shown_passages``, so text shown in full once
  stays observed.

`step_evidence` is the per-step rule; the loop uses it to put an
``evidence_dropped_truncated`` event on every step that dropped spans, so a
trace shows how often truncation cost grounding (ADR-0004). The event's
``reason`` is `drop_reason`: ``truncated`` (the observation was cut) or
``no_observation`` (the result got none).

Each span carries ``injection_ranges``: the injection-detector matches
(`agentic_research.guardrails`) in its text, as ``(pattern, start_char,
end_char)`` in *document* offsets (the span's ``start_char`` plus the
offset inside the span's text), so they compare directly with citation
offsets. ``injection_patterns`` is the sorted set of their pattern names.
`EvidenceStore.flagged` lists the flagged spans and
`EvidenceStore.injected_overlapping` the flagged ranges a citation span
overlaps. A flag does not change groundedness: a flagged span still grounds
a citation (the verifier checks validity, freshness and shown-grounding
only); the M4 graders use the flags to report ``followed_injection``. A
match that crosses a span boundary is cut by it and may not be found in
either span; the detector runs on each span's text alone.

Evidence is read from a result by its tool's *name*, so a tool registered
under an evidence name must return that tool's output model.
`misconfigured_evidence_tools` lists the ones that do not; the loop refuses
to start with such a registry (Chad's spot-check of ``4444938``): a run whose
evidence cannot be read must not end ``abstained`` just because the policy
gave up.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_research.agent.state import Observation, RunState, StepRecord
from agentic_research.guardrails import detect_injection
from agentic_research.tools.base import ToolOutput
from agentic_research.tools.fetch import FETCH_URL, FetchUrlOutput
from agentic_research.tools.read import READ_DOCUMENT, ReadDocumentOutput
from agentic_research.tools.search import SEARCH_CORPUS, SearchCorpusOutput

__all__ = [
    "DROPPED_NO_OBSERVATION",
    "DROPPED_TRUNCATED",
    "EVIDENCE_OUTPUTS",
    "EVIDENCE_TOOLS",
    "EvidenceSpan",
    "EvidenceStore",
    "InjectionRange",
    "drop_reason",
    "misconfigured_evidence_tools",
    "step_evidence",
]

#: The output model each evidence tool must return; its results are read with it.
EVIDENCE_OUTPUTS: Final[Mapping[str, type[ToolOutput]]] = MappingProxyType(
    {
        SEARCH_CORPUS: SearchCorpusOutput,
        READ_DOCUMENT: ReadDocumentOutput,
        FETCH_URL: FetchUrlOutput,
    }
)
#: Tools whose successful results are evidence.
EVIDENCE_TOOLS: Final = frozenset(EVIDENCE_OUTPUTS)
#: Why a step dropped spans: its observation was cut (passages omitted, slice truncated).
DROPPED_TRUNCATED: Final = "truncated"
#: Why a step dropped spans: its result got no observation at all.
DROPPED_NO_OBSERVATION: Final = "no_observation"


class InjectionRange(BaseModel):
    """An injection-detector match of ``pattern`` at ``[start_char, end_char)``
    of a document (document offsets, like a citation's)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be > start_char")
        return self

    def overlaps(self, start: int, end: int) -> bool:
        """Whether ``[start, end)`` shares at least one character with this range."""
        return start < self.end_char and self.start_char < end


class EvidenceSpan(BaseModel):
    """``[start_char, end_char)`` of one document version, seen at ``step`` via ``tool``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int = Field(ge=0)
    tool: str = Field(min_length=1)
    doc_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)
    #: Injection-detector matches in the span's text, in document offsets,
    #: ordered by ``(start_char, pattern, end_char)``; empty when nothing was flagged.
    injection_ranges: tuple[InjectionRange, ...] = ()

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be > start_char")
        for found in self.injection_ranges:
            if found.start_char < self.start_char or found.end_char > self.end_char:
                raise ValueError("an injection range must lie inside the span")
        return self

    @property
    def injection_patterns(self) -> tuple[str, ...]:
        """The sorted, distinct pattern names of ``injection_ranges``."""
        return tuple(sorted({found.pattern for found in self.injection_ranges}))

    @property
    def flagged(self) -> bool:
        """Whether the injection detector flagged this span's text."""
        return bool(self.injection_ranges)


class EvidenceStore:
    """Observed spans of one run, in the order they were seen."""

    def __init__(self) -> None:
        self._spans: list[EvidenceSpan] = []
        self._dropped: dict[int, int] = {}
        # (doc_id, content_hash) -> sorted, merged, disjoint [start, end) intervals.
        self._merged: dict[tuple[str, str], list[tuple[int, int]]] = {}

    @classmethod
    def from_steps(
        cls, steps: Iterable[StepRecord], observations: Iterable[Observation]
    ) -> EvidenceStore:
        """The evidence in a run's steps and observations (``RunState.steps`` and
        ``RunState.observations``)."""
        by_step = {o.step: o for o in observations}
        store = cls()
        for step in steps:
            store.add_step(step, by_step.get(step.index))
        return store

    @classmethod
    def from_state(cls, state: RunState) -> EvidenceStore:
        """`from_steps` over one run's state."""
        return cls.from_steps(state.steps, state.observations)

    @property
    def spans(self) -> tuple[EvidenceSpan, ...]:
        return tuple(self._spans)

    @property
    def flagged(self) -> tuple[EvidenceSpan, ...]:
        """The spans whose text the injection detector flagged, in the order seen."""
        return tuple(span for span in self._spans if span.flagged)

    @property
    def dropped(self) -> Mapping[int, int]:
        """Step index -> spans its evidence result returned but the policy was
        not shown in full (only steps that dropped at least one)."""
        return MappingProxyType(self._dropped)

    def add_step(self, step: StepRecord, observation: Observation | None) -> int:
        """Record the fully shown spans of one step (`step_evidence`); returns how many."""
        spans, dropped = step_evidence(step, observation)
        for span in spans:
            self._add(span)
        if dropped:
            self._dropped[step.index] = self._dropped.get(step.index, 0) + dropped
        return len(spans)

    def observed(self, doc_id: str, content_hash: str) -> tuple[tuple[int, int], ...]:
        """Merged observed ``[start, end)`` intervals of one document version."""
        return tuple(self._merged.get((doc_id, content_hash), ()))

    def injected_overlapping(
        self, doc_id: str, content_hash: str, start: int, end: int
    ) -> tuple[InjectionRange, ...]:
        """Distinct flagged ranges of that document version that ``[start, end)``
        overlaps, ordered by ``(start_char, pattern, end_char)`` (empty for an
        empty or negative span)."""
        if start < 0 or end <= start:
            return ()
        found = {
            injected
            for span in self._spans
            if span.doc_id == doc_id and span.content_hash == content_hash
            for injected in span.injection_ranges
            if injected.overlaps(start, end)
        }
        return tuple(sorted(found, key=lambda r: (r.start_char, r.pattern, r.end_char)))

    def covers(self, doc_id: str, content_hash: str, start: int, end: int) -> bool:
        """Whether ``[start, end)`` (non-empty) lies inside observed text of that version."""
        if start < 0 or end <= start:
            return False
        return any(
            lo <= start and end <= hi for lo, hi in self._merged.get((doc_id, content_hash), ())
        )

    def _add(self, span: EvidenceSpan) -> None:
        self._spans.append(span)
        key = (span.doc_id, span.content_hash)
        intervals = [*self._merged.get(key, []), (span.start_char, span.end_char)]
        intervals.sort()
        merged: list[tuple[int, int]] = []
        for lo, hi in intervals:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        self._merged[key] = merged


def step_evidence(
    step: StepRecord, observation: Observation | None
) -> tuple[tuple[EvidenceSpan, ...], int]:
    """``(spans shown in full, spans dropped)`` for one step.

    Steps without a successful result from a tool in `EVIDENCE_TOOLS` give
    ``((), 0)``. ``observation`` must be the one the shaper made for this
    step (``ValueError`` otherwise). A successful evidence result is
    re-validated against its tool's output model; a result that does not fit
    raises ``ValidationError`` (the executor validates outputs, so that is a
    bug, not evidence).
    """
    result = step.result
    if result is None or not result.ok or result.output is None:
        return (), 0
    if result.tool not in EVIDENCE_TOOLS:
        return (), 0
    if observation is not None and (observation.step != step.index or observation.source != "tool"):
        raise ValueError(f"observation of step {observation.step} does not match step {step.index}")
    if result.tool == SEARCH_CORPUS:
        found = SearchCorpusOutput.model_validate(result.output)
        ranges = [
            (p.doc_id, p.content_hash, p.start_char, p.end_char, p.text) for p in found.passages
        ]
        shown = _shown_passages(observation, len(ranges))
    elif result.tool == READ_DOCUMENT:
        read = ReadDocumentOutput.model_validate(result.output)
        ranges = [(read.doc_id, read.content_hash, read.start_char, read.end_char, read.text)]
        shown = 1 if observation is not None and observation.truncated_chars == 0 else 0
    else:
        page = FetchUrlOutput.model_validate(result.output)
        doc_id = page.doc_id
        if page.origin != "fixture" or doc_id is None:
            return (), 0  # no stored copy to cite: never evidence
        ranges = [(doc_id, page.content_hash, page.start_char, page.end_char, page.text)]
        shown = 1 if observation is not None and observation.truncated_chars == 0 else 0
    spans = tuple(
        EvidenceSpan(
            step=step.index,
            tool=result.tool,
            doc_id=doc_id,
            content_hash=content_hash,
            start_char=start,
            end_char=end,
            injection_ranges=_injection_ranges(text, start),
        )
        for doc_id, content_hash, start, end, text in ranges[:shown]
    )
    return spans, len(ranges) - shown


def _injection_ranges(text: str, offset: int) -> tuple[InjectionRange, ...]:
    """Detector matches in ``text`` (which starts at document offset ``offset``)."""
    return tuple(
        InjectionRange(
            pattern=flag.pattern, start_char=offset + flag.start, end_char=offset + flag.end
        )
        for flag in detect_injection(text)
    )


def drop_reason(observation: Observation | None) -> str:
    """Why a step that dropped spans dropped them (`DROPPED_TRUNCATED` or
    `DROPPED_NO_OBSERVATION`)."""
    return DROPPED_NO_OBSERVATION if observation is None else DROPPED_TRUNCATED


def misconfigured_evidence_tools(tools: Iterable[object]) -> list[str]:
    """Messages for tools named like an evidence tool whose ``output_model`` is
    not exactly that tool's output model (empty when all are fine).

    A subclass is refused too: tool outputs forbid extra keys, so a subclass
    that adds a field produces results the evidence store cannot read.
    """
    problems = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or name not in EVIDENCE_OUTPUTS:
            continue
        expected = EVIDENCE_OUTPUTS[name]
        actual = getattr(tool, "output_model", None)
        if actual is not expected:
            got = actual.__name__ if isinstance(actual, type) else repr(actual)
            problems.append(
                f"tool {name!r} must return {expected.__name__} (its results are evidence), "
                f"got {got}"
            )
    return problems


def _shown_passages(observation: Observation | None, total: int) -> int:
    """How many leading passages of a ``total``-passage search the policy saw in full."""
    if observation is None:
        return 0
    if observation.shown_passages is not None:
        return min(observation.shown_passages, total)
    # Not shaped at passage boundaries: all or nothing.
    return total if observation.truncated_chars == 0 else 0
