"""Which traces may feed answer and citation scores (the M4 verifier gate).

A trace's ``run_config`` event records how the run was set up; it is a
configuration record, not an attestation. `require_citations_verified` is
the check the M4 runner applies before it scores a trace's answer or
citations. It accepts a trace only when:

- the run span has exactly one ``run_config`` event, and it is the span's
  first event (zero is a trace written before 2026-11-24; two is an
  ambiguous record);
- that event is a valid `RunConfig` whose ``verifier`` is ``citations``
  (``accept-all`` and ``custom:*`` runs never had their citations checked;
  the loop records ``citations`` only for `CitationVerifier` itself, not a
  subclass or another class declaring that label);
- the step events agree with the run's status: an ``answered`` run has
  exactly one ``answer_accepted`` event, on its last step (traces written
  before 2026-11-25 have none, so they are refused); any other run has none,
  except a ``budget_exhausted`` run whose last step accepted an answer too
  late (``answer_after_deadline``).

`Trace` validation already enforces the first two shapes for traces it
builds; the gate checks them again so it holds for a trace assembled
without validation (``Trace.model_construct``). Refusals carry a
`GateRefusal` code so a runner can count them or report them in flagged
rows that never feed claim tables.

Scores from one suite run are only comparable if every trace searched the
same index and was shown the same fixture pages (Chad's M3 review MINOR-3,
Bogart's M4 rules patch). `corpus_pin` reads a trace's `CorpusPin` and
refuses it as ``unpinned_corpus`` when there is nothing reliable to compare:

- no corpus, or no ``index_fingerprint`` (written before 2026-12-05, or a
  backend other than `RagEngineBackend`), so two such traces would "match"
  as ``None == None``;
- no ``index_fingerprint_scheme``, or not the current one
  (`INDEX_FINGERPRINT_SCHEME`): traces from 2026-12-05 to 2026-12-07 carry a
  fingerprint but cannot say whether it covered all seven index files or
  only ``index.json`` and ``documents.jsonl``;
- no ``engine_commit`` (written before 2026-12-10, or CitationNeeded was not
  installed from a known git commit, e.g. an editable checkout): the index
  bytes do not pin the tokenizer or query-time embedder code, so the trace
  cannot say which CitationNeeded searched it;
- a ``fetch_config`` with only the legacy raw-HTML ``fixtures_sha256``, or
  more than one ``fetch_config`` event, or one that is not a valid
  `FetchConfig`.

A trace whose ``fetch_config`` has ``live`` on is refused as ``live_fetch``:
live pages are pinned by no digest. A run without ``fetch_url`` has no
``fetch_config`` and pins no pages (``pages_sha256`` is ``None``). Whether
it had ``fetch_url`` is read from the run span's ``tool_registry`` event
(the sorted names of every registered tool, written since 2026-12-09;
MINOR-3 b):

- a registry with ``fetch_url`` but no ``fetch_config`` is refused as
  ``no_fetch_config`` (a ``fetch_url`` that is not the built-in
  `FetchUrlTool` records none, so the pages it could serve are pinned by
  nothing, yet the trace would otherwise pin as "no pages");
- no ``tool_registry`` event (written before 2026-12-09), more than one, or
  one that is not a valid `ToolRegistryConfig` is ``unpinned_corpus``: the
  trace cannot say whether the run had ``fetch_url``;
- a ``fetch_config`` with no ``fetch_url`` in the registry is
  ``unpinned_corpus`` too (the trace contradicts itself).

`require_suite_member` is what the M4 runner applies to each trace of a
suite: `require_citations_verified`, then `corpus_pin`, then the pin must
equal the suite's (`require_same_corpus`, ``corpus_mismatch``): the same
corpus, CitationNeeded version and commit, index fingerprint, format version
and fingerprint scheme, retrieval mode and fixture pages. The refusal names
what differed, down to the index files whose digests differ. The expected
pin is the runner's own (`CorpusPin.of` over the configs it records), never
one read back from the traces it is checking. `require_cross_mode` checks the columns of a
cross-mode comparison table: the same pin in every column except
``retrieval``, which must differ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TypeVar

from pydantic import ValidationError

from agentic_research.backends.index_pin import INDEX_FILES, INDEX_FINGERPRINT_SCHEME
from agentic_research.tools.fetch import FETCH_URL
from agentic_research.trace.schema import (
    ANSWER_ACCEPTED_EVENT,
    ANSWER_AFTER_DEADLINE_EVENT,
    FETCH_CONFIG_EVENT,
    RUN_CONFIG_EVENT,
    TOOL_REGISTRY_EVENT,
    CorpusConfig,
    FetchConfig,
    RetrievalMode,
    RunConfig,
    RunStatus,
    StepSpan,
    ToolRegistryConfig,
    Trace,
)

_R = TypeVar("_R", ToolRegistryConfig, FetchConfig)


class GateRefusal(StrEnum):
    """Why a trace may not feed answer or citation scores."""

    NO_RUN_CONFIG = "no_run_config"
    DUPLICATE_RUN_CONFIG = "duplicate_run_config"
    RUN_CONFIG_NOT_FIRST = "run_config_not_first"
    INVALID_RUN_CONFIG = "invalid_run_config"
    NOT_CITATIONS_VERIFIED = "not_citations_verified"
    ANSWER_NOT_ACCEPTED = "answer_not_accepted"
    ACCEPTANCE_MISMATCH = "acceptance_mismatch"
    UNPINNED_CORPUS = "unpinned_corpus"
    LIVE_FETCH = "live_fetch"
    CORPUS_MISMATCH = "corpus_mismatch"
    NO_FETCH_CONFIG = "no_fetch_config"


class TraceGateError(ValueError):
    """A trace the verifier gate refuses; ``reason`` says why."""

    def __init__(self, reason: GateRefusal, message: str) -> None:
        super().__init__(f"{reason.value}: {message}")
        self.reason = reason


def require_citations_verified(trace: Trace) -> RunConfig:
    """The trace's `RunConfig` if its answer and citations may be scored.

    Raises `TraceGateError` otherwise (see the module docstring).
    """
    config = _run_config(trace)
    if not config.citations_verified:
        raise TraceGateError(
            GateRefusal.NOT_CITATIONS_VERIFIED,
            f"the run's verifier is {config.verifier!r}, not 'citations'",
        )
    _check_acceptance(trace)
    return config


def _run_config(trace: Trace) -> RunConfig:
    events = trace.run.events
    positions = [i for i, event in enumerate(events) if event.name == RUN_CONFIG_EVENT]
    if not positions:
        raise TraceGateError(
            GateRefusal.NO_RUN_CONFIG, f"the run span has no {RUN_CONFIG_EVENT} event"
        )
    if len(positions) > 1:
        raise TraceGateError(
            GateRefusal.DUPLICATE_RUN_CONFIG,
            f"the run span has {len(positions)} {RUN_CONFIG_EVENT} events",
        )
    if positions[0] != 0:
        raise TraceGateError(
            GateRefusal.RUN_CONFIG_NOT_FIRST,
            f"{RUN_CONFIG_EVENT} is event {positions[0]} on the run span, not the first",
        )
    try:
        return RunConfig.model_validate(events[0].attributes)
    except ValidationError as exc:
        raise TraceGateError(
            GateRefusal.INVALID_RUN_CONFIG,
            f"{exc.error_count()} validation error(s) in the {RUN_CONFIG_EVENT} event",
        ) from None


def _check_acceptance(trace: Trace) -> None:
    steps = sorted((s for s in trace.spans if isinstance(s, StepSpan)), key=lambda s: s.index)
    accepted = [s for s in steps for e in s.events if e.name == ANSWER_ACCEPTED_EVENT]
    status = trace.run.status
    if not accepted:
        if status is RunStatus.ANSWERED:
            raise TraceGateError(
                GateRefusal.ANSWER_NOT_ACCEPTED,
                f"the run is answered but no step has an {ANSWER_ACCEPTED_EVENT} event",
            )
        return
    if len(accepted) > 1 or accepted[0].span_id != steps[-1].span_id:
        where = ", ".join(f"step {s.index}" for s in accepted)
        raise TraceGateError(
            GateRefusal.ACCEPTANCE_MISMATCH,
            f"{ANSWER_ACCEPTED_EVENT} must be one event on the last step, found on {where}",
        )
    late = any(e.name == ANSWER_AFTER_DEADLINE_EVENT for e in accepted[0].events)
    if late and status is not RunStatus.BUDGET_EXHAUSTED:
        raise TraceGateError(
            GateRefusal.ACCEPTANCE_MISMATCH,
            f"the run is {status.value} but its answer came after the deadline "
            f"({ANSWER_AFTER_DEADLINE_EVENT}); that run ends budget_exhausted",
        )
    if not late and status is not RunStatus.ANSWERED:
        raise TraceGateError(
            GateRefusal.ACCEPTANCE_MISMATCH,
            f"the run is {status.value} but its last step accepted an answer in time",
        )


@dataclass(frozen=True)
class CorpusPin:
    """What a suite's traces must share: the index searched and the pages served.

    ``pages_sha256`` is ``None`` for a run without ``fetch_url``.
    ``engine_version`` and ``engine_commit`` name the CitationNeeded code the
    run searched with (``rag_engine.__version__`` and its installed commit).
    ``index_file_sha256`` is the per-file digests behind ``index_fingerprint``
    (read-only; left out of the hash, since the fingerprint is computed from it).
    """

    corpus_id: str
    retrieval: RetrievalMode
    index_fingerprint: str
    index_format_version: int
    index_fingerprint_scheme: int
    index_file_sha256: Mapping[str, str] = field(hash=False)
    pages_sha256: str | None
    engine_version: str
    engine_commit: str
    #: The git URL the commit was installed from (schema 2); ``None`` in schema-1 traces.
    engine_url: str | None = None

    @classmethod
    def of(cls, corpus: CorpusConfig | None, fetch: FetchConfig | None) -> CorpusPin:
        """The pin of a run recorded with ``corpus`` and ``fetch``.

        Raises `TraceGateError` (``unpinned_corpus`` or ``live_fetch``, see the
        module docstring) when they pin nothing reliable.
        """
        if corpus is None:
            raise TraceGateError(GateRefusal.UNPINNED_CORPUS, "the run searched no corpus")
        if corpus.index_fingerprint is None or corpus.index_format_version is None:
            raise TraceGateError(
                GateRefusal.UNPINNED_CORPUS,
                f"corpus {corpus.corpus_id!r} has no index_fingerprint (written before "
                "2026-12-05, or not a CitationNeeded index)",
            )
        scheme = corpus.index_fingerprint_scheme
        if scheme != INDEX_FINGERPRINT_SCHEME or corpus.index_file_sha256 is None:
            raise TraceGateError(
                GateRefusal.UNPINNED_CORPUS,
                f"corpus {corpus.corpus_id!r} has index_fingerprint_scheme {scheme!r}, not "
                f"{INDEX_FINGERPRINT_SCHEME}: its fingerprint may not cover every index file",
            )
        if corpus.engine_version is None or corpus.engine_commit is None:
            reason = corpus.engine_unknown_reason
            if corpus.engine_version is None:
                why = "written before 2026-12-10"
            elif reason is not None:
                why = f"CitationNeeded was not installed from a known git commit: {reason}"
            else:
                why = (
                    "not installed from a known git commit, reason not recorded (written "
                    "before 2026-12-20)"
                )
            raise TraceGateError(
                GateRefusal.UNPINNED_CORPUS,
                f"corpus {corpus.corpus_id!r} records no CitationNeeded commit ({why}): the "
                "index does not pin the tokenizer or query embedder code that searched it",
            )
        pages = None
        if fetch is not None:
            if fetch.live:
                raise TraceGateError(
                    GateRefusal.LIVE_FETCH,
                    "fetch_config.live is on: live pages are pinned by no digest",
                )
            if fetch.pages_sha256 is None:
                raise TraceGateError(
                    GateRefusal.UNPINNED_CORPUS,
                    "fetch_config has only the legacy fixtures_sha256 (raw HTML), no pages_sha256",
                )
            pages = fetch.pages_sha256
        return cls(
            corpus_id=corpus.corpus_id,
            retrieval=corpus.retrieval,
            index_fingerprint=corpus.index_fingerprint,
            index_format_version=corpus.index_format_version,
            index_fingerprint_scheme=scheme,
            index_file_sha256=MappingProxyType(dict(corpus.index_file_sha256)),
            pages_sha256=pages,
            engine_version=corpus.engine_version,
            engine_commit=corpus.engine_commit,
            engine_url=corpus.engine_url,
        )


def corpus_pin(trace: Trace) -> CorpusPin:
    """The trace's `CorpusPin`; `TraceGateError` if it has none (module docstring)."""
    config = _run_config(trace)
    tools = _single_event(trace, TOOL_REGISTRY_EVENT, ToolRegistryConfig)
    if tools is None:
        raise TraceGateError(
            GateRefusal.UNPINNED_CORPUS,
            f"the run span has no {TOOL_REGISTRY_EVENT} event (written before 2026-12-09): "
            f"it cannot say whether the run had {FETCH_URL}",
        )
    fetch = _single_event(trace, FETCH_CONFIG_EVENT, FetchConfig)
    has_fetch_url = FETCH_URL in tools.tools
    if has_fetch_url and fetch is None:
        raise TraceGateError(
            GateRefusal.NO_FETCH_CONFIG,
            f"the run's registry has {FETCH_URL} but the run span has no "
            f"{FETCH_CONFIG_EVENT} event: the pages it could fetch are pinned by no digest",
        )
    if fetch is not None and not has_fetch_url:
        raise TraceGateError(
            GateRefusal.UNPINNED_CORPUS,
            f"the run span has a {FETCH_CONFIG_EVENT} event but its {TOOL_REGISTRY_EVENT} "
            f"has no {FETCH_URL}: the trace contradicts itself",
        )
    corpus = config.corpus
    if (
        trace.header.schema_version >= 2
        and corpus is not None
        and corpus.engine_commit is not None
        and corpus.engine_url is None
    ):
        raise TraceGateError(
            GateRefusal.UNPINNED_CORPUS,
            f"corpus {corpus.corpus_id!r} records a CitationNeeded commit but no engine_url "
            f"(schema version {trace.header.schema_version} records the url it was installed "
            "from)",
        )
    return CorpusPin.of(corpus, fetch)


def _single_event(trace: Trace, name: str, model: type[_R]) -> _R | None:
    """The run span's one ``name`` event as ``model``, ``None`` if there is none.

    More than one, or one that is not a valid ``model``, is ``unpinned_corpus``.
    """
    events = [e for e in trace.run.events if e.name == name]
    if len(events) > 1:
        raise TraceGateError(
            GateRefusal.UNPINNED_CORPUS, f"the run span has {len(events)} {name} events"
        )
    if not events:
        return None
    try:
        return model.model_validate(events[0].attributes)
    except ValidationError as exc:
        raise TraceGateError(
            GateRefusal.UNPINNED_CORPUS,
            f"{exc.error_count()} validation error(s) in the {name} event",
        ) from None


def require_same_corpus(pin: CorpusPin, expected: CorpusPin) -> None:
    """Raise `TraceGateError` (``corpus_mismatch``) unless ``pin`` equals ``expected``."""
    differences = _differences(pin, expected, compare_retrieval=True)
    if differences:
        raise TraceGateError(
            GateRefusal.CORPUS_MISMATCH,
            "differs from the suite's corpus: " + "; ".join(differences),
        )


def require_suite_member(trace: Trace, expected: CorpusPin) -> RunConfig:
    """The trace's `RunConfig` if it may be scored as part of a suite pinned to ``expected``.

    `require_citations_verified`, then `corpus_pin`, then `require_same_corpus`.
    """
    config = require_citations_verified(trace)
    require_same_corpus(corpus_pin(trace), expected)
    return config


def require_cross_mode(pins: Sequence[CorpusPin]) -> None:
    """Raise `TraceGateError` (``corpus_mismatch``) unless ``pins`` may share a comparison table.

    Every column must have the same pin except ``retrieval``, and no two columns
    the same ``retrieval``; there must be at least two columns.
    """
    if len(pins) < 2:
        raise TraceGateError(
            GateRefusal.CORPUS_MISMATCH,
            f"a cross-mode table needs at least two modes, got {len(pins)}",
        )
    modes = [pin.retrieval for pin in pins]
    if len(set(modes)) != len(modes):
        raise TraceGateError(
            GateRefusal.CORPUS_MISMATCH,
            f"a cross-mode table needs a different retrieval mode in each column, got {modes}",
        )
    for i, pin in enumerate(pins[1:], start=1):
        differences = _differences(pin, pins[0], compare_retrieval=False)
        if differences:
            raise TraceGateError(
                GateRefusal.CORPUS_MISMATCH,
                f"column {i} ({pin.retrieval}) differs from column 0 ({pins[0].retrieval}) "
                "in more than retrieval: " + "; ".join(differences),
            )


def _differences(pin: CorpusPin, expected: CorpusPin, *, compare_retrieval: bool) -> list[str]:
    """What differs between two pins, most specific first; empty if they match."""
    found: list[str] = []
    if pin.corpus_id != expected.corpus_id:
        found.append(f"corpus_id {pin.corpus_id!r}, expected {expected.corpus_id!r}")
    if compare_retrieval and pin.retrieval != expected.retrieval:
        found.append(f"retrieval {pin.retrieval!r}, expected {expected.retrieval!r}")
    if pin.engine_version != expected.engine_version:
        found.append(
            f"CitationNeeded version {pin.engine_version!r}, expected {expected.engine_version!r}"
        )
    if pin.engine_commit != expected.engine_commit:
        found.append(
            f"CitationNeeded commit {pin.engine_commit[:12]}, "
            f"expected {expected.engine_commit[:12]}"
        )
    if (
        pin.engine_url is not None
        and expected.engine_url is not None
        and pin.engine_url != expected.engine_url
    ):
        found.append(f"CitationNeeded url {pin.engine_url!r}, expected {expected.engine_url!r}")
    if pin.index_fingerprint_scheme != expected.index_fingerprint_scheme:
        found.append(
            f"index_fingerprint_scheme {pin.index_fingerprint_scheme}, "
            f"expected {expected.index_fingerprint_scheme}"
        )
    if pin.index_format_version != expected.index_format_version:
        found.append(
            f"index_format_version {pin.index_format_version}, "
            f"expected {expected.index_format_version}"
        )
    if pin.index_fingerprint != expected.index_fingerprint:
        files = [
            name
            for name in INDEX_FILES
            if pin.index_file_sha256.get(name) != expected.index_file_sha256.get(name)
        ]
        where = f" (index files differ: {', '.join(files)})" if files else ""
        found.append(
            f"index_fingerprint {pin.index_fingerprint[:12]}, "
            f"expected {expected.index_fingerprint[:12]}{where}"
        )
    if pin.pages_sha256 != expected.pages_sha256:
        found.append(
            f"fetch pages_sha256 {_short(pin.pages_sha256)}, "
            f"expected {_short(expected.pages_sha256)}"
        )
    return found


def _short(digest: str | None) -> str:
    return "none (no fetch_url)" if digest is None else digest[:12]
