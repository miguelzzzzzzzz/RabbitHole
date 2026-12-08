"""The M4 suite gate on corpus pins (Chad's M3 review MINOR-3, Bogart's M4 rules patch).

Every trace a suite scores must have searched the same index and been shown
the same fixture pages, and say so in a form the gate can trust:
``unpinned_corpus`` for a trace with nothing reliable to compare (no
fingerprint, or one whose recipe it cannot name), ``live_fetch`` for live
pages, ``corpus_mismatch`` for a trace pinned to anything but the suite's
corpus, naming the index files that differ. Traces come from real
``arp run --provider oracle`` runs over CitationNeeded indexes built from the
fixture corpus with the offline hashing embedder (no model calls, no
network); older trace shapes are made by editing the run's ``run_config``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from rag_engine.config import ChunkingConfig

from agentic_research.backends.index_pin import (
    INDEX_FILES,
    INDEX_FINGERPRINT_SCHEME,
    index_fingerprint,
)
from agentic_research.backends.rag_engine import RagEngineBackend, RetrievalMode
from agentic_research.cli import main
from agentic_research.trace import (
    FETCH_CONFIG_EVENT,
    RUN_CONFIG_EVENT,
    CorpusConfig,
    CorpusPin,
    FetchConfig,
    GateRefusal,
    SpanEvent,
    Trace,
    TraceGateError,
    corpus_pin,
    read_trace,
    require_citations_verified,
    require_cross_mode,
    require_same_corpus,
    require_suite_member,
)
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, build_index

FIXTURES = Path(__file__).parent / "fixtures"
VELMORA = FIXTURES / "trajectories" / "velmora_designer.json"
PAGES_DIR = FIXTURES / "pages"
QUESTION = "Who designed the Velmora Bridge?"
SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(FIXTURE_CORPUS, tmp_path_factory.mktemp("rag") / "index", FIXTURE_CORPUS_ID)


def _arp(
    index: Path, out: Path, *extra: str, trajectory: Path = VELMORA, verifier: str | None = None
) -> Trace:
    args = [
        "run", "--provider", "oracle", "--trajectory", str(trajectory), "--question", QUESTION,
        "--index", str(index), "--corpus-id", FIXTURE_CORPUS_ID, "--run-id", "pin",
        "--trace-out", str(out), *extra,
    ]  # fmt: skip
    if verifier is not None:
        args += ["--verifier", verifier]
    assert main(args) == 0
    return read_trace(out)


def _backend_pin(index: Path, mode: RetrievalMode = "lexical") -> CorpusPin:
    """The pin a runner computes from the backend it loaded (never from a trace)."""
    backend = RagEngineBackend(index, corpus_id=FIXTURE_CORPUS_ID, mode=mode)
    corpus = CorpusConfig(
        corpus_id=backend.corpus_id,
        retrieval=backend.mode,
        index_fingerprint=backend.index_fingerprint,
        index_format_version=backend.index_format_version,
        index_fingerprint_scheme=backend.index_fingerprint_scheme,
        index_file_sha256=backend.index_file_sha256,
    )
    return CorpusPin.of(corpus, None)


def _digests(index: Path) -> dict[str, str]:
    return {name: hashlib.sha256((index / name).read_bytes()).hexdigest() for name in INDEX_FILES}


def _with_run_events(trace: Trace, events: list[SpanEvent], *, validate: bool = True) -> Trace:
    spans = [s.model_copy(update={"events": events}) if s is trace.run else s for s in trace.spans]
    if validate:
        return Trace(header=trace.header, spans=spans)
    return Trace.model_construct(header=trace.header, spans=spans)


def _with_corpus(trace: Trace, **corpus: Any) -> Trace:
    """``trace`` with its ``run_config.corpus`` fields replaced (``None`` drops a key)."""
    config, *rest = trace.run.events
    attributes = json.loads(json.dumps(config.attributes))
    for key, value in corpus.items():
        attributes["corpus"][key] = value
    return _with_run_events(trace, [config.model_copy(update={"attributes": attributes}), *rest])


def _refusal(trace: Trace, expected: CorpusPin | None = None) -> TraceGateError:
    with pytest.raises(TraceGateError) as excinfo:
        if expected is None:
            corpus_pin(trace)
        else:
            require_suite_member(trace, expected)
    assert str(excinfo.value).startswith(f"{excinfo.value.reason.value}: ")
    return excinfo.value


def _pin(**update: Any) -> CorpusPin:
    files = dict.fromkeys(INDEX_FILES, SHA_A)
    base: dict[str, Any] = {
        "corpus_id": FIXTURE_CORPUS_ID,
        "retrieval": "lexical",
        "index_fingerprint": index_fingerprint(2, files),
        "index_format_version": 2,
        "index_fingerprint_scheme": INDEX_FINGERPRINT_SCHEME,
        "index_file_sha256": files,
        "pages_sha256": None,
    }
    return CorpusPin(**{**base, **update})


# --- what a run records -----------------------------------------------------------------


def test_the_backend_reports_the_digests_behind_its_fingerprint(index_dir: Path) -> None:
    backend = RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID)
    assert backend.index_fingerprint_scheme == INDEX_FINGERPRINT_SCHEME == 2
    assert backend.index_file_sha256 == _digests(index_dir)
    assert backend.index_fingerprint == index_fingerprint(2, backend.index_file_sha256)
    copy = backend.index_file_sha256
    copy["index.json"] = SHA_A  # a copy: the backend's own record is untouched
    assert backend.index_file_sha256 == _digests(index_dir)


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
def test_a_run_records_the_scheme_and_per_file_digests_and_passes_the_suite_gate(
    index_dir: Path, tmp_path: Path, mode: RetrievalMode
) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--retrieval", mode)
    config = trace.run_config
    assert config is not None and config.corpus is not None
    assert config.corpus.index_fingerprint_scheme == 2
    assert config.corpus.index_file_sha256 == _digests(index_dir)
    expected = _backend_pin(index_dir, mode)
    assert corpus_pin(trace) == expected
    assert expected.pages_sha256 is None  # no --pages: no fetch_url, no pages to pin
    assert hash(expected) == hash(corpus_pin(trace))  # usable as a dict key per suite
    with pytest.raises(TypeError):
        expected.index_file_sha256["index.json"] = SHA_A  # type: ignore[index]
    assert require_suite_member(trace, expected) == config == require_citations_verified(trace)


def test_a_run_with_pages_pins_the_served_pages_too(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--pages", str(PAGES_DIR))
    pin = corpus_pin(trace)
    (fetch,) = [e for e in trace.run.events if e.name == FETCH_CONFIG_EVENT]
    assert pin.pages_sha256 is not None and pin.pages_sha256 == fetch.attributes["pages_sha256"]
    assert pin == CorpusPin(**{**vars(_backend_pin(index_dir)), "pages_sha256": pin.pages_sha256})


# --- CorpusConfig: scheme and per-file digests ---------------------------------------------


def _corpus(**fields: Any) -> dict[str, Any]:
    files = dict.fromkeys(INDEX_FILES, SHA_A)
    base: dict[str, Any] = {
        "corpus_id": "c",
        "retrieval": "lexical",
        "index_fingerprint": index_fingerprint(2, files),
        "index_format_version": 2,
        "index_fingerprint_scheme": 2,
        "index_file_sha256": files,
    }
    return {k: v for k, v in {**base, **fields}.items() if v is not None}


def test_corpus_config_scheme_two_round_trips_with_its_digests() -> None:
    pinned = CorpusConfig.model_validate(_corpus())
    assert CorpusConfig.model_validate(pinned.model_dump(mode="json")) == pinned
    # Traces from 2026-12-05 to 2026-12-07 have a fingerprint and neither new field.
    dated = CorpusConfig.model_validate(
        _corpus(index_fingerprint=SHA_A, index_fingerprint_scheme=None, index_file_sha256=None)
    )
    assert dated.index_fingerprint_scheme is None and dated.index_file_sha256 is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"index_fingerprint": None, "index_format_version": None, "index_file_sha256": None},
            "index_fingerprint_scheme needs an index_fingerprint",
        ),
        ({"index_fingerprint_scheme": None}, "index_file_sha256 needs index_fingerprint_scheme 2"),
        ({"index_fingerprint_scheme": 1}, "index_file_sha256 needs index_fingerprint_scheme 2"),
        ({"index_file_sha256": None}, "needs index_file_sha256"),
        (
            {"index_file_sha256": {n: SHA_A for n in INDEX_FILES if n != "dense/vectors.npy"}},
            "missing ['dense/vectors.npy']",
        ),
        (
            {"index_file_sha256": {**dict.fromkeys(INDEX_FILES, SHA_A), "extra.bin": SHA_A}},
            "extra ['extra.bin']",
        ),
        (
            {
                "index_file_sha256": {
                    **dict.fromkeys(INDEX_FILES, SHA_A),
                    "lexical/bm25.json": SHA_B,
                }
            },
            "is not the scheme-2 digest",
        ),
        ({"index_format_version": 3}, "is not the scheme-2 digest"),
        (
            {"index_file_sha256": {**dict.fromkeys(INDEX_FILES, SHA_A), "index.json": "A" * 64}},
            "String should match pattern",
        ),
    ],
    ids=[
        "scheme-without-fingerprint",
        "digests-without-scheme",
        "digests-with-scheme-1",
        "scheme-2-without-digests",
        "missing-file",
        "extra-file",
        "fingerprint-not-from-digests",
        "format-version-not-in-fingerprint",
        "uppercase-digest",
    ],
)
def test_corpus_config_refuses_inconsistent_pins(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(message)):
        CorpusConfig.model_validate(_corpus(**fields))


def test_an_unknown_scheme_without_digests_still_reads() -> None:
    # A reader does not refuse a trace it cannot pin; the gate does (below).
    config = CorpusConfig.model_validate(
        _corpus(index_fingerprint_scheme=3, index_file_sha256=None, index_fingerprint=SHA_A)
    )
    assert config.index_fingerprint_scheme == 3


# --- unpinned_corpus and live_fetch -------------------------------------------------------


@pytest.mark.parametrize(
    ("corpus", "message"),
    [
        (
            {"index_fingerprint": None, "index_format_version": None,
             "index_fingerprint_scheme": None, "index_file_sha256": None},
            "has no index_fingerprint",
        ),
        (
            {"index_fingerprint_scheme": None, "index_file_sha256": None},
            "index_fingerprint_scheme None, not 2",
        ),
        (
            {"index_fingerprint_scheme": 1, "index_file_sha256": None},
            "index_fingerprint_scheme 1, not 2",
        ),
        (
            {"index_fingerprint_scheme": 3, "index_file_sha256": None},
            "index_fingerprint_scheme 3, not 2",
        ),
    ],
    ids=["before-2026-12-05", "2026-12-05-to-07", "scheme-1", "unknown-scheme"],
)  # fmt: skip
def test_traces_without_a_trustworthy_fingerprint_are_unpinned(
    index_dir: Path, tmp_path: Path, corpus: dict[str, Any], message: str
) -> None:
    trace = _with_corpus(_arp(index_dir, tmp_path / "t.jsonl"), **corpus)
    assert require_citations_verified(trace).citations_verified  # verified, but not pinned
    for refusal in (_refusal(trace), _refusal(trace, _backend_pin(index_dir))):
        assert refusal.reason is GateRefusal.UNPINNED_CORPUS
        assert message in str(refusal)


def test_two_unpinned_traces_never_match_each_other(index_dir: Path, tmp_path: Path) -> None:
    # Without the refusal both would compare equal as None == None.
    unpinned = {
        "index_fingerprint": None,
        "index_format_version": None,
        "index_fingerprint_scheme": None,
        "index_file_sha256": None,
    }
    traces = [_with_corpus(_arp(index_dir, tmp_path / f"{i}.jsonl"), **unpinned) for i in range(2)]
    for trace in traces:
        assert _refusal(trace).reason is GateRefusal.UNPINNED_CORPUS


def test_a_run_without_a_corpus_is_unpinned(tmp_path: Path) -> None:
    out = tmp_path / "t.jsonl"
    trajectory = tmp_path / "give_up.json"
    trajectory.write_text(json.dumps([{"kind": "give_up", "reason": "no_corpus"}]))
    args = ["run", "--provider", "oracle", "--trajectory", str(trajectory), "--question", "Q?"]
    assert main([*args, "--trace-out", str(out)]) == 1  # a citations run needs a corpus
    trace = read_trace(out)
    config = trace.run_config
    assert config is not None and config.corpus is None
    refusal = _refusal(trace)
    assert refusal.reason is GateRefusal.UNPINNED_CORPUS and "searched no corpus" in str(refusal)


def test_pages_pinned_only_by_the_legacy_raw_html_digest_are_unpinned(
    index_dir: Path, tmp_path: Path
) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--pages", str(PAGES_DIR))
    config, fetch = trace.run.events
    legacy = dict(fetch.attributes)
    legacy["fixtures_sha256"] = legacy.pop("pages_sha256")
    edited = _with_run_events(trace, [config, fetch.model_copy(update={"attributes": legacy})])
    refusal = _refusal(edited)
    assert refusal.reason is GateRefusal.UNPINNED_CORPUS and "fixtures_sha256" in str(refusal)


def test_a_duplicate_or_invalid_fetch_config_is_unpinned(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--pages", str(PAGES_DIR))
    config, fetch = trace.run.events
    garbled = fetch.model_copy(update={"attributes": {**fetch.attributes, "live": "maybe"}})
    cases = {"2 fetch_config events": [config, fetch, fetch], "validation error": [config, garbled]}
    for message, events in cases.items():
        refusal = _refusal(_with_run_events(trace, events, validate=False))
        assert refusal.reason is GateRefusal.UNPINNED_CORPUS and message in str(refusal)


def test_a_live_fetch_run_is_refused_as_live_fetch(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "true")
    monkeypatch.setenv("ARP_FETCH_ALLOWLIST", "example.org")
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--pages", str(PAGES_DIR))
    (fetch,) = [e for e in trace.run.events if e.name == FETCH_CONFIG_EVENT]
    assert fetch.attributes["live"] is True
    for refusal in (_refusal(trace), _refusal(trace, _backend_pin(index_dir))):
        assert refusal.reason is GateRefusal.LIVE_FETCH


def test_corpus_pin_reports_run_config_refusals_first(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    assert _refusal(_with_run_events(trace, [])).reason is GateRefusal.NO_RUN_CONFIG


# --- corpus_mismatch ------------------------------------------------------------------------


def _refused_files(refusal: TraceGateError) -> list[str]:
    match = re.search(r"index files differ: ([^)]*)\)", str(refusal))
    assert match is not None, str(refusal)
    return match.group(1).split(", ")


def test_an_index_with_one_extra_document_is_a_corpus_mismatch(
    index_dir: Path, tmp_path: Path
) -> None:
    # Chad's MINOR-2 probe, now through the suite gate.
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE_CORPUS, corpus)
    (corpus / "places" / "osk-delta.md").write_text(
        "# Osk Delta\n\nThe Osk meets the sea at the delta town of Brannock.\n", encoding="utf-8"
    )
    extra = build_index(corpus, tmp_path / "extra", FIXTURE_CORPUS_ID)
    expected = _backend_pin(index_dir)
    good = _arp(index_dir, tmp_path / "good.jsonl")
    odd = _arp(extra, tmp_path / "odd.jsonl")
    assert require_suite_member(good, expected).citations_verified
    refusal = _refusal(odd, expected)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    assert "documents.jsonl" in _refused_files(refusal)
    assert f"expected {expected.index_fingerprint[:12]}" in str(refusal)


def test_a_mismatch_names_exactly_the_index_files_that_differ(tmp_path: Path) -> None:
    # Chad's 589bc43 probe: chunk size 36 vs 40 leaves four of the seven files identical.
    built = {
        size: build_index(
            FIXTURE_CORPUS,
            tmp_path / str(size),
            FIXTURE_CORPUS_ID,
            ChunkingConfig(chunk_size=size, chunk_overlap=0, min_chunk_tokens=0),
        )
        for size in (36, 40)
    }
    expected = _backend_pin(built[36])
    refusal = _refusal(_arp(built[40], tmp_path / "t.jsonl"), expected)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    assert _refused_files(refusal) == [
        "dense/chunks.jsonl",
        "dense/vectors.npy",
        "lexical/chunks.jsonl",
    ]


def test_another_retrieval_mode_is_a_corpus_mismatch(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--retrieval", "hybrid")
    refusal = _refusal(trace, _backend_pin(index_dir, "lexical"))
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    assert str(refusal).endswith("retrieval 'hybrid', expected 'lexical'")


def test_other_pages_are_a_corpus_mismatch(index_dir: Path, tmp_path: Path) -> None:
    with_pages = _arp(index_dir, tmp_path / "pages.jsonl", "--pages", str(PAGES_DIR))
    without = _arp(index_dir, tmp_path / "plain.jsonl")
    # The suite served pages; a trace without fetch_url, or with other pages, is refused.
    expected = corpus_pin(with_pages)
    refusal = _refusal(without, expected)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    assert expected.pages_sha256 is not None
    short = expected.pages_sha256[:12]
    assert str(refusal).endswith(f"pages_sha256 none (no fetch_url), expected {short}")
    other_pages = CorpusPin(**{**vars(expected), "pages_sha256": SHA_B})
    refusal = _refusal(with_pages, other_pages)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH and "expected bbbbbbbbbbbb" in str(refusal)
    # And the other way round: a suite without pages refuses a trace that had some.
    assert _refusal(with_pages, _backend_pin(index_dir)).reason is GateRefusal.CORPUS_MISMATCH


def test_a_suite_refuses_only_the_odd_trace(index_dir: Path, tmp_path: Path) -> None:
    coarse = build_index(
        FIXTURE_CORPUS,
        tmp_path / "coarse",
        FIXTURE_CORPUS_ID,
        ChunkingConfig(chunk_size=256, chunk_overlap=0, min_chunk_tokens=0),
    )
    expected = _backend_pin(index_dir)
    suite = {
        "a": _arp(index_dir, tmp_path / "a.jsonl"),
        "odd": _arp(coarse, tmp_path / "odd.jsonl"),
        "b": _arp(index_dir, tmp_path / "b.jsonl"),
    }
    refused: dict[str, GateRefusal] = {}
    for name, trace in suite.items():
        try:
            require_suite_member(trace, expected)
        except TraceGateError as exc:
            refused[name] = exc.reason
    assert refused == {"odd": GateRefusal.CORPUS_MISMATCH}


def test_the_verifier_check_comes_before_the_corpus_check(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", verifier="accept-all")
    assert corpus_pin(trace) == _backend_pin(index_dir)  # pinned, but never citation-checked
    refusal = _refusal(trace, _backend_pin(index_dir))
    assert refusal.reason is GateRefusal.NOT_CITATIONS_VERIFIED


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"corpus_id": "other"}, "corpus_id 'other', expected"),
        ({"index_format_version": 3}, "index_format_version 3, expected 2"),
        ({"index_fingerprint_scheme": 3}, "index_fingerprint_scheme 3, expected 2"),
    ],
)
def test_require_same_corpus_names_each_field_that_differs(
    update: dict[str, Any], message: str
) -> None:
    require_same_corpus(_pin(), _pin())
    with pytest.raises(TraceGateError, match=re.escape(message)) as excinfo:
        require_same_corpus(_pin(**update), _pin())
    assert excinfo.value.reason is GateRefusal.CORPUS_MISMATCH


def test_a_fingerprint_difference_with_equal_files_names_no_file() -> None:
    other = _pin(index_fingerprint=SHA_B)
    with pytest.raises(TraceGateError) as excinfo:
        require_same_corpus(other, _pin())
    assert "index_fingerprint bbbbbbbbbbbb, expected" in str(excinfo.value)
    assert "index files differ" not in str(excinfo.value)


# --- cross-mode comparison tables ----------------------------------------------------------


def test_cross_mode_columns_may_differ_only_in_retrieval(index_dir: Path, tmp_path: Path) -> None:
    lexical, hybrid = (
        corpus_pin(_arp(index_dir, tmp_path / f"{mode}.jsonl", "--retrieval", mode))
        for mode in ("lexical", "hybrid")
    )
    require_cross_mode([lexical, hybrid])
    coarse = build_index(
        FIXTURE_CORPUS,
        tmp_path / "coarse",
        FIXTURE_CORPUS_ID,
        ChunkingConfig(chunk_size=256, chunk_overlap=0, min_chunk_tokens=0),
    )
    other_index = _backend_pin(coarse, "hybrid")
    with pytest.raises(TraceGateError, match=r"column 1 \(hybrid\) differs .*\(index files differ"):
        require_cross_mode([lexical, other_index])
    other_pages = CorpusPin(**{**vars(hybrid), "pages_sha256": SHA_B})
    with pytest.raises(TraceGateError, match="pages_sha256"):
        require_cross_mode([lexical, other_pages])


@pytest.mark.parametrize(
    ("pins", "message"),
    [
        ([], "at least two modes, got 0"),
        ([_pin()], "at least two modes, got 1"),
        ([_pin(), _pin()], "different retrieval mode in each column, got ['lexical', 'lexical']"),
    ],
)
def test_a_cross_mode_table_needs_two_distinct_modes(pins: list[CorpusPin], message: str) -> None:
    with pytest.raises(TraceGateError, match=re.escape(message)) as excinfo:
        require_cross_mode(pins)
    assert excinfo.value.reason is GateRefusal.CORPUS_MISMATCH


def test_fetch_config_and_run_config_event_names_are_the_trace_schemas() -> None:
    # The gate reads the same event names the loop writes.
    assert (RUN_CONFIG_EVENT, FETCH_CONFIG_EVENT) == ("run_config", "fetch_config")
    assert (
        FetchConfig.model_validate(
            {"fixture_pages": 0, "pages_sha256": SHA_A, "live": False, "live_allowlist": []}
        ).pages_sha256
        == SHA_A
    )
