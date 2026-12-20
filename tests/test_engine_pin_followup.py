"""The 4ea5b3b follow-up: engine url, unknown-commit reasons, default BM25 tokenizer, schema v2.

Bogart's follow-up list for the CitationNeeded engine pin (4ea5b3b): traces
are written as schema version 2 (the reader still accepts version 1);
``run_config.corpus`` records the ``url`` of the git install beside its
commit, and why the commit is unknown when it is; the suite gate names that
reason, refuses a schema-2 corpus with a commit but no url, and compares urls
when both pins have one; `RagEngineBackend` refuses an index whose BM25
retriever does not use CitationNeeded's default tokenizer. Traces come from
real ``arp run --provider oracle`` runs over a hashing-embedder index.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from rag_engine.retrieval import load_index
from rag_engine.retrieval.bm25 import tokenize

from agentic_research.backends import rag_engine as backend_module
from agentic_research.backends.base import BackendError
from agentic_research.backends.rag_engine import (
    ENGINE_UNKNOWN_REASONS,
    EngineInstall,
    RagEngineBackend,
    RetrievalMode,
    installed_engine,
)
from agentic_research.cli import main
from agentic_research.trace import (
    SCHEMA_VERSION,
    CorpusConfig,
    GateRefusal,
    Trace,
    TraceGateError,
    corpus_pin,
    dumps_trace,
    loads_trace,
    read_trace,
    require_same_corpus,
    require_suite_member,
)
from agentic_research.trace.io import TraceSchemaVersionError
from agentic_research.trace.schema import READABLE_SCHEMA_VERSIONS
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, build_index
from test_engine_pin import (
    QUESTION,
    VELMORA,
    _arp,
    _backend_pin,
    _corpus,
    _git,
    _refusal,
    _site,
    _use,
)

ENGINE_URL = "https://github.com/miguelzzzzzzzz/CitationNeeded"


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(FIXTURE_CORPUS, tmp_path_factory.mktemp("rag") / "index", FIXTURE_CORPUS_ID)


def _header_version(trace: Trace, version: object) -> str:
    lines = dumps_trace(trace).split("\n")
    header = json.loads(lines[0])
    header["schema_version"] = version
    lines[0] = json.dumps(header)
    return "\n".join(lines)


def _edit_corpus(trace: Trace, **fields: Any) -> Trace:
    """The trace with ``fields`` set (or, for ``None``, removed) in its corpus record."""
    config, *rest = trace.run.events
    attributes = json.loads(json.dumps(config.attributes))
    for key, value in fields.items():
        if value is None:
            attributes["corpus"].pop(key, None)
        else:
            attributes["corpus"][key] = value
    run = trace.run.model_copy(
        update={"events": [config.model_copy(update={"attributes": attributes}), *rest]}
    )
    return Trace(header=trace.header, spans=[run if s is trace.run else s for s in trace.spans])


# --- schema version 2 ---------------------------------------------------------------


def test_new_traces_are_schema_version_2_and_the_reader_accepts_1_and_2(
    index_dir: Path, tmp_path: Path
) -> None:
    assert SCHEMA_VERSION == 2
    assert READABLE_SCHEMA_VERSIONS == (1, 2)
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    assert trace.header.schema_version == 2
    v1 = loads_trace(_header_version(trace, 1))
    assert v1.header.schema_version == 1 and v1.spans == trace.spans
    assert loads_trace(_header_version(trace, 2)) == trace
    with pytest.raises(TraceSchemaVersionError) as excinfo:
        loads_trace(_header_version(trace, 3), source="t.jsonl")
    assert "schema_version 3 is not supported" in str(excinfo.value)
    assert "understands schema_version 1 and 2" in str(excinfo.value)


def test_a_schema_1_trace_with_the_engine_pin_still_passes_the_suite_gate(
    index_dir: Path, tmp_path: Path
) -> None:
    # Written 2026-12-10 to 2026-12-19: a commit, but no url.
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    older = loads_trace(_header_version(_edit_corpus(trace, engine_url=None), 1))
    assert require_suite_member(older, _backend_pin(index_dir)).citations_verified


def test_a_schema_2_trace_with_a_commit_but_no_url_is_unpinned(
    index_dir: Path, tmp_path: Path
) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    refusal = _refusal(_edit_corpus(trace, engine_url=None), _backend_pin(index_dir))
    assert refusal.reason is GateRefusal.UNPINNED_CORPUS
    assert "records a CitationNeeded commit but no engine_url" in str(refusal)


# --- the engine url -----------------------------------------------------------------


def test_a_run_records_the_engine_url_beside_the_commit(index_dir: Path, tmp_path: Path) -> None:
    backend = RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID)
    assert backend.engine_url == ENGINE_URL
    assert backend.engine_unknown_reason is None
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    config = trace.run_config
    assert config is not None and config.corpus is not None
    assert config.corpus.engine_url == ENGINE_URL
    assert config.corpus.engine_unknown_reason is None
    assert corpus_pin(trace).engine_url == ENGINE_URL
    assert _backend_pin(index_dir).engine_url == ENGINE_URL


def test_installed_engine_reports_the_url_of_a_git_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info, module = _site(tmp_path, _git("f" * 40))
    _use(monkeypatch, info)
    assert installed_engine(module_file=str(module)) == EngineInstall("f" * 40, ENGINE_URL, None)


def test_another_engine_url_at_the_same_commit_is_a_corpus_mismatch(index_dir: Path) -> None:
    expected = _backend_pin(index_dir)
    fork = replace(expected, engine_url="https://example.org/fork/CitationNeeded")
    with pytest.raises(TraceGateError) as excinfo:
        require_same_corpus(fork, expected)
    assert excinfo.value.reason is GateRefusal.CORPUS_MISMATCH
    assert "CitationNeeded url 'https://example.org/fork/CitationNeeded'" in str(excinfo.value)
    assert f"expected {ENGINE_URL!r}" in str(excinfo.value)
    # A schema-1 pin has no url: nothing to compare.
    require_same_corpus(replace(expected, engine_url=None), expected)


# --- unknown-commit reasons ------------------------------------------------------------


_REASONS: list[tuple[object, str]] = [
    (None, "no_direct_url"),
    ("{not json", "malformed_record"),
    (["vcs_info"], "malformed_record"),
    ({"url": "file:///src/CitationNeeded", "dir_info": {"editable": True}}, "dir_info"),
    ({"url": "file:///src/CitationNeeded", "dir_info": {}}, "dir_info"),
    ({"url": "https://example.org/rag.tar.gz", "archive_info": {}}, "archive_info"),
    (_git("0123456789abcdef0123456789abcdef01234567", vcs="hg"), "not_git"),
    (_git("b8015f3"), "invalid_commit"),
    (_git("B" * 40), "invalid_commit"),
    (_git(None), "invalid_commit"),
    ({"url": "https://github.com/x/y", "vcs_info": "git"}, "malformed_record"),
    ({**_git("f" * 40), "url": ""}, "no_url"),
    ({k: v for k, v in _git("f" * 40).items() if k != "url"}, "no_url"),
]


@pytest.mark.parametrize(("direct_url", "reason"), _REASONS)
def test_installed_engine_names_why_the_commit_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_url: object, reason: str
) -> None:
    info, module = _site(tmp_path, direct_url)
    _use(monkeypatch, info)
    install = installed_engine(module_file=str(module))
    assert install == EngineInstall(None, None, reason)  # type: ignore[arg-type]
    assert reason in ENGINE_UNKNOWN_REASONS


def test_shadowed_and_missing_installs_name_their_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info, _ = _site(tmp_path, _git("f" * 40))
    _use(monkeypatch, info)
    assert installed_engine().unknown_reason == "shadowed_install"


def test_a_missing_distribution_names_its_reason() -> None:
    assert installed_engine("no-such-distribution-rabbithole").unknown_reason == "no_distribution"


def _install_is(monkeypatch: pytest.MonkeyPatch, install: EngineInstall) -> None:
    monkeypatch.setattr(backend_module, "installed_engine", lambda: install)


@pytest.mark.parametrize("reason", ["dir_info", "no_direct_url", "shadowed_install"])
def test_a_run_with_an_unknown_commit_records_the_reason_and_the_gate_names_it(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    expected = _backend_pin(index_dir)
    _install_is(monkeypatch, EngineInstall(None, None, reason))  # type: ignore[arg-type]
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    config = trace.run_config
    assert config is not None and config.corpus is not None
    assert config.corpus.engine_commit is None and config.corpus.engine_url is None
    assert config.corpus.engine_unknown_reason == reason
    backend = RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID)
    assert backend.engine_unknown_reason == reason and backend.engine_url is None
    for refusal in (_refusal(trace), _refusal(trace, expected)):
        assert refusal.reason is GateRefusal.UNPINNED_CORPUS
        assert f"not installed from a known git commit: {reason}" in str(refusal)


def test_an_unknown_commit_without_a_recorded_reason_says_so(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_is(monkeypatch, EngineInstall(None, None, "dir_info"))
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    older = _edit_corpus(trace, engine_unknown_reason=None)
    refusal = _refusal(older)
    assert refusal.reason is GateRefusal.UNPINNED_CORPUS
    assert "reason not recorded (written before 2026-12-20)" in str(refusal)


# --- CorpusConfig validation ---------------------------------------------------------


def test_corpus_config_round_trips_the_url_and_the_reason() -> None:
    pinned = CorpusConfig.model_validate(_corpus(engine_url=ENGINE_URL))
    assert pinned.engine_url == ENGINE_URL
    assert CorpusConfig.model_validate(pinned.model_dump(mode="json")) == pinned
    unknown = CorpusConfig.model_validate(
        _corpus(engine_commit=None, engine_unknown_reason="dir_info")
    )
    assert unknown.engine_unknown_reason == "dir_info"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"engine_commit": None, "engine_url": ENGINE_URL}, "engine_url needs an engine_commit"),
        ({"engine_unknown_reason": "dir_info"}, "engine_unknown_reason needs a None"),
        (
            {"engine_commit": None, "engine_unknown_reason": "because"},
            "Input should be",
        ),
        ({"engine_url": ""}, "at least 1 character"),
    ],
)
def test_corpus_config_refuses_inconsistent_engine_fields(
    fields: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        CorpusConfig.model_validate(_corpus(**fields))


# --- the default BM25 tokenizer ------------------------------------------------------


def _prefixed_tokenizer(text: str) -> list[str]:
    """A custom tokenizer with the default token count, so the index still loads."""
    return ["x" + token for token in tokenize(text)]


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
def test_the_backend_refuses_an_index_loaded_with_a_custom_tokenizer(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch, mode: RetrievalMode
) -> None:
    real_load = load_index

    def custom_load(path: Path) -> Any:
        return real_load(path, tokenizer=_prefixed_tokenizer)

    RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID, mode=mode)
    monkeypatch.setattr(backend_module, "load_index", custom_load)
    with pytest.raises(BackendError, match="default BM25 tokenizer"):
        RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID, mode=mode)


def test_arp_run_refuses_a_custom_tokenizer_index(
    index_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_load = load_index
    monkeypatch.setattr(
        backend_module, "load_index", lambda path: real_load(path, tokenizer=_prefixed_tokenizer)
    )
    out = tmp_path / "t.jsonl"
    code = main(
        [
            "run", "--provider", "oracle", "--trajectory", str(VELMORA), "--question", QUESTION,
            "--index", str(index_dir), "--corpus-id", FIXTURE_CORPUS_ID, "--trace-out", str(out),
        ]
    )  # fmt: skip
    assert code == 2
    assert "default BM25 tokenizer" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
def test_the_default_tokenizer_is_accepted(index_dir: Path, mode: RetrievalMode) -> None:
    assert RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID, mode=mode).mode == mode


# --- a mismatch in lexical/bm25.json only ---------------------------------------------


def test_a_mismatch_in_bm25_json_only_names_exactly_that_file(
    index_dir: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(index_dir, copy)
    target = copy / "lexical" / "bm25.json"
    before = target.read_bytes()
    target.write_bytes(json.dumps(json.loads(before), indent=4).encode("utf-8"))
    assert target.read_bytes() != before
    expected = _backend_pin(index_dir)
    other = _backend_pin(copy)
    differing = [
        name
        for name in expected.index_file_sha256
        if expected.index_file_sha256[name] != other.index_file_sha256[name]
    ]
    assert differing == ["lexical/bm25.json"]
    refusal = _refusal(_arp(copy, tmp_path / "t.jsonl"), expected)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    match = str(refusal).split("index files differ: ", 1)[1].rstrip(")")
    assert match == "lexical/bm25.json"
    assert read_trace(tmp_path / "t.jsonl").header.schema_version == 2
