"""The CitationNeeded code a run searched with, in its corpus pin (Chad's M3 review MINOR-3).

The index bytes pin documents, chunks, vectors and BM25 statistics, but not
the tokenizer or query-time embedder code that turns a query into a search.
`RagEngineBackend` reports ``rag_engine.__version__`` and the git commit the
installed CitationNeeded was built from (`installed_engine_commit`, PEP 610
``direct_url.json``); ``arp run`` records both in ``run_config.corpus``, and
the M4 gate refuses a trace without a commit (``unpinned_corpus``) and one
whose version or commit differs from the runner's own (``corpus_mismatch``).
Traces come from real ``arp run --provider oracle`` runs over a hashing-
embedder index (no model calls, no network); other installs are simulated
with real ``.dist-info`` directories in ``tmp_path``.
"""

from __future__ import annotations

import json
import re
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import rag_engine
from pydantic import ValidationError

from agentic_research.backends import rag_engine as backend_module
from agentic_research.backends.index_pin import INDEX_FILES, index_fingerprint
from agentic_research.backends.rag_engine import (
    ENGINE_DISTRIBUTION,
    EngineInstall,
    EngineUnknownReason,
    RagEngineBackend,
    RetrievalMode,
    installed_engine_commit,
)
from agentic_research.cli import main
from agentic_research.trace import (
    CorpusConfig,
    CorpusPin,
    GateRefusal,
    Trace,
    TraceGateError,
    corpus_pin,
    read_trace,
    require_cross_mode,
    require_same_corpus,
    require_suite_member,
)
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, build_index

ROOT = Path(__file__).parent.parent
VELMORA = Path(__file__).parent / "fixtures" / "trajectories" / "velmora_designer.json"
QUESTION = "Who designed the Velmora Bridge?"
SHA_A = "a" * 64
COMMIT_B = "d" * 40


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(FIXTURE_CORPUS, tmp_path_factory.mktemp("rag") / "index", FIXTURE_CORPUS_ID)


def _locked_commit() -> str:
    """The CitationNeeded commit ``uv.lock`` resolved the ``@v1.0.0`` requirement to."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (package,) = [p for p in lock["package"] if p["name"] == ENGINE_DISTRIBUTION]
    url, _, commit = package["source"]["git"].partition("#")
    assert url.endswith("?rev=v1.0.0")
    return str(commit)


def _arp(index: Path, out: Path, *extra: str) -> Trace:
    args = [
        "run", "--provider", "oracle", "--trajectory", str(VELMORA), "--question", QUESTION,
        "--index", str(index), "--corpus-id", FIXTURE_CORPUS_ID, "--run-id", "pin",
        "--trace-out", str(out), *extra,
    ]  # fmt: skip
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
        engine_version=backend.engine_version,
        engine_commit=backend.engine_commit,
        engine_url=backend.engine_url,
    )
    return CorpusPin.of(corpus, None)


def _refusal(trace: Trace, expected: CorpusPin | None = None) -> TraceGateError:
    with pytest.raises(TraceGateError) as excinfo:
        if expected is None:
            corpus_pin(trace)
        else:
            require_suite_member(trace, expected)
    return excinfo.value


def _corpus(**fields: Any) -> dict[str, Any]:
    files = dict.fromkeys(INDEX_FILES, SHA_A)
    base: dict[str, Any] = {
        "corpus_id": "c",
        "retrieval": "lexical",
        "index_fingerprint": index_fingerprint(2, files),
        "index_format_version": 2,
        "index_fingerprint_scheme": 2,
        "index_file_sha256": files,
        "engine_version": "1.0.0",
        "engine_commit": COMMIT_B,
    }
    return {k: v for k, v in {**base, **fields}.items() if v is not None}


# --- what the backend and a run record ------------------------------------------------------


def test_the_backend_reports_the_installed_citationneeded_version_and_locked_commit(
    index_dir: Path,
) -> None:
    backend = RagEngineBackend(index_dir, corpus_id=FIXTURE_CORPUS_ID)
    assert backend.engine_version == rag_engine.__version__ == "1.0.0"
    # The environment installs the @v1.0.0 requirement; its commit is the one uv.lock pins.
    assert backend.engine_commit == installed_engine_commit() == _locked_commit()


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
def test_a_run_records_the_engine_and_passes_the_suite_gate(
    index_dir: Path, tmp_path: Path, mode: RetrievalMode
) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl", "--retrieval", mode)
    config = trace.run_config
    assert config is not None and config.corpus is not None
    assert (config.corpus.engine_version, config.corpus.engine_commit) == (
        "1.0.0",
        _locked_commit(),
    )
    pin = corpus_pin(trace)
    assert (pin.engine_version, pin.engine_commit) == ("1.0.0", _locked_commit())
    assert pin == _backend_pin(index_dir, mode)
    assert require_suite_member(trace, _backend_pin(index_dir, mode)) == config


# --- installed_engine_commit ---------------------------------------------------------------


def _site(tmp_path: Path, direct_url: object | None) -> tuple[Path, Path]:
    """A site-packages with ``rag_engine/__init__.py`` and a ``.dist-info``; returns both."""
    site = tmp_path / "site"
    module = site / "rag_engine" / "__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text('__version__ = "1.0.0"\n')
    info = site / "production_rag_engine-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: production-rag-engine\n")
    if isinstance(direct_url, str):
        (info / "direct_url.json").write_text(direct_url)
    elif direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url))
    return info, module


def _use(monkeypatch: pytest.MonkeyPatch, info: Path) -> None:
    def distribution(name: str) -> metadata.Distribution:
        assert name == ENGINE_DISTRIBUTION
        return metadata.PathDistribution(info)

    monkeypatch.setattr(metadata, "distribution", distribution)


def _git(commit: object, vcs: str = "git") -> dict[str, Any]:
    return {
        "url": "https://github.com/miguelzzzzzzzz/CitationNeeded",
        "vcs_info": {"vcs": vcs, "commit_id": commit, "requested_revision": "v1.0.0"},
    }


@pytest.mark.parametrize("commit", ["0123456789abcdef0123456789abcdef01234567", "e" * 64])
def test_a_git_install_reports_its_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str
) -> None:
    info, module = _site(tmp_path, _git(commit))
    _use(monkeypatch, info)
    assert installed_engine_commit(module_file=str(module)) == commit  # SHA-1 or SHA-256 repo


@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        "{not json",
        ["vcs_info"],
        {"url": "file:///src/CitationNeeded", "dir_info": {"editable": True}},
        {"url": "https://example.org/rag.tar.gz", "archive_info": {}},
        _git("0123456789abcdef0123456789abcdef01234567", vcs="hg"),
        _git("b8015f3"),
        _git("B" * 40),
        _git(None),
        {"url": "https://github.com/x/y", "vcs_info": "git"},
    ],
    ids=[
        "no-direct-url",
        "malformed-json",
        "not-an-object",
        "editable-checkout",
        "archive",
        "not-git",
        "short-commit",
        "uppercase-commit",
        "no-commit",
        "vcs-info-not-an-object",
    ],
)
def test_an_install_with_no_known_commit_reports_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_url: object
) -> None:
    info, module = _site(tmp_path, direct_url)
    _use(monkeypatch, info)
    assert installed_engine_commit(module_file=str(module)) is None


def test_a_shadowed_install_reports_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The distribution records a commit, but Python imported rag_engine from elsewhere
    # (say a checkout on PYTHONPATH): the commit does not describe the code that ran.
    info, module = _site(tmp_path, _git("f" * 40))
    _use(monkeypatch, info)
    assert installed_engine_commit(module_file=str(module)) == "f" * 40
    other = tmp_path / "checkout" / "rag_engine" / "__init__.py"
    other.parent.mkdir(parents=True)
    other.write_text("")
    assert installed_engine_commit(module_file=str(other)) is None
    # Default: the module Python actually imported, which is not this site.
    assert installed_engine_commit() is None


def test_no_installed_distribution_reports_none() -> None:
    assert installed_engine_commit("no-such-distribution-rabbithole") is None


# --- CorpusConfig ----------------------------------------------------------------------------


def test_corpus_config_round_trips_the_engine_and_reads_older_traces() -> None:
    pinned = CorpusConfig.model_validate(_corpus())
    assert CorpusConfig.model_validate(pinned.model_dump(mode="json")) == pinned
    older = CorpusConfig.model_validate(_corpus(engine_version=None, engine_commit=None))
    assert older.engine_version is None and older.engine_commit is None
    unknown = CorpusConfig.model_validate(_corpus(engine_commit=None))
    assert unknown.engine_version == "1.0.0" and unknown.engine_commit is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"engine_version": None}, "engine_commit needs an engine_version"),
        ({"engine_version": ""}, "at least 1 character"),
        ({"engine_commit": "b8015f3"}, "String should match pattern"),
        ({"engine_commit": "D" * 40}, "String should match pattern"),
        ({"engine_commit": "d" * 41}, "String should match pattern"),
    ],
    ids=["commit-without-version", "empty-version", "short", "uppercase", "41-chars"],
)
def test_corpus_config_refuses_a_malformed_engine(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(message)):
        CorpusConfig.model_validate(_corpus(**fields))


# --- the gate ---------------------------------------------------------------------------------


def _engine_commit_is(monkeypatch: pytest.MonkeyPatch, commit: str | None = None) -> None:
    """Make the next backend report ``commit`` as its CitationNeeded commit."""
    url = None if commit is None else "https://github.com/miguelzzzzzzzz/CitationNeeded"
    reason: EngineUnknownReason | None = "dir_info" if commit is None else None
    monkeypatch.setattr(
        backend_module,
        "installed_engine",
        lambda: EngineInstall(commit=commit, url=url, unknown_reason=reason),
    )


def test_a_run_whose_commit_is_unknown_is_unpinned(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _backend_pin(index_dir)
    _engine_commit_is(monkeypatch)
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    config = trace.run_config
    assert config is not None and config.corpus is not None
    assert (config.corpus.engine_version, config.corpus.engine_commit) == ("1.0.0", None)
    for refusal in (_refusal(trace), _refusal(trace, expected)):
        assert refusal.reason is GateRefusal.UNPINNED_CORPUS
        assert "records no CitationNeeded commit" in str(refusal)


def test_a_trace_from_before_the_engine_pin_is_unpinned(index_dir: Path, tmp_path: Path) -> None:
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    config, *rest = trace.run.events
    attributes = json.loads(json.dumps(config.attributes))
    for key in ("engine_version", "engine_commit", "engine_url", "engine_unknown_reason"):
        del attributes["corpus"][key]
    run = trace.run.model_copy(
        update={"events": [config.model_copy(update={"attributes": attributes}), *rest]}
    )
    older = Trace(header=trace.header, spans=[run if s is trace.run else s for s in trace.spans])
    refusal = _refusal(older)
    assert refusal.reason is GateRefusal.UNPINNED_CORPUS
    assert "written before 2026-12-10" in str(refusal)


def test_a_run_with_another_citationneeded_commit_is_a_corpus_mismatch(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _backend_pin(index_dir)
    _engine_commit_is(monkeypatch, COMMIT_B)
    trace = _arp(index_dir, tmp_path / "t.jsonl")
    pin = corpus_pin(trace)  # pinned: same index bytes, other code
    assert pin.engine_commit == COMMIT_B and pin.index_fingerprint == expected.index_fingerprint
    refusal = _refusal(trace, expected)
    assert refusal.reason is GateRefusal.CORPUS_MISMATCH
    assert str(refusal) == (
        "corpus_mismatch: differs from the suite's corpus: CitationNeeded commit "
        f"{COMMIT_B[:12]}, expected {_locked_commit()[:12]}"
    )


def test_another_citationneeded_version_is_a_corpus_mismatch(index_dir: Path) -> None:
    expected = _backend_pin(index_dir)
    other = CorpusPin(**{**vars(expected), "engine_version": "1.1.0"})
    with pytest.raises(
        TraceGateError, match=re.escape("CitationNeeded version '1.1.0', expected '1.0.0'")
    ) as excinfo:
        require_same_corpus(other, expected)
    assert excinfo.value.reason is GateRefusal.CORPUS_MISMATCH


def test_cross_mode_columns_must_share_the_engine(index_dir: Path) -> None:
    lexical, hybrid = _backend_pin(index_dir, "lexical"), _backend_pin(index_dir, "hybrid")
    require_cross_mode([lexical, hybrid])
    other = CorpusPin(**{**vars(hybrid), "engine_commit": COMMIT_B})
    with pytest.raises(TraceGateError, match=r"column 1 \(hybrid\) .*CitationNeeded commit dddd"):
        require_cross_mode([lexical, other])
