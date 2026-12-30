"""`RagEngineBackend`: the `SearchBackend` adapter over a CitationNeeded index.

Consumes the CitationNeeded ``v1.0.0`` contract through its in-process API
(``load_index`` / ``load_documents`` and the retrievers), never its HTTP
service or ``answer`` command:

* The index must be format 2 (``index.json`` ``format_version``), checked here
  as well as by ``load_index``, which also re-checks every chunk offset against
  ``documents.jsonl`` and so refuses a tampered index.
* Every stored document must belong to the expected ``corpus_id``; RabbitHole
  always names the corpus explicitly and never relies on CitationNeeded's
  folder-name fallback.
* The backend fingerprints the index it loaded (`index_fingerprint`): a
  SHA-256 over the format version and the SHA-256 of the exact bytes of
  every file CitationNeeded reads from a format-2 index (`INDEX_FILES`:
  ``index.json``, ``documents.jsonl``, ``dense/manifest.json``,
  ``dense/chunks.jsonl``, ``dense/vectors.npy``, ``lexical/chunks.jsonl``,
  ``lexical/bm25.json``), read before and after loading (an index that
  changes while it loads, or lacks one of them, is refused). Equal
  fingerprints mean the same stored documents (text, ``content_hash``,
  offsets), the same chunks (boundaries and text, so another chunk size
  with the same chunk count differs), the same vectors and the same BM25
  statistics: the same index bytes, not just the same corpus. Runs record
  it in ``run_config.corpus`` (Chad's M3 review MINOR-2 and his note on
  589bc43), with the recipe number (`INDEX_FINGERPRINT_SCHEME`, 2) and the
  per-file digests (`index_file_sha256`), and the M4 gate compares it across
  a suite (`agentic_research.trace.gate`, Chad's M3 review MINOR-3).
* Hits go through the same payload as ``rag-engine search --json`` and are read
  by `parse_search_payload`, so the adapter gates on ``schema_version``, not on
  ``rag_engine.__version__``.
* The backend also reports the CitationNeeded code it searched with:
  ``engine_version`` (``rag_engine.__version__``) and ``engine_commit``
  (`installed_engine_commit`, the git commit the installed distribution was
  built from, or ``None`` when that is unknown). The index bytes do not pin
  the tokenizer or the query-time embedder; this code does. Runs record both
  in ``run_config.corpus`` and the M4 gate refuses a trace without a commit
  and compares both across a suite (Chad's M3 review MINOR-3). Neither gates
  loading an index.

``mode="lexical"`` (BM25) is the default. ``mode="hybrid"`` fuses the index's
dense and BM25 retrievers with reciprocal rank fusion; with a fastembed index
that needs fastembed and a model download (slow tests only), with a hashing
index it runs offline.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final, Literal, get_args

import rag_engine
from rag_engine.cli import SEARCH_JSON_SCHEMA_VERSION
from rag_engine.retrieval import HybridRetriever, LexicalRetriever, Retriever, load_index
from rag_engine.retrieval.bm25 import tokenize as bm25_tokenize
from rag_engine.retrieval.index_store import load_documents

from agentic_research.backends.base import (
    BackendError,
    Passage,
    StoredDocument,
    UnknownDocumentError,
    parse_search_payload,
    validate_search_args,
)
from agentic_research.backends.index_pin import (
    INDEX_FILES,
    INDEX_FINGERPRINT_SCHEME,
    index_fingerprint,
)

__all__ = [
    "ENGINE_DISTRIBUTION",
    "INDEX_FILES",
    "INDEX_FINGERPRINT_SCHEME",
    "REQUIRED_INDEX_FORMAT",
    "RagEngineBackend",
    "RetrievalMode",
    "index_fingerprint",
    "installed_engine",
    "installed_engine_commit",
]

#: CitationNeeded index format with corpus-scoped doc ids and ``documents.jsonl``.
REQUIRED_INDEX_FORMAT: Final = 2

RetrievalMode = Literal["lexical", "hybrid"]
_MODES: Final = ("lexical", "hybrid")

_MANIFEST: Final = INDEX_FILES[0]

#: The distribution that provides ``rag_engine`` (``pyproject.toml`` dependency).
ENGINE_DISTRIBUTION: Final = "production-rag-engine"

_GIT_COMMIT: Final = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")

#: Longest ``url`` recorded from ``direct_url.json`` (longer ones count as unknown).
MAX_ENGINE_URL_CHARS: Final = 500

EngineUnknownReason = Literal[
    "no_distribution",
    "shadowed_install",
    "no_direct_url",
    "dir_info",
    "archive_info",
    "not_git",
    "malformed_record",
    "invalid_commit",
    "no_url",
]
#: Every reason `installed_engine` gives for an unknown commit.
ENGINE_UNKNOWN_REASONS: Final[tuple[EngineUnknownReason, ...]] = get_args(EngineUnknownReason)


class RagEngineBackend:
    """Searches one CitationNeeded format-2 index directory."""

    def __init__(
        self, index_dir: str | Path, *, corpus_id: str, mode: RetrievalMode = "lexical"
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {_MODES}")
        path = Path(index_dir)
        before = _index_digests(path)
        try:
            dense, lexical = load_index(path)
            documents = load_documents(path)
        except (OSError, ValueError) as exc:
            raise BackendError(f"cannot load index {path}: {exc}") from exc
        if _index_digests(path) != before:
            raise BackendError(f"index {path} changed while it was loading; load it again")
        self._file_digests = before
        self._fingerprint = index_fingerprint(REQUIRED_INDEX_FORMAT, before)
        foreign = sorted({doc.corpus_id for doc in documents} - {corpus_id})
        if foreign:
            raise BackendError(
                f"index {path} holds documents from corpus {', '.join(foreign)}, "
                f"expected only {corpus_id!r}"
            )
        self._corpus_id = corpus_id
        self._chunk_count = len(lexical.bm25)
        self._mode: RetrievalMode = mode
        self._documents = {
            doc.doc_id: StoredDocument(
                doc_id=doc.doc_id, source=doc.source, content_hash=doc.content_hash, text=doc.text
            )
            for doc in documents
        }
        _check_default_tokenizer(lexical, path)
        self._retriever: Retriever = (
            lexical if mode == "lexical" else HybridRetriever([dense, lexical])
        )
        self._engine_version: str = rag_engine.__version__
        install = installed_engine()
        self._engine_commit = install.commit
        self._engine_url = install.url
        self._engine_unknown_reason = install.unknown_reason

    @property
    def corpus_id(self) -> str:
        return self._corpus_id

    @property
    def chunk_count(self) -> int:
        """Number of chunks in the loaded index."""
        return self._chunk_count

    @property
    def mode(self) -> RetrievalMode:
        return self._mode

    @property
    def index_format_version(self) -> int:
        """The loaded index's ``format_version`` (always `REQUIRED_INDEX_FORMAT`)."""
        return REQUIRED_INDEX_FORMAT

    @property
    def index_fingerprint(self) -> str:
        """`index_fingerprint` of the index as loaded (see the module docstring)."""
        return self._fingerprint

    @property
    def index_fingerprint_scheme(self) -> int:
        """The recipe behind `index_fingerprint` (`INDEX_FINGERPRINT_SCHEME`)."""
        return INDEX_FINGERPRINT_SCHEME

    @property
    def index_file_sha256(self) -> dict[str, str]:
        """The SHA-256 of each `INDEX_FILES` file as loaded (a copy).

        `index_fingerprint` is computed from exactly these, so a run that
        records them lets the M4 gate name the file two indexes differ in.
        """
        return dict(self._file_digests)

    @property
    def engine_version(self) -> str:
        """``rag_engine.__version__`` of the CitationNeeded this backend searches with."""
        return self._engine_version

    @property
    def engine_commit(self) -> str | None:
        """`installed_engine_commit` when the backend was built (``None``: unknown)."""
        return self._engine_commit

    @property
    def engine_url(self) -> str | None:
        """The ``url`` of the git install the commit came from (``None``: unknown commit)."""
        return self._engine_url

    @property
    def engine_unknown_reason(self) -> EngineUnknownReason | None:
        """Why `engine_commit` is unknown (``None`` when it is known)."""
        return self._engine_unknown_reason

    def search(self, query: str, k: int, filters: Mapping[str, str] | None = None) -> list[Passage]:
        validate_search_args(query, k)
        hits = self._retriever.retrieve(query, k, dict(filters) if filters else None)
        payload: dict[str, Any] = {
            "schema_version": SEARCH_JSON_SCHEMA_VERSION,
            "query": query,
            "mode": self._mode,
            "rerank": False,
            "hits": [hit.to_dict() for hit in hits],
        }
        return parse_search_payload(payload)

    def document(self, doc_id: str) -> StoredDocument:
        try:
            return self._documents[doc_id]
        except KeyError:
            raise UnknownDocumentError(doc_id) from None


@dataclass(frozen=True)
class EngineInstall:
    """Where the imported ``rag_engine`` was installed from (PEP 610 ``direct_url.json``).

    ``commit`` and ``url`` are set together for a git install whose commit is
    known; otherwise both are ``None`` and ``unknown_reason`` is one of
    `ENGINE_UNKNOWN_REASONS`, naming why.
    """

    commit: str | None
    url: str | None
    unknown_reason: EngineUnknownReason | None


def installed_engine(
    distribution: str = ENGINE_DISTRIBUTION, module_file: str | None = None
) -> EngineInstall:
    """The git commit and URL the imported ``rag_engine`` was installed from.

    Read from the distribution's PEP 610 ``direct_url.json``, which pip and uv
    write for a ``git+https://...@v1.0.0`` requirement (``url`` and
    ``vcs_info.commit_id``, the commit the tag resolved to). The commit is
    unknown (``commit`` and ``url`` ``None``, ``unknown_reason`` set) when:

    - ``no_distribution``: no such distribution is installed;
    - ``shadowed_install``: the distribution's ``rag_engine/__init__.py`` is
      not the module Python imported (``module_file``, default
      ``rag_engine.__file__``), e.g. a checkout on ``PYTHONPATH`` shadowing it;
    - ``no_direct_url``: no ``direct_url.json`` (installed from an index or a
      wheel);
    - ``dir_info``: a local directory or editable install (the checkout may
      be on any commit or dirty);
    - ``archive_info``: installed from an archive;
    - ``not_git``: another VCS;
    - ``malformed_record``: unreadable JSON, not an object, or no usable
      ``vcs_info``;
    - ``invalid_commit``: a ``commit_id`` that is not 40 or 64 lowercase hex;
    - ``no_url``: a known commit but no non-empty ``url``.
    """

    def unknown(reason: EngineUnknownReason) -> EngineInstall:
        return EngineInstall(commit=None, url=None, unknown_reason=reason)

    try:
        dist = metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return unknown("no_distribution")
    imported = Path(module_file if module_file is not None else rag_engine.__file__)
    if Path(str(dist.locate_file("rag_engine/__init__.py"))).resolve() != imported.resolve():
        return unknown("shadowed_install")
    raw = dist.read_text("direct_url.json")
    if raw is None:
        return unknown("no_direct_url")
    try:
        record = json.loads(raw)
    except ValueError:
        return unknown("malformed_record")
    if not isinstance(record, dict):
        return unknown("malformed_record")
    if "dir_info" in record:
        return unknown("dir_info")
    if "archive_info" in record:
        return unknown("archive_info")
    vcs = record.get("vcs_info")
    if not isinstance(vcs, dict):
        return unknown("malformed_record")
    if vcs.get("vcs") != "git":
        return unknown("not_git")
    commit = vcs.get("commit_id")
    if not isinstance(commit, str) or not _GIT_COMMIT.fullmatch(commit):
        return unknown("invalid_commit")
    url = record.get("url")
    if not isinstance(url, str) or not url.strip() or len(url) > MAX_ENGINE_URL_CHARS:
        return unknown("no_url")
    return EngineInstall(commit=commit, url=url, unknown_reason=None)


def installed_engine_commit(
    distribution: str = ENGINE_DISTRIBUTION, module_file: str | None = None
) -> str | None:
    """The git commit the imported ``rag_engine`` was installed from, or ``None``.

    `installed_engine`'s ``commit`` (``None`` when the commit is unknown, for
    any of the reasons listed there).
    """
    return installed_engine(distribution, module_file).commit


def _check_default_tokenizer(lexical: LexicalRetriever, path: Path) -> None:
    """Refuse an index whose BM25 retriever does not use CitationNeeded's default tokenizer.

    The tokenizer is not stored in the index, so the index fingerprint cannot
    tell a custom one apart; only the code can (Bogart's M4 rules, 2026-12-07).
    """
    if lexical.bm25._tokenize is not bm25_tokenize:
        raise BackendError(
            f"index {path}: the lexical retriever does not use CitationNeeded's default "
            "BM25 tokenizer (rag_engine.retrieval.bm25.tokenize); a custom tokenizer is "
            "not pinned by the index, so RabbitHole refuses the index"
        )


def _index_digests(path: Path) -> dict[str, str]:
    """The SHA-256 hex digest of every `INDEX_FILES` file of a format-2 index.

    Refuses anything but a format-2 index before handing it to CitationNeeded,
    and an index missing any of the files. Files are hashed in streaming
    fashion, so a large ``dense/vectors.npy`` is never held twice.
    """
    manifest_path = path / _MANIFEST
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        raise BackendError(f"not a CitationNeeded index directory: {path}") from None
    except (OSError, ValueError) as exc:
        raise BackendError(f"cannot read {manifest_path}: {exc}") from exc
    version = manifest.get("format_version") if isinstance(manifest, dict) else None
    if isinstance(version, bool) or version != REQUIRED_INDEX_FORMAT:
        raise BackendError(
            f"index {path} has format_version {version!r}; RabbitHole needs format "
            f"{REQUIRED_INDEX_FORMAT} (rebuild it with CitationNeeded v1.0.0 `rag-engine index`)"
        )
    digests = {_MANIFEST: hashlib.sha256(raw).hexdigest()}
    for name in INDEX_FILES[1:]:
        try:
            with (path / name).open("rb") as handle:
                digests[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise BackendError(f"cannot load index {path}: {exc}") from exc
    return digests
