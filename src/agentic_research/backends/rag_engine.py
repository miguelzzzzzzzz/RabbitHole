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
  589bc43), and the M4 gate compares it across a suite.
* Hits go through the same payload as ``rag-engine search --json`` and are read
  by `parse_search_payload`, so the adapter gates on ``schema_version``, not on
  ``rag_engine.__version__``.

``mode="lexical"`` (BM25) is the default. ``mode="hybrid"`` fuses the index's
dense and BM25 retrievers with reciprocal rank fusion; with a fastembed index
that needs fastembed and a model download (slow tests only), with a hashing
index it runs offline.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

from rag_engine.cli import SEARCH_JSON_SCHEMA_VERSION
from rag_engine.retrieval import HybridRetriever, Retriever, load_index
from rag_engine.retrieval.index_store import load_documents

from agentic_research.backends.base import (
    BackendError,
    Passage,
    StoredDocument,
    UnknownDocumentError,
    parse_search_payload,
    validate_search_args,
)

__all__ = [
    "INDEX_FILES",
    "REQUIRED_INDEX_FORMAT",
    "RagEngineBackend",
    "RetrievalMode",
    "index_fingerprint",
]

#: CitationNeeded index format with corpus-scoped doc ids and ``documents.jsonl``.
REQUIRED_INDEX_FORMAT: Final = 2

RetrievalMode = Literal["lexical", "hybrid"]
_MODES: Final = ("lexical", "hybrid")

_MANIFEST: Final = "index.json"

#: Every file CitationNeeded ``v1.0.0`` reads from a format-2 index directory
#: (``load_index`` and ``load_documents``), as POSIX paths relative to it.
INDEX_FILES: Final = (
    _MANIFEST,
    "documents.jsonl",
    "dense/manifest.json",
    "dense/chunks.jsonl",
    "dense/vectors.npy",
    "lexical/chunks.jsonl",
    "lexical/bm25.json",
)


def index_fingerprint(format_version: int, digests: Mapping[str, str]) -> str:
    """SHA-256 of the compact, key-sorted JSON object holding the format
    version and, under each `INDEX_FILES` path, the SHA-256 hex digest of that
    file's bytes (``digests``).

    ``digests`` must name exactly the `INDEX_FILES` paths (`ValueError`
    otherwise), so a fingerprint never silently covers fewer files.
    """
    if set(digests) != set(INDEX_FILES):
        missing = sorted(set(INDEX_FILES) - set(digests))
        extra = sorted(set(digests) - set(INDEX_FILES))
        raise ValueError(
            f"index_fingerprint needs every INDEX_FILES path; missing {missing}, extra {extra}"
        )
    record: dict[str, object] = {name: digests[name] for name in INDEX_FILES}
    record["format_version"] = format_version
    blob = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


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
        self._fingerprint = index_fingerprint(REQUIRED_INDEX_FORMAT, before)
        foreign = sorted({doc.corpus_id for doc in documents} - {corpus_id})
        if foreign:
            raise BackendError(
                f"index {path} holds documents from corpus {', '.join(foreign)}, "
                f"expected only {corpus_id!r}"
            )
        self._corpus_id = corpus_id
        self._mode: RetrievalMode = mode
        self._documents = {
            doc.doc_id: StoredDocument(
                doc_id=doc.doc_id, source=doc.source, content_hash=doc.content_hash, text=doc.text
            )
            for doc in documents
        }
        self._retriever: Retriever = (
            lexical if mode == "lexical" else HybridRetriever([dense, lexical])
        )

    @property
    def corpus_id(self) -> str:
        return self._corpus_id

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
