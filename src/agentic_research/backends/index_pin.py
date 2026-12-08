"""How RabbitHole fingerprints a CitationNeeded format-2 index (no CitationNeeded import).

`index_fingerprint` is a SHA-256 over the index's format version and the
SHA-256 of the exact bytes of every file CitationNeeded ``v1.0.0`` reads from
a format-2 index (`INDEX_FILES`). `INDEX_FINGERPRINT_SCHEME` numbers this
recipe, so a trace can say which one produced its fingerprint:

* scheme 1 (never recorded as a number): ``index.json`` and
  ``documents.jsonl`` only, in traces written 2026-12-05 to 2026-12-06. It did
  not pin chunks, vectors or BM25 statistics.
* scheme 2 (since e59f1ab): all seven `INDEX_FILES`.

This module only hashes digests; `agentic_research.backends.rag_engine`
reads the files. It lives apart so the trace schema and the M4 gate can
check a recorded fingerprint against its per-file digests without loading
CitationNeeded.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Final

__all__ = ["INDEX_FILES", "INDEX_FINGERPRINT_SCHEME", "index_fingerprint"]

#: The `index_fingerprint` recipe this code computes (see the module docstring).
INDEX_FINGERPRINT_SCHEME: Final = 2

#: Every file CitationNeeded ``v1.0.0`` reads from a format-2 index directory
#: (``load_index`` and ``load_documents``), as POSIX paths relative to it.
INDEX_FILES: Final = (
    "index.json",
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
