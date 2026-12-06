"""`search_corpus`: top-k passages from the run's `SearchBackend`.

The tool returns each passage with everything a citation needs (``doc_id``,
``content_hash``, offsets into the normalized stored text, ``page`` /
``page_end``, ``text``, ``score``). The backend's search is synchronous and may
be CPU-bound (BM25, an embedding for hybrid search), so it runs in a worker
thread and never blocks the event loop. A timed-out call cannot stop that
thread; it finishes in the background and its result is dropped, because the
executor has already classified the attempt as a timeout.

Every passage is checked against the backend's own stored document before the
tool returns (M3 review MINOR-5): ``backend.document(passage.doc_id)`` must
exist, have the passage's ``source`` and ``content_hash``, and hold exactly
``passage.text`` at ``[start_char, end_char)``. The citation verifier checks a
quote against that stored document, and evidence is keyed by ``(doc_id,
content_hash)``, so a backend whose hits disagree with its documents (a stale
or drifting index, a buggy new backend) would otherwise show the model one
text and let it cite another. Any mismatch fails the whole call as
``permanent/backend_inconsistent``: no passage of it is returned, so none can
become evidence. The check runs in the same worker thread as the search and
reads each distinct document once.

Failures: a whitespace-only query is ``invalid_args/blank_query``; a backend
that cannot serve the request (`BackendError`, including from the
``document`` lookup of the check) is ``permanent/backend_error``; a passage
that does not match its stored document, or names a document the backend
does not have (`UnknownDocumentError`), is ``permanent/backend_inconsistent``.
Anything else a backend raises is a bug and surfaces as the executor's
``permanent/tool_crashed``.

The arguments accept exactly what M1's schema-only probe stub accepted (same
fields, defaults and bounds; ``tests/test_research_tools.py`` checks this).
The probe keeps its own frozen copy of the stub schema so that
``probes/tool_calls.v1`` stays reproducible.
"""

from __future__ import annotations

import asyncio
from typing import Final

from pydantic import Field

from agentic_research.backends.base import (
    BackendError,
    Passage,
    SearchBackend,
    StoredDocument,
    UnknownDocumentError,
    validate_search_args,
)
from agentic_research.tools.base import (
    ErrorClass,
    RetryPolicy,
    ToolArgs,
    ToolContext,
    ToolError,
    ToolFailure,
    ToolOutput,
)

__all__ = [
    "BACKEND_INCONSISTENT",
    "MAX_SEARCH_K",
    "SEARCH_CORPUS",
    "SearchCorpusArgs",
    "SearchCorpusOutput",
    "SearchCorpusTool",
    "passage_mismatch",
]

SEARCH_CORPUS: Final = "search_corpus"
#: Upper bound on ``k`` (the probe stub's bound).
MAX_SEARCH_K: Final = 50
#: Error reason for hits that disagree with the backend's stored documents.
BACKEND_INCONSISTENT: Final = "backend_inconsistent"


class SearchCorpusArgs(ToolArgs):
    """Arguments of ``search_corpus``."""

    query: str = Field(min_length=1, description="Natural-language search query.")
    k: int = Field(default=5, ge=1, le=MAX_SEARCH_K, description="Number of passages to return.")
    filters: dict[str, str] | None = Field(
        default=None, description="Optional metadata filters (string keys and values)."
    )


class SearchCorpusOutput(ToolOutput):
    """The passages found, best first (ranks 1..n), from corpus ``corpus_id``."""

    corpus_id: str = Field(min_length=1)
    passages: list[Passage]


class SearchCorpusTool:
    """The ``search_corpus`` tool over one `SearchBackend`."""

    name = SEARCH_CORPUS
    description = (
        "Search the research corpus for relevant passages. Returns up to k passages, "
        "best first, each with doc_id, content_hash, start_char/end_char offsets into "
        "the stored document text, and the passage text. Filters are exact matches on "
        "doc_id or source."
    )
    args_model: type[ToolArgs] = SearchCorpusArgs
    output_model: type[ToolOutput] = SearchCorpusOutput
    retry = RetryPolicy.no_retry()  # a local index fails the same way twice
    idempotent = True  # read-only

    def __init__(self, backend: SearchBackend, *, timeout_s: float = 30.0) -> None:
        self._backend = backend
        self.timeout_s = timeout_s

    async def run(self, args: SearchCorpusArgs, ctx: ToolContext) -> SearchCorpusOutput:
        try:
            validate_search_args(args.query, args.k)
        except ValueError as exc:
            raise ToolFailure(
                ToolError(
                    error_class=ErrorClass.INVALID_ARGS, reason="blank_query", message=str(exc)
                )
            ) from None
        try:
            passages = await asyncio.to_thread(self._search_checked, args)
        except BackendError as exc:
            raise ToolFailure(
                ToolError(
                    error_class=ErrorClass.PERMANENT, reason="backend_error", message=str(exc)
                )
            ) from None
        except _InconsistentHitError as exc:
            raise ToolFailure(
                ToolError(
                    error_class=ErrorClass.PERMANENT,
                    reason=BACKEND_INCONSISTENT,
                    message=str(exc),
                )
            ) from None
        return SearchCorpusOutput(corpus_id=self._backend.corpus_id, passages=passages)

    def _search_checked(self, args: SearchCorpusArgs) -> list[Passage]:
        """The backend's hits, each checked against its stored document (worker thread)."""
        passages = self._backend.search(args.query, args.k, args.filters)
        documents: dict[str, StoredDocument] = {}
        for passage in passages:
            document = documents.get(passage.doc_id)
            if document is None:
                try:
                    document = self._backend.document(passage.doc_id)
                except UnknownDocumentError:
                    raise _InconsistentHitError(
                        passage, "the backend has no document with this doc_id"
                    ) from None
                documents[passage.doc_id] = document
            problem = passage_mismatch(passage, document)
            if problem is not None:
                raise _InconsistentHitError(passage, problem)
        return passages


def passage_mismatch(passage: Passage, document: StoredDocument) -> str | None:
    """Why ``passage`` disagrees with ``document`` (its stored document), or ``None``.

    Checks, in order: the document is the one the passage names (``doc_id``),
    the same ``source`` and version (``content_hash``), and its text at the
    passage's offsets is exactly ``passage.text`` (offsets past the end of the
    text fail this too, since `Passage` pins ``len(text)`` to the offsets).
    """
    if document.doc_id != passage.doc_id:
        return f"document lookup returned doc_id {document.doc_id!r}"
    if document.source != passage.source:
        return f"source {passage.source!r} differs from the stored {document.source!r}"
    if document.content_hash != passage.content_hash:
        return "content_hash differs from the stored document's"
    if document.text[passage.start_char : passage.end_char] != passage.text:
        return (
            f"text differs from the stored document at [{passage.start_char}, "
            f"{passage.end_char}) (document length {len(document.text)})"
        )
    return None


class _InconsistentHitError(Exception):
    """A search hit that does not match the backend's stored document."""

    def __init__(self, passage: Passage, problem: str) -> None:
        super().__init__(
            f"search hit rank {passage.rank} (doc_id {passage.doc_id!r}) does not match "
            f"the backend's stored document: {problem}; no passages returned"
        )
