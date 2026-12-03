"""Fixture pages as corpus documents (ADR-0007 amendment, 2026-12-03).

A fixture page whose ``pages.json`` entry names a ``doc`` (``pages/<slug>.txt``)
is also a corpus document, so a run can cite what ``fetch_url`` showed it:

* **Build** (`build_page_documents`, ``arp pages build``): each page's
  `html_to_text` output is written to ``<corpus>/<doc>``, and the corpus is
  then indexed with CitationNeeded like any other fixture (its ``doc_id`` is
  ``sha256("<corpus_id>:pages/<slug>.txt")[:16]``). The build fails when the
  manifest is incomplete: a page without a ``doc``, or a ``pages/*`` file
  in the corpus that no page names (an orphan). ``check=True`` writes
  nothing and reports the documents that are missing or out of date.
* **Bind** (`bind_page_documents`, at ``arp run --pages DIR --index DIR``):
  each page's document is looked up in the index and its stored text is
  compared with CitationNeeded's normalization of the page's current
  `html_to_text` output. A page whose document is missing, or whose HTML
  changed after indexing (stale document), is refused: rebuild the page
  documents and the index. `FetchUrlTool` then serves the stored text, so
  the offsets the model sees are the ones the citation verifier slices.

A manifest with no ``doc`` entries binds nothing: its pages are served from
their HTML and cannot be cited (fetch-only runs). A manifest that names a
``doc`` for some pages but not others is refused, at build and at bind.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from rag_engine.ingestion.normalize import normalize_text

from agentic_research.backends.base import (
    SearchBackend,
    StoredDocument,
    UnknownDocumentError,
    make_doc_id,
)
from agentic_research.tools.fetch import FixturePage, html_to_text

__all__ = [
    "PAGE_DOCS_DIR",
    "PageBuildReport",
    "bind_page_documents",
    "build_page_documents",
    "page_document_text",
]

#: Corpus folder that holds the page documents.
PAGE_DOCS_DIR: Final = "pages"


def page_document_text(html: str) -> str:
    """The text file written for a page: its `html_to_text` text and a final newline."""
    return html_to_text(html).text + "\n"


@dataclass
class PageBuildReport:
    """What `build_page_documents` wrote (or, with ``check``, would write).

    ``ok`` is False when the manifest is incomplete (``undocumented`` pages,
    ``orphans``), a page has no text (``empty``), or, in check mode, a
    document is missing or out of date (``outdated``).
    """

    written: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    outdated: list[str] = field(default_factory=list)
    undocumented: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.outdated or self.undocumented or self.orphans or self.empty)


def build_page_documents(
    pages: Sequence[FixturePage], corpus: Path, *, check: bool = False
) -> PageBuildReport:
    """Write each page's document under ``corpus`` (`page_document_text`).

    With ``check``, nothing is written: a missing or different file is
    listed in ``outdated``. An incomplete manifest (or a page with no
    text) writes nothing either.
    """
    report = PageBuildReport(
        undocumented=[page.url for page in pages if page.doc is None],
        empty=[page.url for page in pages if not html_to_text(page.html).text],
    )
    documented = [(page.doc, page.html) for page in pages if page.doc is not None]
    named = {doc for doc, _ in documented}
    folder = corpus / PAGE_DOCS_DIR
    if folder.is_dir():
        report.orphans = sorted(
            rel
            for path in folder.rglob("*")
            if path.is_file() and (rel := path.relative_to(corpus).as_posix()) not in named
        )
    if not report.ok:
        return report
    for doc, html in documented:
        path = corpus / doc
        text = page_document_text(html)
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            report.unchanged.append(doc)
        elif check:
            report.outdated.append(doc)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            report.written.append(doc)
    return report


def bind_page_documents(
    pages: Sequence[FixturePage], backend: SearchBackend
) -> Mapping[str, StoredDocument]:
    """``{normalized URL: stored document}`` for the pages, checked against ``backend``.

    Empty when no page names a ``doc``. Raises `ValueError` when only some
    pages name one, a document is not in the backend's corpus, or its stored
    text is not the normalized `html_to_text` text of the page's HTML (the
    HTML changed after the corpus was built or indexed). Other backend
    failures (`agentic_research.backends.base.BackendError`) propagate.
    """
    if all(page.doc is None for page in pages):
        return {}
    undocumented = [page.url for page in pages if page.doc is None]
    if undocumented:
        raise ValueError(f"pages without a 'doc' entry: {', '.join(undocumented)}")
    bound: dict[str, StoredDocument] = {}
    for page in pages:
        doc = page.doc or ""  # every page names one (checked above)
        doc_id = make_doc_id(backend.corpus_id, doc)
        try:
            document = backend.document(doc_id)
        except UnknownDocumentError:
            raise ValueError(
                f"{doc} (page {page.url}) is not in corpus {backend.corpus_id!r}: "
                "run `arp pages build` and rebuild the index"
            ) from None
        if document.text != normalize_text(html_to_text(page.html).text):
            raise ValueError(
                f"{doc} in the index is stale: page {page.url} changed after "
                "indexing; run `arp pages build` and rebuild the index"
            )
        bound[page.url] = document
    return bound
