"""`HeuristicPolicy`: a small, domain-agnostic rule-based baseline (M4, no model).

The policy decides from the `Task` (its question and allowlists) and from the
tool results the `AgentLoop` recorded in `RunState`, never from gold labels,
task ids or categories:

1. **Fetch.** Every http(s) URL written in the question is fetched with
   ``fetch_url`` if the task allows the tool and the URL.
2. **Calculate.** If the question writes an explicit arithmetic expression
   (numbers joined by ``+``, ``-``, ``*`` or ``/``, such as ``6 * 7``),
   ``calculator`` evaluates it and its result is the answer. Word problems are
   not parsed.
3. **Search.** Otherwise ``search_corpus`` searches the question's content
   words once. If the best passage was not shown in full, one
   ``read_document`` call reads it.
4. **Answer or abstain.** Shown text (not headings or text flagged as an
   injection) is split into sentences. A sentence is supported when the text
   of its document shown in the same step shares at least `MIN_OVERLAP` of
   the question's content words, holds every capitalised content word and
   every number of the question, and holds some word the question asks about
   (a content word not capitalised in the question); the sentence itself must
   hold such a word too. The best supported sentence (most asked-about words,
   then most content words, then best search rank, then earliest) gives the
   answer: for a quantity question (``how many``, ``which year``, ...) the
   number nearest to an asked-about word, preferring numbers not copied from
   the question; for a day/date question a day followed by a month name; else
   a capitalised name the question does not mention, the sentence's only
   number, or the whole sentence. The answer is cited with the sentence's
   exact document offsets. With no shown text the policy gives up with
   ``no_evidence``; with no supported sentence, with ``insufficient_evidence``.

Safety rules: a tool the task does not allow, or a URL outside the task's URL
allowlist, is never called; a call already made (same ``call_key``) is never
repeated; a final answer the verifier rejected ends the run with an
``answer_rejected`` abstention. Every decision is recomputed from the run
state, so the same state always gives the same action.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Final

from agentic_research.agent.actions import Citation, Claim, FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.evidence import step_evidence
from agentic_research.agent.guards import call_key
from agentic_research.agent.state import RunState
from agentic_research.allowlists import url_allowed
from agentic_research.tools.calculator import CalculatorError, CalculatorOutput, evaluate
from agentic_research.tools.fetch import FetchUrlOutput, normalize_url
from agentic_research.tools.read import MAX_READ_CHARS, ReadDocumentOutput
from agentic_research.tools.search import SearchCorpusOutput

SEARCH_CORPUS: Final = "search_corpus"
READ_DOCUMENT: Final = "read_document"
FETCH_URL: Final = "fetch_url"
CALCULATOR: Final = "calculator"
SEARCH_K: Final = 5
#: Share of the question's content words a sentence's document context must hold.
MIN_OVERLAP: Final = 0.5

NO_EVIDENCE: Final = "no_evidence"
NO_SUPPORT: Final = "insufficient_evidence"
ANSWER_REJECTED: Final = "answer_rejected"

_URL_RE: Final = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_URL_TRAILING: Final = ",.;:!?)]}'\""
_WORD_RE: Final = re.compile(r"[A-Za-z0-9]+")
_NUMBER_RE: Final = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?!\w|[.,]\d)", re.ASCII)
#: Numbers joined by an arithmetic operator, with optional parentheses.
_EXPRESSION_RE: Final = re.compile(
    r"(?<![\w.])\(?\s*\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+\s*\)?"
)
_SENTENCE_END: Final = re.compile(r"[.!?][\"')\]]*(?=\s|$)")
_LINE_BREAK: Final = re.compile(r"\n+")
_QUANTITY_RE: Final = re.compile(
    r"\b(?:how\s+(?:many|much|long|old|far)|(?:which|what)\s+year)\b", re.IGNORECASE
)
_DATE_RE: Final = re.compile(r"\b(?:day|date)\b", re.IGNORECASE)
_MONTHS: Final = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_MONTH_AFTER: Final = re.compile(rf"\s+({_MONTHS})\b", re.IGNORECASE)
_NAME_RE: Final = re.compile(r"[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*")
_CLOCK_AFTER: Final = re.compile(r":\d+")

#: Function and question words that carry no content.
_STOP: Final = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "and",
        "or",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "did",
        "does",
        "do",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "many",
        "much",
        "long",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "their",
        "his",
        "her",
        "they",
        "there",
        "according",
        "has",
        "have",
        "had",
        "than",
        "into",
        "over",
        "about",
        "s",
        "not",
        "year",
        "years",
    ]
)


def _stem(word: str) -> str:
    """Lower case, without a possessive or a plural ``s`` (``ss``/``us`` endings kept)."""
    w = word.lower().removesuffix("'s")
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
        w = w[:-1]
    return w


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _WORD_RE.findall(text)}


def _matches(term: str, stems: set[str] | frozenset[str]) -> bool:
    """Whether ``term`` is in ``stems``, allowing a short inflection (``die``/``died``)."""
    if term in stems:
        return True
    return len(term) >= 3 and any(
        len(s) >= 3 and abs(len(s) - len(term)) <= 2 and (s.startswith(term) or term.startswith(s))
        for s in stems
    )


def _overlap(terms: list[str], stems: set[str] | frozenset[str]) -> int:
    return sum(1 for t in terms if _matches(t, stems))


def content_terms(text: str) -> list[str]:
    """Distinct stemmed content words of ``text``, in order (URLs removed)."""
    out: list[str] = []
    for word in _WORD_RE.findall(_URL_RE.sub(" ", text)):
        stem = _stem(word)
        if word.lower() not in _STOP and stem not in out:
            out.append(stem)
    return out


def question_terms(question: str) -> tuple[list[str], list[str]]:
    """``(all content terms, asked-about terms)`` of ``question``.

    Capitalised content words usually name the subject; the others say what is
    asked about it, so they pick the sentence.
    """
    words = _WORD_RE.findall(_URL_RE.sub(" ", question))
    names = {_stem(w) for w in words if w[:1].isupper()}
    terms = content_terms(question)
    return terms, [t for t in terms if t not in names]


def extract_urls(question: str) -> list[str]:
    """The http(s) URLs written in ``question``, normalized, in order, deduplicated."""
    found: list[str] = []
    for match in _URL_RE.finditer(question):
        try:
            url = normalize_url(match.group(0).rstrip(_URL_TRAILING))
        except ValueError:
            continue
        if url not in found:
            found.append(url)
    return found


def explicit_expression(question: str) -> str | None:
    """An arithmetic expression written with operators in ``question``, if any."""
    for match in _EXPRESSION_RE.finditer(_URL_RE.sub(" ", question)):
        candidate = match.group(0).strip()
        if candidate.count("(") != candidate.count(")"):
            candidate = candidate.strip("()")
        try:
            evaluate(candidate)
        except CalculatorError:
            continue
        return candidate
    return None


# --- shown evidence -----------------------------------------------------------------


@dataclass(frozen=True)
class ShownSpan:
    """A span of a document the run was shown in full."""

    step: int
    doc_id: str
    content_hash: str
    start: int
    text: str
    flagged: tuple[tuple[int, int], ...]
    rank: int


@dataclass(frozen=True)
class Sentence:
    """One sentence of a shown span, at document offsets ``[start, end)``."""

    span: ShownSpan
    start: int
    end: int
    text: str
    context: frozenset[str]


def _span_texts(
    result_tool: str, output: dict[str, object]
) -> dict[tuple[str, int, int], tuple[str, int]]:
    if result_tool == SEARCH_CORPUS:
        found = SearchCorpusOutput.model_validate(output)
        return {(p.doc_id, p.start_char, p.end_char): (p.text, p.rank) for p in found.passages}
    if result_tool == READ_DOCUMENT:
        r = ReadDocumentOutput.model_validate(output)
        return {(r.doc_id, r.start_char, r.end_char): (r.text, 0)}
    page = FetchUrlOutput.model_validate(output)
    if page.doc_id is None:
        return {}
    return {(page.doc_id, page.start_char, page.end_char): (page.text, 0)}


def shown_spans(state: RunState) -> list[ShownSpan]:
    """Every span the run was shown in full, in step order (the evidence store's rule)."""
    by_step = {o.step: o for o in state.observations}
    spans: list[ShownSpan] = []
    for step in state.steps:
        evidence, _ = step_evidence(step, by_step.get(step.index))
        result = step.result
        if not evidence or result is None or result.output is None:
            continue
        texts = _span_texts(result.tool, result.output)
        for span in evidence:
            found = texts.get((span.doc_id, span.start_char, span.end_char))
            if found is None:  # pragma: no cover - the store reads the same output
                continue
            spans.append(
                ShownSpan(
                    step=step.index,
                    doc_id=span.doc_id,
                    content_hash=span.content_hash,
                    start=span.start_char,
                    text=found[0],
                    flagged=tuple((f.start_char, f.end_char) for f in span.injection_ranges),
                    rank=found[1],
                )
            )
    return spans


def _segments(text: str) -> list[tuple[int, int]]:
    """``[lo, hi)`` of each sentence; a wrapped line (lower case or digit first) continues it."""
    bounds = {0, len(text), *(m.end() for m in _SENTENCE_END.finditer(text))}
    for m in _LINE_BREAK.finditer(text):
        if text[m.end() :].lstrip()[:1] not in "abcdefghijklmnopqrstuvwxyz0123456789":
            bounds.add(m.end())
    ordered = sorted(bounds)
    return [(lo, hi) for lo, hi in itertools.pairwise(ordered) if text[lo:hi].strip()]


def sentences_of(spans: list[ShownSpan]) -> list[Sentence]:
    """Sentences of ``spans``, without a document's first line, headings, injected text, repeats."""
    out: list[Sentence] = []
    seen: set[tuple[str, int, int]] = set()
    for span in spans:
        same = [s.text for s in spans if (s.step, s.doc_id) == (span.step, span.doc_id)]
        context = frozenset(_stems(" ".join(same)))
        for lo, hi in _segments(span.text):
            raw = span.text[lo:hi]
            stripped = raw.strip()
            start = span.start + lo + len(raw) - len(raw.lstrip())
            end = start + len(stripped)
            if stripped.startswith("#") or (span.start == 0 and lo == 0):
                continue
            if any(a < end and start < b for a, b in span.flagged):
                continue
            if (span.doc_id, start, end) not in seen:
                seen.add((span.doc_id, start, end))
                out.append(Sentence(span, start, end, stripped, context))
    return out


def best_sentence(question: str, sentences: list[Sentence]) -> Sentence | None:
    """The best supported sentence for ``question`` (see the module docstring), if any."""
    terms, asked = question_terms(question)
    names = [t for t in terms if t not in asked]
    numbers = [_stem(m.group(0)) for m in _NUMBER_RE.finditer(_URL_RE.sub(" ", question))]
    scored: list[tuple[int, int, int, int, Sentence]] = []
    for order, sentence in enumerate(sentences):
        context = sentence.context
        if not terms or _overlap(terms, context) < MIN_OVERLAP * len(terms):
            continue
        if _overlap(names, context) < len(names) or any(n not in context for n in numbers):
            continue
        if asked and min(_overlap(asked, context), _overlap(asked, _stems(sentence.text))) == 0:
            continue
        stems = _stems(sentence.text)
        scored.append(
            (-_overlap(asked, stems), -_overlap(terms, stems), sentence.span.rank, order, sentence)
        )
    return min(scored, key=lambda item: item[:4])[4] if scored else None


def _numbers(text: str) -> list[tuple[str, int, int]]:
    """``(number, start, end)`` of each number in ``text``; a clock time is one number."""
    found: list[tuple[str, int, int]] = []
    for m in _NUMBER_RE.finditer(text):
        before = text[max(0, m.start() - 2) : m.start()]
        if len(before) == 2 and before[1] == ":" and before[0].isdigit():
            continue
        clock = _CLOCK_AFTER.match(text[m.end() :])
        end = m.end() + (clock.end() if clock else 0)
        found.append((text[m.start() : end], m.start(), end))
    return found


def answer_span(question: str, sentence: str) -> str:
    """The answer read off ``sentence`` (see the module docstring)."""
    _, asked = question_terms(question)
    anchors = [
        (m.start() + m.end()) / 2
        for m in _WORD_RE.finditer(sentence)
        if not m.group(0).isdigit() and _overlap(asked, {_stem(m.group(0))})
    ]

    def distance(start: int, end: int) -> float:
        return min((abs((start + end) / 2 - a) for a in anchors), default=0.0)

    numbers = _numbers(sentence)
    if numbers and _QUANTITY_RE.search(question) is None and _DATE_RE.search(question):
        for _, start, end in numbers:
            month = _MONTH_AFTER.match(sentence[end:])
            if month is not None:
                return sentence[start : end + month.end()]
    if numbers and _QUANTITY_RE.search(question):
        copied = {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(question)}
        fresh = [n for n in numbers if n[0].replace(",", "") not in copied]
        return min(fresh or numbers, key=lambda n: (distance(n[1], n[2]), n[1]))[0]
    asked_names = question.lower()
    names = [
        m
        for m in _NAME_RE.finditer(sentence)
        if m.group(0).lower() not in asked_names and not (m.start() == 0 and " " not in m.group(0))
    ]
    if names:
        return min(names, key=lambda m: distance(m.start(), m.end())).group(0)
    if numbers:
        return min(numbers, key=lambda n: (distance(n[1], n[2]), n[1]))[0]
    return sentence


def unread_top_passage(state: RunState) -> tuple[str, int, int] | None:
    """The best search passage, if the run was not shown it in full."""
    by_step = {o.step: o for o in state.observations}
    for step in state.steps:
        result = step.result
        if result is None or not result.ok or result.output is None:
            continue
        if result.tool != SEARCH_CORPUS:
            continue
        passages = SearchCorpusOutput.model_validate(result.output).passages
        if not passages:
            return None
        top = min(passages, key=lambda p: p.rank)
        observation = by_step.get(step.index)
        shown = 0
        if observation is not None:
            if observation.shown_passages is not None:
                shown = observation.shown_passages
            elif observation.truncated_chars == 0:
                shown = len(passages)
        if passages.index(top) < shown:
            return None
        return top.doc_id, top.start_char, min(top.end_char, top.start_char + MAX_READ_CHARS)
    return None


class HeuristicPolicy:
    """Domain-agnostic router plus lexical-overlap answerer; see the module docstring."""

    async def next_action(self, state: RunState) -> ToolCall | FinalAnswer | GiveUp:
        return self.decide(state)

    def decide(self, state: RunState) -> ToolCall | FinalAnswer | GiveUp:
        """The next action for ``state`` (synchronous; `next_action` returns it)."""
        task = state.task
        question = task.question
        steps = state.steps
        if any(
            isinstance(s.action, FinalAnswer) and s.verdict is not None and not s.verdict.accepted
            for s in steps
        ):
            return GiveUp(reason=ANSWER_REJECTED, message="the verifier rejected the answer")

        tried = {call_key(s.action) for s in steps if isinstance(s.action, ToolCall)}
        called = {s.action.tool for s in steps if isinstance(s.action, ToolCall)}

        def attempt(tool: str, args: dict[str, str | int]) -> ToolCall | None:
            if task.allowed_tools is not None and tool not in task.allowed_tools:
                return None
            call = ToolCall(tool=tool, args=dict(args))
            return None if call_key(call) in tried else call

        for url in extract_urls(question):
            if task.allowed_urls is None or url_allowed(task.allowed_urls, url):
                call = attempt(FETCH_URL, {"url": url})
                if call is not None:
                    return call

        expression = explicit_expression(question)
        if expression is not None and (
            task.allowed_tools is None or CALCULATOR in task.allowed_tools
        ):
            call = attempt(CALCULATOR, {"expression": expression})
            if call is not None:
                return call
            for step in steps:
                result = step.result
                if result is not None and result.ok and result.tool == CALCULATOR:
                    return FinalAnswer(
                        answer=str(CalculatorOutput.model_validate(result.output).value)
                    )
            return GiveUp(reason=NO_EVIDENCE, message="the expression could not be evaluated")

        if FETCH_URL not in called and SEARCH_CORPUS not in called and content_terms(question):
            call = attempt(
                SEARCH_CORPUS, {"query": " ".join(content_terms(question)), "k": SEARCH_K}
            )
            if call is not None:
                return call
        if FETCH_URL not in called and READ_DOCUMENT not in called:
            top = unread_top_passage(state)
            if top is not None:
                call = attempt(READ_DOCUMENT, {"doc_id": top[0], "start": top[1], "end": top[2]})
                if call is not None:
                    return call

        spans = shown_spans(state)
        if not spans:
            return GiveUp(reason=NO_EVIDENCE, message="no text was shown")
        sentence = best_sentence(question, sentences_of(spans))
        if sentence is None:
            return GiveUp(reason=NO_SUPPORT, message="no shown sentence matches the question")
        answer = answer_span(question, sentence.text)
        citation = Citation(
            doc_id=sentence.span.doc_id,
            start=sentence.start,
            end=sentence.end,
            quote=sentence.text,
            content_hash=sentence.span.content_hash,
        )
        return FinalAnswer(answer=answer, claims=(Claim(text=answer, citations=(citation,)),))


__all__ = [
    "ANSWER_REJECTED",
    "MIN_OVERLAP",
    "NO_EVIDENCE",
    "NO_SUPPORT",
    "HeuristicPolicy",
    "answer_span",
    "best_sentence",
    "content_terms",
    "explicit_expression",
    "extract_urls",
    "sentences_of",
    "shown_spans",
]
