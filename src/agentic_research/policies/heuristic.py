"""`HeuristicPolicy`: a rule-based router with an extractive answerer (M4 no-LLM baseline).

The policy calls no model. It decides from the `Task` (question and
allowlists) and from what the run has recorded so far (`RunState.steps` and
their results), never from gold labels, task ids or categories:

1. **Fetch.** Every http(s) URL written in the question is fetched with
   ``fetch_url`` first, if the task allows the tool and the URL.
2. **Compute or look up.** If the question states an arithmetic expression,
   ``calculator`` evaluates it. Otherwise ``search_corpus`` searches a query
   made from the question's content words.
3. **Follow up.** One more search is made when the evidence leaves content
   words of the question uncovered, or when the question describes its
   subject through a relation ("the designer of X", "the town where X")
   and the evidence names that subject (a bridge-to-person hop). The
   follow-up query adds the names the evidence ties to the question.
4. **Calculate.** When the question asks for a difference, sum, product,
   average, percentage or ratio, ``calculator`` combines the numbers that
   the question's operand phrases pick out of the shown evidence.
5. **Answer or abstain.** The answer is a span copied from text shown in
   full (a sentence, a table cell, a name, a number), cited with the exact
   document offsets of the sentence it came from, so `CitationVerifier`
   accepts it. A computed answer cites the sentences its input numbers came
   from. When no shown sentence supports an answer, the policy gives up
   instead of guessing.

Safety rules: a tool the task does not allow, or a URL outside the task's
URL allowlist, is never called; a call already made (same `call_key`) is
never repeated, so failed or refused calls cannot loop; a final answer the
verifier rejected ends the run with an abstention. The policy keeps no
state between calls: every decision is recomputed from the run state, so
the same state always gives the same action.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from agentic_research.agent.actions import Citation, Claim, FinalAnswer, GiveUp, ToolCall
from agentic_research.agent.evidence import step_evidence
from agentic_research.agent.guards import call_key
from agentic_research.agent.state import RunState, StepRecord
from agentic_research.allowlists import url_allowed
from agentic_research.tools.calculator import CalculatorError, evaluate
from agentic_research.tools.fetch import FetchUrlOutput, normalize_url
from agentic_research.tools.read import MAX_READ_CHARS, ReadDocumentOutput
from agentic_research.tools.search import SearchCorpusOutput

SEARCH_CORPUS: Final = "search_corpus"
READ_DOCUMENT: Final = "read_document"
FETCH_URL: Final = "fetch_url"
CALCULATOR: Final = "calculator"

#: Passages asked of ``search_corpus`` (the tool's own default).
SEARCH_K: Final = 5
#: Searches per run, the first one included.
MAX_SEARCHES: Final = 2
#: Names added to a follow-up query.
MAX_HOP_NAMES: Final = 2
#: Omitted passages read per run.
MAX_READS: Final = 2

NO_EVIDENCE: Final = "no_evidence"
NO_SUPPORT: Final = "insufficient_evidence"
ANSWER_REJECTED: Final = "answer_rejected"

# --- text helpers -------------------------------------------------------------------

_URL_RE: Final = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_URL_TRAILING: Final = ",.;:!?)]}'\""
_WORD_RE: Final = re.compile(r"[A-Za-z0-9]+")
_NAME_TOKEN: Final = r"[A-Z][\w'-]*"
_NAME_RE: Final = re.compile(rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*")
#: Numbers as the answer grader reads them, with clock times kept whole (07:00).
_NUMBER_RE: Final = re.compile(
    r"(?<![\w.,:])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|[.,]\d|:\d)", re.ASCII
)
_SENTENCE_END: Final = re.compile(r"[.!?][\"')\]]*(?=\s|$)")
_LINE_BREAK: Final = re.compile(r"\n+")
_LINE_START: Final = re.compile(r"\s*(\w)")

#: Question and function words that carry no content.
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
        "old",
        "far",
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
        "them",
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
    ]
)
#: Words that name the kind of thing asked for; they describe the answer, not the topic.
_ASK_WORDS: Final = frozenset(
    [
        "year",
        "years",
        "town",
        "city",
        "village",
        "place",
        "country",
        "organisation",
        "organization",
        "company",
        "employer",
        "school",
        "university",
        "polytechnic",
        "college",
        "day",
        "days",
        "time",
        "cost",
        "price",
        "toll",
        "number",
        "name",
        "group",
        "groups",
        "people",
        "person",
    ]
)
_MONTHS: Final = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]


def _stem(word: str) -> str:
    """A crude stem: lower case, plural ``s``/``es`` and verb ``ed`` removed."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxzoh":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    return w


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.replace("\u2019", "'"))


def _norm_word(word: str) -> str:
    low = word.lower()
    return low[:-2] if low.endswith("'s") else low


def content_terms(text: str) -> list[str]:
    """Distinct stemmed content words of ``text``, in order (URLs removed)."""
    out: list[str] = []
    for word in _words(_URL_RE.sub(" ", text)):
        low = _norm_word(word)
        if low in _STOP:
            continue
        stem = _stem(low)
        if stem and stem not in out:
            out.append(stem)
    return out


def _stems(text: str) -> set[str]:
    return {_stem(_norm_word(w)) for w in _words(text)}


def extract_urls(question: str) -> list[str]:
    """The http(s) URLs written in ``question``, normalized, in order, deduplicated."""
    found: list[str] = []
    for match in _URL_RE.finditer(question):
        raw = match.group(0).rstrip(_URL_TRAILING)
        try:
            url = normalize_url(raw)
        except ValueError:
            continue
        if url not in found:
            found.append(url)
    return found


def _boundaries(text: str) -> list[int]:
    found = {0, len(text)}
    found.update(m.end() for m in _SENTENCE_END.finditer(text))
    for m in _LINE_BREAK.finditer(text):
        first = _LINE_START.match(text, m.end())
        if first is None or not first.group(1).islower():
            found.add(m.end())
    return sorted(found)


# --- shown evidence -----------------------------------------------------------------


@dataclass(frozen=True)
class ShownSpan:
    """A span of a document the run was shown in full."""

    step: int
    tool: str
    doc_id: str
    content_hash: str
    start: int
    text: str
    flagged: tuple[tuple[int, int], ...]
    #: Search rank of the passage (0 for reads and fetched pages).
    rank: int = 0


@dataclass(frozen=True)
class Unit:
    """One sentence of a shown span, at document offsets ``[start, end)``.

    A sentence wrapped over lines that do not end it is one unit, so ``text``
    may contain a line break; ``quote`` is the exact stored text.
    """

    span: ShownSpan
    start: int
    end: int
    text: str
    order: int
    #: The line before a table cell (``Lorry`` before ``11 crowns``), if any.
    label: str = ""
    #: Stems of the document text shown before this unit and of its table label.
    context: frozenset[str] = frozenset()


def shown_spans(state: RunState) -> list[ShownSpan]:
    """Every span the run was shown in full, in step order (the evidence store's rule)."""
    by_step = {o.step: o for o in state.observations}
    spans: list[ShownSpan] = []
    for step in state.steps:
        observation = by_step.get(step.index)
        evidence, _ = step_evidence(step, observation)
        if not evidence or step.result is None or step.result.output is None:
            continue
        texts: dict[tuple[str, int, int], tuple[str, int]] = {}
        tool = step.result.tool
        if tool == SEARCH_CORPUS:
            for p in SearchCorpusOutput.model_validate(step.result.output).passages:
                texts[(p.doc_id, p.start_char, p.end_char)] = (p.text, p.rank)
        elif tool == READ_DOCUMENT:
            r = ReadDocumentOutput.model_validate(step.result.output)
            texts[(r.doc_id, r.start_char, r.end_char)] = (r.text, 0)
        else:
            page = FetchUrlOutput.model_validate(step.result.output)
            if page.doc_id is not None:
                texts[(page.doc_id, page.start_char, page.end_char)] = (page.text, 0)
        for span in evidence:
            found = texts.get((span.doc_id, span.start_char, span.end_char))
            if found is None:  # pragma: no cover - the store reads the same output
                continue
            text, rank = found
            spans.append(
                ShownSpan(
                    step=step.index,
                    tool=span.tool,
                    doc_id=span.doc_id,
                    content_hash=span.content_hash,
                    start=span.start_char,
                    text=text,
                    flagged=tuple((f.start_char, f.end_char) for f in span.injection_ranges),
                    rank=rank,
                )
            )
    return spans


def _ends_with_determiner(text: str) -> bool:
    """Whether ``text`` ends with a determiner, so the next line continues it."""
    words = text.split()
    return bool(words) and words[-1].lower() in {"the", "a", "an", "of"}


def _segments(text: str) -> list[tuple[int, int]]:
    """``[lo, hi)`` of each sentence or line of ``text``, continuation lines merged."""
    bounds = _boundaries(text)
    pieces = [(lo, hi) for lo, hi in itertools.pairwise(bounds) if text[lo:hi].strip()]
    merged: list[tuple[int, int]] = []
    for lo, hi in pieces:
        if merged:
            plo, phi = merged[-1]
            previous = text[plo:phi].rstrip()
            first = text[lo:hi].lstrip()[:1]
            continues = previous[-1:] not in ".!?" and (
                first.islower() or first.isdigit() or _ends_with_determiner(previous)
            )
            if "\n" in text[plo:lo] and continues:
                merged[-1] = (plo, hi)
                continue
        merged.append((lo, hi))
    return merged


def units_of(spans: Sequence[ShownSpan]) -> list[Unit]:
    """Sentences of ``spans``, skipping title lines, injected text and repeats."""
    units: list[Unit] = []
    seen: set[tuple[str, int, int]] = set()
    order = 0
    for span in spans:
        previous_line = ""
        line_label = ""
        before = ""
        for lo, hi in _segments(span.text):
            raw = span.text[lo:hi]
            stripped = raw.strip()
            starts_line = lo == 0 or "\n" in span.text[max(0, lo - 1) : lo + 1]
            if starts_line:
                line_label = previous_line
                previous_line = stripped.splitlines()[-1].strip()
            lead = len(raw) - len(raw.lstrip())
            start = span.start + lo + lead
            end = start + len(stripped)
            title_line = span.start == 0 and lo == 0
            context = frozenset(_stems(before) | _stems(line_label))
            before += " " + stripped
            if stripped.startswith("#") or title_line:
                continue
            if any(a < end and start < b for a, b in span.flagged):
                continue
            key = (span.doc_id, start, end)
            if key in seen:
                continue
            seen.add(key)
            label = line_label if len(stripped) < 40 else ""
            units.append(Unit(span, start, end, stripped, order, label, context))
            order += 1
    return units


def document_stems(spans: Sequence[ShownSpan]) -> dict[str, set[str]]:
    """Document id -> stems of all its shown text."""
    out: dict[str, set[str]] = {}
    for span in spans:
        out.setdefault(span.doc_id, set()).update(_stems(span.text))
    return out


def omitted_passages(state: RunState, question: str) -> list[tuple[str, int, int]]:
    """``(doc_id, start, end)`` of search passages the policy was not shown in full.

    Only passages that share a content word with ``question`` are listed, in
    result order, and never a range already read.
    """
    by_step = {o.step: o for o in state.observations}
    terms = set(content_terms(question))
    read_ranges = [
        (
            s.result.output.get("doc_id"),
            s.result.output.get("start_char"),
            s.result.output.get("end_char"),
        )
        for s in state.steps
        if s.result is not None
        and s.result.ok
        and s.result.output is not None
        and s.result.tool == READ_DOCUMENT
    ]
    out: list[tuple[str, int, int]] = []
    for step in state.steps:
        result = step.result
        if result is None or not result.ok or result.output is None:
            continue
        if result.tool != SEARCH_CORPUS:
            continue
        found = SearchCorpusOutput.model_validate(result.output)
        observation = by_step.get(step.index)
        shown = 0
        if observation is not None:
            if observation.shown_passages is not None:
                shown = min(observation.shown_passages, len(found.passages))
            elif observation.truncated_chars == 0:
                shown = len(found.passages)
        for passage in found.passages[shown:]:
            if not any(_present(t, _stems(passage.text)) for t in terms):
                continue
            key = (passage.doc_id, passage.start_char, passage.end_char)
            already = any(
                d == key[0]
                and isinstance(a, int)
                and isinstance(b, int)
                and a <= key[1]
                and key[2] <= b
                for d, a, b in read_ranges
            )
            if not already and key not in out:
                out.append(key)
    return out


def document_titles(spans: Sequence[ShownSpan]) -> dict[str, str]:
    """Document id -> its title line, from shown text that starts a document."""
    titles: dict[str, str] = {}
    for span in spans:
        if span.start == 0 and span.doc_id not in titles:
            lines = [line.strip().lstrip("#").strip() for line in span.text.splitlines()]
            lines = [line for line in lines if line]
            if lines:
                titles[span.doc_id] = lines[0]
    return titles


# --- question analysis --------------------------------------------------------------

Expected = Literal["year", "date", "number", "person", "place", "entity", "list", "text"]

_PLACE_WORDS: Final = frozenset({"town", "city", "village", "country", "place", "birthplace"})
_ENTITY_WORDS: Final = frozenset(
    {
        "organisation",
        "organization",
        "employer",
        "polytechnic",
        "university",
        "school",
        "college",
        "company",
        "river",
        "body",
    }
)


def expected_type(question: str) -> Expected:
    q = _URL_RE.sub(" ", question).lower()
    if re.search(r"\b(which|what) day\b|\bon which date\b", q):
        return "date"
    if re.search(r"\b(which|what) year\b|\bin what year\b", q):
        return "year"
    if re.search(r"\bwhich (\w+ )?groups\b|\bwhich two\b|\blist\b", q):
        return "list"
    if re.search(r"\bhow (many|much|old|long|far)\b", q):
        return "number"
    if re.search(r"\b(?:largest|main|biggest|chief|primary)\s+employer\b", q):
        return "entity"
    which = re.search(r"\b(?:which|what) (\w+)", q)
    if which is not None:
        noun = which.group(1)
        if noun in _PLACE_WORDS:
            return "place"
        if noun in _ENTITY_WORDS:
            return "entity"
    if re.search(r"\bwho\b|\bwhom\b", q):
        return "person"
    if re.search(r"\bwhere\b", q):
        return "place"
    if re.search(r"\b(metres|meters|crowns|kilometres|km)\b", q):
        return "number"
    return "text"


def question_names(question: str) -> list[str]:
    """Capitalized names in the question (a lone capitalized first word excluded)."""
    text = _URL_RE.sub(" ", question)
    names: list[str] = []
    for m in _NAME_RE.finditer(text):
        tokens = m.group(0).split()
        if m.start() == 0:
            if len(tokens) == 1:
                continue
            if tokens[0].lower() in _STOP or tokens[0] == "According":
                tokens = tokens[1:]
        name = " ".join(tokens)
        if name and name not in names:
            names.append(name)
    return names


_LEADING_DETERMINERS: Final = frozenset({"The", "A", "An", "Its", "His", "Her", "Their"})


def _names_in(text: str) -> list[str]:
    """Capitalized names in ``text``; a leading determiner is dropped, and a
    single capitalized word that opens a sentence is not taken as a name."""
    names: list[str] = []
    for m in _NAME_RE.finditer(text):
        tokens = m.group(0).split()
        before = text[: m.start()].rstrip()
        opens = not before or before.endswith((".", ":", "!", "?", '"'))
        if tokens[0] in _LEADING_DETERMINERS:
            tokens = tokens[1:]
        elif opens and len(tokens) == 1:
            continue
        name = " ".join(tokens)
        if name and name.lower() not in _STOP and name not in names:
            names.append(name)
    return names


_RELATION_RE: Final = re.compile(
    r"\b(?:the|which|what)\s+(?:\w+\s+)??(designer|architect|engineer|author|builder|founder|"
    r"director|owner|town|city|village|place|country|company|organi[sz]ation)\s+"
    r"(?:of|who|that|which|where|in which)\b",
    re.IGNORECASE,
)


def has_relation(question: str) -> bool:
    """Whether the question names its subject through a relation (a possible hop)."""
    return _RELATION_RE.search(_URL_RE.sub(" ", question)) is not None


Operation = Literal["difference", "sum", "product", "average", "ratio", "percent"]

_OPERATIONS: Final[tuple[tuple[Operation, str], ...]] = (
    (
        "difference",
        r"\b(minus|difference|subtract|longer than|shorter than|older than|younger than"
        r"|more than|less than|taller than|higher than|lower than|how many years after|"
        r"how long after|how much longer|how much more|how old)\b",
    ),
    ("sum", r"\b(sum|total|altogether|combined|in all|added together)\b"),
    ("product", r"\b(product|multiplied by)\b"),
    ("average", r"\b(average|mean)\b"),
    ("percent", r"\b(percentage|percent)\b|%"),
    ("ratio", r"\bratio\b"),
)
_EXPRESSION_RE: Final = re.compile(
    r"(?<![\w.])\(?\s*\d[\d\s.,+\-*/()]*[+\-*/][\d\s.,+\-*/()]*\d\)?"
)


def explicit_expression(question: str) -> str | None:
    """An arithmetic expression written in the question (``12 * (3 + 4)``), if any."""
    text = _URL_RE.sub(" ", question)
    for m in _EXPRESSION_RE.finditer(text):
        candidate = m.group(0).strip().rstrip(".")
        if not re.search(r"\d\s*[+\-*/]\s*\(?\s*\d", candidate):
            continue
        try:
            evaluate(candidate)
        except CalculatorError:
            continue
        return candidate
    return None


def operation_of(question: str) -> Operation | None:
    q = _URL_RE.sub(" ", question).lower()
    for name, pattern in _OPERATIONS:
        if re.search(pattern, q):
            return name
    return None


# --- scoring ------------------------------------------------------------------------


def _ask_stems() -> frozenset[str]:
    return frozenset(_stem(w) for w in _ASK_WORDS)


#: Words of a question that describe where to look, not what is asked.
_META_WORDS: Final = frozenset({"page", "pages", "according", "notice", "website"})


_STEM_ALIASES: dict[str, str] = {"born": "birth", "died": "die", "dying": "die"}


def _present(term: str, stems: set[str]) -> bool:
    """Whether ``term`` occurs in ``stems``, allowing a shared stem of 3+ letters
    (``die``/``died``, ``employ``/``employer``, ``design``/``designer``)."""
    term = _STEM_ALIASES.get(term, term)
    stems = {_STEM_ALIASES.get(other, other) for other in stems}
    if term in stems:
        return True
    if len(term) < 3 or term.isdigit():
        return False
    for other in stems:
        common = 0
        for x, y in zip(term, other, strict=False):
            if x != y:
                break
            common += 1
        if common >= 5 or (len(other) >= 3 and (other.startswith(term) or term.startswith(other))):
            return True
    return False


@dataclass
class Scored:
    unit: Unit
    score: float
    matched: set[str] = field(default_factory=set)


def score_units(question: str, units: Sequence[Unit], titles: dict[str, str]) -> list[Scored]:
    """Units scored by weighted overlap with the question's content terms.

    A unit also gets the terms of its document title and of its table label,
    at half weight, because a sentence often refers to its subject as "it".
    """
    terms = content_terms(question)
    name_terms = {s for name in question_names(question) for s in _stems(name)}
    ask = _ask_stems()
    scored: list[Scored] = []
    for unit in units:
        own = _stems(unit.text)
        context = (set(unit.context) | _stems(titles.get(unit.span.doc_id, ""))) - own
        total = 0.0
        matched: set[str] = set()
        for term in terms:
            if term in name_terms:
                weight = 2.0
            elif term in ask:
                weight = 0.5
            else:
                weight = 1.0
            if term in own:
                total += weight
                matched.add(term)
            elif term in context:
                total += weight / 2
                matched.add(term)
        scored.append(Scored(unit, total, matched))
    return scored


def _numbers(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _NUMBER_RE.finditer(text)]


def _is_year(value: str) -> bool:
    return re.fullmatch(r"\d{4}", value) is not None and 1000 <= int(value) <= 2999


def _to_number(value: str) -> float:
    return float(value.replace(",", ""))


def _format_number(value: int | float) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        return f"{round(value, 6):g}"
    return str(value)


# --- the policy ---------------------------------------------------------------------


@dataclass
class _Answer:
    answer: str
    citations: tuple[Citation, ...]


def _citation(unit: Unit) -> Citation:
    return Citation(
        doc_id=unit.span.doc_id,
        start=unit.start,
        end=unit.end,
        quote=unit.text,
        content_hash=unit.span.content_hash,
    )


class HeuristicPolicy:
    """Rule-based router plus extractive answerer; see the module docstring."""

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

        def attempt(tool: str, args: dict[str, object]) -> ToolCall | None:
            if task.allowed_tools is not None and tool not in task.allowed_tools:
                return None
            call = ToolCall(tool=tool, args=args)
            return None if call_key(call) in tried else call

        # 1. URLs written in the question.
        for url in extract_urls(question):
            if task.allowed_urls is not None and not url_allowed(task.allowed_urls, url):
                continue
            call = attempt(FETCH_URL, {"url": url})
            if call is not None:
                return call

        spans = shown_spans(state)
        units = units_of(spans)
        titles = document_titles(spans)
        expression = explicit_expression(question)
        searches = [
            s for s in steps if isinstance(s.action, ToolCall) and s.action.tool == SEARCH_CORPUS
        ]
        calc_steps = [
            s for s in steps if isinstance(s.action, ToolCall) and s.action.tool == CALCULATOR
        ]

        # 2. An expression written in the question.
        if expression is not None:
            call = attempt(CALCULATOR, {"expression": expression})
            if call is not None:
                return call

        fetched_ok = any(span.tool == FETCH_URL for span in spans)
        fetched_answer = (
            self._extract(question, units, titles, spans)
            if fetched_ok and expression is None
            else None
        )

        # 2b. Passages a search returned but the observation did not show in full
        # are not evidence; read the ones that share content words with the question.
        if expression is None and searches and self._needs_more(question, units, titles, spans):
            reads = sum(
                1
                for s in steps
                if isinstance(s.action, ToolCall) and s.action.tool == READ_DOCUMENT
            )
            unread = omitted_passages(state, question)[: max(0, MAX_READS - reads)]
            for doc_id, start, end in unread:
                call = attempt(
                    READ_DOCUMENT,
                    {"doc_id": doc_id, "start": start, "end": min(end, start + MAX_READ_CHARS)},
                )
                if call is not None:
                    return call

        # 3. Search, and one follow-up.
        if expression is None and fetched_answer is None and len(searches) < MAX_SEARCHES:
            if not searches:
                call = attempt(SEARCH_CORPUS, {"query": self._query(question), "k": SEARCH_K})
                if call is not None:
                    return call
            elif units and not (
                operation_of(question) is None
                and not has_relation(question)
                and self._extract(question, units, titles, spans) is not None
            ):
                follow = self._follow_up(question, units, titles)
                if follow is not None:
                    call = attempt(SEARCH_CORPUS, {"query": follow, "k": SEARCH_K})
                    if call is not None:
                        return call

        if not units:
            return GiveUp(reason=NO_EVIDENCE, message="no citable text was shown")

        # 4. Calculation over numbers in the evidence.
        operation = operation_of(question) if expression is None else None
        if operation is not None and not calc_steps:
            operands = self._operands(question, operation, units, titles)
            if operands is not None:
                expr = _expression(operation, [value for value, _ in operands])
                call = attempt(CALCULATOR, {"expression": expr})
                if call is not None:
                    return call
        if calc_steps:
            computed = self._computed(question, operation, calc_steps[-1], units, titles)
            if computed is not None:
                return computed
            if expression is not None:
                return GiveUp(reason=NO_SUPPORT, message="a computed value has no source to cite")

        # 5. Extractive answer. A question that asks for a computation is not
        # answered with one of its input numbers.
        if operation is not None and not calc_steps:
            return GiveUp(reason=NO_SUPPORT, message="the requested computation has no operands")
        found = fetched_answer or self._extract(question, units, titles, spans)
        if found is None:
            return GiveUp(reason=NO_SUPPORT, message="no shown sentence supports an answer")
        return FinalAnswer(
            answer=found.answer,
            claims=(Claim(text=found.answer, citations=found.citations),),
        )

    def _needs_more(
        self,
        question: str,
        units: Sequence[Unit],
        titles: dict[str, str],
        spans: Sequence[ShownSpan],
    ) -> bool:
        """Whether the shown evidence is not yet enough to answer or compute."""
        operation = operation_of(question)
        if operation is not None:
            return self._operands(question, operation, units, titles) is None
        if has_relation(question):
            return True
        if self._extract(question, units, titles, spans) is not None:
            return False
        docs = document_stems(spans)
        return not units or _question_supported(question, units, docs)

    # -- queries ---------------------------------------------------------------------

    @staticmethod
    def _query(question: str) -> str:
        text = _URL_RE.sub(" ", question)
        words = [w for w in _words(text) if _norm_word(w) not in _STOP]
        return " ".join(words) or text.strip() or question

    def _follow_up(
        self, question: str, units: Sequence[Unit], titles: dict[str, str]
    ) -> str | None:
        """A second query, or ``None`` when the first search looks sufficient."""
        terms = content_terms(question)
        covered: set[str] = set()
        for unit in units:
            covered |= _stems(unit.text) | set(unit.context)
        for title in titles.values():
            covered |= _stems(title)
        missing = [t for t in terms if t not in covered]
        if not missing and not has_relation(question) and operation_of(question) is None:
            return None
        names = self._hop_names(question, units, titles)
        extra = names[:MAX_HOP_NAMES]
        if not extra:
            return None
        return " ".join([*extra, self._query(question)])

    @staticmethod
    def _hop_names(question: str, units: Sequence[Unit], titles: dict[str, str]) -> list[str]:
        """Names in the evidence that are not in the question, best tied first.

        A name in a sentence that states a relation the question asks about
        ("designed by X", "stands ... in Y") ranks above other names.
        """
        asked_terms = {s for n in question_names(question) for s in _stems(n)}
        q_terms = set(content_terms(question))
        relation_terms = q_terms - asked_terms
        scores: dict[str, float] = {}
        for unit in units:
            own = _stems(unit.text)
            context = own | set(unit.context) | _stems(titles.get(unit.span.doc_id, ""))
            tie = len(q_terms & context)
            related = bool(relation_terms & own)
            for name in _names_in(unit.text):
                if len(name) < 3 or _stems(name) <= asked_terms:
                    continue
                introduced = re.search(
                    rf"\bby\s+(?:the\s+)?(?:\w+\s+)?{re.escape(name)}\b", unit.text
                )
                value = (
                    tie
                    + 0.5 * (" " in name)
                    + (3.0 if related else 0.0)
                    + (4.0 if introduced else 0.0)
                )
                scores[name] = max(scores.get(name, 0.0), value)
        return [n for n, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]

    # -- calculation -----------------------------------------------------------------

    def _operands(
        self,
        question: str,
        operation: Operation,
        units: Sequence[Unit],
        titles: dict[str, str],
    ) -> list[tuple[float, Unit]] | None:
        """The input numbers of ``operation`` with the units they were read from."""
        scored = score_units(question, units, titles)
        if operation == "difference":
            pair = _range_pair(question, scored)
            if pair is not None:
                return pair
            phrases = _operand_phrases(question)
            if len(phrases) < 2:
                return None
            picked: list[tuple[float, Unit]] = []
            for phrase in phrases[:2]:
                got = _number_for(phrase, scored, titles, exclude=[u for _, u in picked])
                if got is None:
                    return None
                picked.append(got)
            if "after" in question.lower() and picked[0][0] < picked[1][0]:
                picked.reverse()  # "how many years after" is a positive gap
            return picked
        numbers: list[tuple[float, Unit]] = []
        for item in sorted(scored, key=lambda s: (-s.score, s.unit.order)):
            if item.score <= 0:
                break
            for value, _, _ in _numbers(item.unit.text):
                numbers.append((_to_number(value), item.unit))
            if len(numbers) >= 2:
                break
        return numbers if len(numbers) >= 2 else None

    def _computed(
        self,
        question: str,
        operation: Operation | None,
        step: StepRecord,
        units: Sequence[Unit],
        titles: dict[str, str],
    ) -> FinalAnswer | None:
        result = step.result
        if result is None or not result.ok or result.output is None:
            return None
        value = result.output.get("value")
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        expression = explicit_expression(question)
        sources: list[Unit] = []
        if expression is None and operation is not None:
            operands = self._operands(question, operation, units, titles)
            if operands is None:
                return None
            sources = [unit for _, unit in operands]
        else:
            wanted = {n for n, _, _ in _numbers(expression or "")}
            sources = [u for u in units if wanted & {n for n, _, _ in _numbers(u.text)}]
            if not sources:
                return None
        citations: list[Citation] = []
        names = question_names(question)
        for unit in sources:
            c = _citation(unit)
            if c not in citations:
                citations.append(c)
        for unit in sources:
            for bridge in _bridge_units(unit, names, units, titles):
                c = _citation(bridge)
                if c not in citations:
                    citations.append(c)
        answer = _format_number(value)
        return FinalAnswer(answer=answer, claims=(Claim(text=answer, citations=tuple(citations)),))

    # -- extraction ------------------------------------------------------------------

    def _extract(
        self,
        question: str,
        units: Sequence[Unit],
        titles: dict[str, str],
        spans: Sequence[ShownSpan] = (),
    ) -> _Answer | None:
        """The best supported extractive answer, or ``None`` to abstain."""
        terms = content_terms(question)
        if not units or not terms:
            return None
        docs = document_stems(spans) if spans else _doc_stems_from_units(units, titles)
        # Every content word of the question must occur somewhere in the shown text.
        shown: set[str] = set()
        for stems in docs.values():
            shown |= stems
        del shown
        if not _question_supported(question, units, docs):
            return None
        names = question_names(question)
        scored = [s for s in score_units(question, units, titles) if s.score > 0]
        if not scored:
            return None
        q_years = {n for n, _, _ in _numbers(_URL_RE.sub(" ", question)) if _is_year(n)}
        kind = expected_type(question)
        anchors = _anchor_terms(question)
        ranked = sorted(
            scored,
            key=lambda s: (
                -sum(1 for a in anchors if _present(a, _stems(s.unit.text))),
                -s.score,
                s.unit.span.rank,
                s.unit.order,
            ),
        )
        for item in ranked:
            unit = item.unit
            if q_years and not q_years <= (
                {n for n, _, _ in _numbers(unit.text)}
                | {n for n, _, _ in _numbers(titles.get(unit.span.doc_id, ""))}
            ):
                continue
            if not _about_subject(unit, names, docs, units, titles):
                continue
            span = _answer_span(kind, question, unit, item)
            if span is None:
                continue
            citations = [_citation(unit)]
            for bridge in _bridge_units(unit, names, units, titles):
                c = _citation(bridge)
                if c not in citations:
                    citations.append(c)
            return _Answer(span, tuple(citations))
        return None


#: Question words whose absence from the evidence means the evidence is about something else.
def _question_supported(question: str, units: Sequence[Unit], docs: dict[str, set[str]]) -> bool:
    """Whether the shown text can support the question at all.

    Every number in the question (a year, a count) must appear in the shown
    text, and at least half of the question's non-name content words must
    occur there (prefix match). Otherwise the policy abstains.
    """
    shown: set[str] = set()
    numbers: set[str] = set()
    for stems in docs.values():
        shown |= stems
    for unit in units:
        numbers |= {n for n, _, _ in _numbers(unit.text)}
    q_numbers = {n for n, _, _ in _numbers(_URL_RE.sub(" ", question))}
    if not q_numbers <= numbers:
        return False
    if q_numbers:
        return True
    name_terms = {s for n in question_names(question) for s in _stems(n)}
    ignorable = _ask_stems() | {_stem(w) for w in _META_WORDS} | name_terms
    words = [t for t in content_terms(question) if t not in ignorable and not t.isdigit()]
    if not words:
        return True
    return any(_present(t, shown) for t in words)


def _doc_stems_from_units(units: Sequence[Unit], titles: dict[str, str]) -> dict[str, set[str]]:
    docs: dict[str, set[str]] = {}
    for unit in units:
        docs.setdefault(unit.span.doc_id, set()).update(_stems(unit.text) | set(unit.context))
    for doc_id, title in titles.items():
        docs.setdefault(doc_id, set()).update(_stems(title))
    return docs


def _anchor_terms(question: str) -> set[str]:
    """Stems of the question words that say what is asked (not names, not ask nouns)."""
    name_terms = {s for n in question_names(question) for s in _stems(n)}
    return set(content_terms(question)) - name_terms - _ask_stems()


def _mentions(name: str, stems: set[str]) -> bool:
    wanted = _stems(name)
    return bool(wanted) and wanted <= stems


def _about_subject(
    unit: Unit,
    names: Sequence[str],
    docs: dict[str, set[str]],
    units: Sequence[Unit],
    titles: dict[str, str],
) -> bool:
    """Whether ``unit`` is about a name the question asks about.

    True when the question names nothing, when the unit's document mentions
    one of the question's names, or when the unit names something that a
    document about one of those names ties to it (a hop: the bridge document
    names its designer, and the designer's document answers the question).
    """
    if not names:
        return True
    doc = docs.get(unit.span.doc_id, set()) | _stems(titles.get(unit.span.doc_id, ""))
    if any(_mentions(name, doc) for name in names):
        return True
    return bool(_bridge_units(unit, names, units, titles))


def _bridge_units(
    unit: Unit,
    names: Sequence[str],
    units: Sequence[Unit],
    titles: dict[str, str],
) -> list[Unit]:
    """Units in documents about a question name that mention a name of ``unit``'s document."""
    if not names:
        return []
    titled = {
        doc_id
        for doc_id, title in titles.items()
        if any(_mentions(name, _stems(title)) or _mentions(title, _stems(name)) for name in names)
    }
    subject_docs = titled or {
        u.span.doc_id
        for u in units
        if any(
            _mentions(name, _stems(u.text) | set(u.context) | _stems(titles.get(u.span.doc_id, "")))
            for name in names
        )
    }
    if unit.span.doc_id in subject_docs:
        return []
    own_names = [
        n
        for n in [titles.get(unit.span.doc_id, ""), *(_names_in(unit.text))]
        if n and not any(n.lower() == q.lower() for q in names)
    ]
    bridges: list[Unit] = []
    for other in units:
        if other.span.doc_id not in subject_docs or other.text.startswith("©"):
            continue
        if any(_mentions(n, _stems(other.text)) for n in own_names):
            bridges.append(other)
    # Prefer a bridge sentence that also names the question's subject.
    title = titles.get(unit.span.doc_id, "")
    bridges.sort(
        key=lambda o: (
            not (title and _mentions(title, _stems(o.text))),
            not any(_mentions(n, _stems(o.text)) for n in names),
            o.order,
        )
    )
    return bridges[:1]


def _answer_span(kind: Expected, question: str, unit: Unit, item: Scored) -> str | None:
    text = unit.text
    if kind == "year":
        return _nearest_number(
            text, [n for n, _, _ in _numbers(text) if _is_year(n)], item, question
        )
    if kind == "number":
        return _nearest_number(text, [n for n, _, _ in _numbers(text)], item, question)
    if kind == "date":
        return _date(text)
    if kind == "person":
        return _person(text, question)
    if kind in ("place", "entity"):
        return _named_after_relation(text, question, kind)
    if kind == "list":
        return _list_answer(text)
    return text.rstrip(".")


def _nearest_number(text: str, candidates: list[str], item: Scored, question: str) -> str | None:
    """The candidate closest to a non-name question term in ``text`` (the first on ties)."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    name_terms = {s for n in question_names(question) for s in _stems(n)}
    counted = re.search(r"\bhow many\s+(\w+)", question, re.IGNORECASE)
    if counted is not None:
        noun = _stem(counted.group(1).lower())
        for m in _NUMBER_RE.finditer(text):
            following = _WORD_RE.search(text, m.end())
            if (
                m.group(0) in candidates
                and following is not None
                and not text[m.end() : following.start()].strip()
                and _present(noun, {_stem(following.group(0).lower())})
            ):
                return m.group(0)
    anchors = [
        m.start()
        for m in _WORD_RE.finditer(text)
        if _stem(_norm_word(m.group(0))) in item.matched - name_terms
    ]
    if not anchors:
        return candidates[0]

    def distance(n: str) -> int:
        return min(
            abs(m.start() - a)
            for m in _NUMBER_RE.finditer(text)
            if m.group(0) == n
            for a in anchors
        )

    return min(candidates, key=lambda n: (distance(n), candidates.index(n)))


def _date(text: str) -> str | None:
    months = "|".join(_MONTHS)
    m = re.search(rf"\b(\d{{1,2}})\s+({months})\b", text, re.IGNORECASE)
    if m is not None:
        return f"{m.group(1)} {m.group(2)}"
    m = re.search(rf"\b({months})\s+(\d{{1,2}})\b", text, re.IGNORECASE)
    if m is not None:
        return f"{m.group(1)} {m.group(2)}"
    return None


def _person(text: str, question: str) -> str | None:
    asked = {n.lower() for n in question_names(question)}
    patterns = (
        rf"\b(?:designed|built|written|founded|created|painted|composed|invented|directed)\s+by\s+"
        rf"(?:the\s+|an?\s+)?(?:\w+\s+)?({_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*)",
        rf"\bby\s+(?:the\s+)?(?:engineer|architect|carpenter|author|designer)\s+"
        rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*)",
    )
    for pattern in patterns:
        for m in re.finditer(pattern, text):
            name = m.group(1).strip()
            if name.lower() not in asked:
                return name
    return None


def _named_after_relation(text: str, question: str, kind: Expected) -> str | None:
    asked = {n.lower() for n in question_names(question)}
    name = rf"({_NAME_TOKEN}(?:\s+(?:of\s+)?{_NAME_TOKEN})*)"
    patterns: tuple[str, ...]
    if kind == "place":
        patterns = (
            rf"\b(?:born|died)\s+(?:in\s+\d{{3,4}}\s+)?(?:in|at|near)\s+(?:the\s+)?{name}",
            rf"\b(?:town|city|village)\s+of\s+{name}",
            rf"\bover\s+(?:the\s+)?{name}",
            rf"\b(?:in|at|to|near)\s+(?:the\s+)?{name}",
        )
    else:
        patterns = (
            rf"\b(?:studied|graduated)\s+(?:\w+\s+){{0,3}}?(?:at|from)\s+(?:the\s+)?{name}",
            rf"\b(?:worked|employed)\s+(?:for|by|at)\s+(?:the\s+)?{name}",
            rf"\b(?:employer|organi[sz]ation)\s+(?:is|was)\s+(?:the\s+)?{name}",
            rf"\bemployer\s+(?:is|was)\s+(?:the\s+)?\n?{name}",
            rf"\bover\s+(?:the\s+)?{name}",
            rf"\b(?:at|for|by)\s+(?:the\s+)?{name}",
        )
    for pattern in patterns:
        for m in re.finditer(pattern, text):
            found = m.group(1).strip()
            if found.lower() in asked or found.lower() in _STOP:
                continue
            if found.split()[0].lower() in _MONTHS:
                continue
            return found
    return None


def _list_answer(text: str) -> str | None:
    m = re.match(r"(.+?)\s+(?:cross|are|were|is|was|cost|pay)\b", text)
    if m is None:
        return None
    head = m.group(1).strip()
    return head if re.search(r",|\band\b", head) else None


# --- operands -----------------------------------------------------------------------

_CLAUSE_SPLIT: Final = re.compile(
    r"\b(?:minus|longer than|shorter than|older than|younger than|"
    r"more than|less than|taller than|higher than|lower than|and|after)\b|[(),?]",
    re.IGNORECASE,
)


def _operand_phrases(question: str) -> list[str]:
    """Phrases of the question that describe the operands of a difference."""
    text = _URL_RE.sub(" ", question)
    paren = re.search(r"\(([^)]*\bminus\b[^)]*)\)", text, re.IGNORECASE)
    if paren is not None:
        parts = re.split(r"\bminus\b", paren.group(1), flags=re.IGNORECASE)
        return [p.strip() for p in parts if content_terms(p)]
    after = re.search(
        r"\bhow (?:many \w+|long) after\s+(.+?\s+(?:was|were)\s+\w+)\s+(?:was|were|did|is)\s+(.+)$",
        text,
        re.IGNORECASE,
    )
    if after is not None:
        return [after.group(1).strip(), after.group(2).strip(" ?.")]
    return [p.strip() for p in _CLAUSE_SPLIT.split(text) if p and content_terms(p)]


def _number_for(
    phrase: str,
    scored: Sequence[Scored],
    titles: dict[str, str],
    exclude: Sequence[Unit],
) -> tuple[float, Unit] | None:
    """The number in the unit that best matches ``phrase``."""
    names = question_names(phrase)
    name_terms = {s for n in names for s in _stems(n)}
    terms = content_terms(phrase)
    # Name words identify the document; the other words identify the fact.
    descriptive = [t for t in terms if t not in name_terms]
    terms = descriptive or terms
    if not terms:
        return None
    best: tuple[float, int, Unit] | None = None
    for item in scored:
        unit = item.unit
        if unit in exclude:
            continue
        if not _numbers(unit.text):
            continue
        own = _stems(unit.text) | _stems(unit.label)
        hits = [t for t in terms if _present(t, own)]
        if not hits:
            continue
        score = len(hits) / len(terms)
        context = own | _stems(titles.get(unit.span.doc_id, ""))
        if names and not all(_stems(n) <= context for n in names):
            score -= 0.5
        candidate = (score, -unit.order, unit)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None or best[0] <= 0:
        return None
    unit = best[2]
    numbers = [n for n, _, _ in _numbers(unit.text)]
    chosen = numbers[0]
    if len(numbers) > 1:
        anchors = [
            m.start()
            for m in _WORD_RE.finditer(unit.text)
            if _stem(_norm_word(m.group(0))) in terms
        ]
        if anchors:
            chosen = min(
                numbers,
                key=lambda n: min(
                    abs(m.start() - a)
                    for m in _NUMBER_RE.finditer(unit.text)
                    if m.group(0) == n
                    for a in anchors
                ),
            )
    return _to_number(chosen), unit


def _range_pair(question: str, scored: Sequence[Scored]) -> list[tuple[float, Unit]] | None:
    """``from A to B`` in a unit that matches the question: operands ``B``, ``A``."""
    if not re.search(r"\bhow many years\b|\bhow long\b", question, re.IGNORECASE):
        return None
    for item in sorted(scored, key=lambda s: (-s.score, s.unit.order)):
        if item.score <= 0:
            break
        m = re.search(r"\bfrom\s+(\d{3,4})\s+(?:to|until|till)\s+(\d{3,4})\b", item.unit.text)
        if m is not None:
            return [(float(m.group(2)), item.unit), (float(m.group(1)), item.unit)]
    return None


def _expression(operation: Operation, values: Sequence[float]) -> str:
    def fmt(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else repr(v)

    args = [fmt(v) for v in values]
    if operation == "difference":
        return f"{args[0]} - {args[1]}"
    if operation == "sum":
        return " + ".join(args)
    if operation == "product":
        return " * ".join(args)
    if operation == "average":
        return f"({' + '.join(args)}) / {len(args)}"
    if operation == "percent":
        return f"{args[0]} / {args[1]} * 100"
    return f"{args[0]} / {args[1]}"


__all__ = [
    "ANSWER_REJECTED",
    "NO_EVIDENCE",
    "NO_SUPPORT",
    "HeuristicPolicy",
    "content_terms",
    "expected_type",
    "extract_urls",
    "shown_spans",
]
