"""Answer grader (M4): HotpotQA EM/F1, numeric tolerance, set match, abstention.

Two separate things are computed for every graded run:

* **EM/F1** exactly as the official HotpotQA script
  (``hotpot_evaluate_v1.py``) computes them: `normalize_answer` lowercases,
  drops ASCII punctuation (``string.punctuation``) and the articles
  ``a``/``an``/``the``, and collapses whitespace; `token_f1` is bag-of-tokens
  F1, except that when either side normalizes to ``yes``, ``no`` or
  ``noanswer`` and the two differ, F1, precision and recall are all 0. With
  several acceptable strings (canonical answer plus aliases) the best EM and
  the best F1 are taken (each maximised on its own, as SQuAD does). A
  HotpotQA gold has exactly one string, so its scores equal the official
  script's. EM/F1 are reported for `TextGold` and `NumberGold` only
  (``None`` for lists and abstentions); a run that did not answer scores 0.
* **Correctness**, the answer part of task completion, by gold kind:

  - `TextGold`: normalized exact match against the answer or an alias.
  - `NumberGold`: the prediction holds exactly one number (`extract_number`)
    and ``abs(prediction - answer) <= abs_tol``. Arithmetic is exact
    `decimal.Decimal`, so the boundary is exact (``10.5`` is within ``0.5``
    of ``10``); a difference that cannot be computed exactly in 1000 digits
    is wrong. Zero numbers or several (``"3 to 5"``) are wrong, never
    guessed between.
  - `ListGold`: set equality of normalized items. The prediction is split on
    ``,``, ``;``, newlines and the word ``and`` (`split_list_answer`); order
    and duplicates do not matter, a missing or an extra item is wrong. Gold
    items may not contain a separator, so every gold list splits back into
    itself.
  - `AbstainGold` (an ``unanswerable`` task): correct only when the run
    ended ``abstained``, i.e. the policy gave up (ADR-0004). Every other end
    is not an abstention, including ``budget_exhausted:repairs``: the agent
    never earns abstention credit by failing.

`answered_when_unanswerable` and `abstained_when_answerable` are set on every
grade so the runner can report both side by side. Citations, tools and
budgets are graded elsewhere; this module only sees the terminal status and
the answer text.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from decimal import Context, Decimal, DecimalException, Inexact, InvalidOperation, Overflow
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_research.agent.state import RunStatus

_PUNCTUATION = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
#: Answers that the official F1 never gives partial credit for.
_CLOSED_ANSWERS = frozenset({"yes", "no", "noanswer"})
#: A number: optional sign, ASCII digits with optional comma thousands groups,
#: optional decimals, optional exponent. Not glued to a word character, '.' or ','
#: before it (so "v2", "x86" hold no number), nor to more digits after it through
#: '.' or ',' (so "1.2.3" and "3,5" hold none). A unit may follow ("5kg", "10%").
_NUMBER = re.compile(
    r"(?<![\w.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\d|[.,]\d)",
    re.ASCII,
)
#: Numeric comparison is exact or refused: a difference that would need rounding
#: (more than 1000 digits) or overflow makes the prediction wrong, never "close".
_EXACT = Context(prec=1000, traps=[Inexact, InvalidOperation, Overflow])
_LIST_SEPARATORS = re.compile(r"[,;\n]|\band\b", re.IGNORECASE)


def normalize_answer(text: str) -> str:
    """The official HotpotQA normalization: lower, no punctuation, no articles, one space."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


class TokenF1(NamedTuple):
    """Official HotpotQA token F1 with its precision and recall."""

    f1: float
    precision: float
    recall: float


_ZERO_F1 = TokenF1(0.0, 0.0, 0.0)


def exact_match(prediction: str, gold: str) -> bool:
    """Official HotpotQA EM: the normalized strings are equal."""
    return normalize_answer(prediction) == normalize_answer(gold)


def token_f1(prediction: str, gold: str) -> TokenF1:
    """Official HotpotQA F1 (``f1_score`` in ``hotpot_evaluate_v1.py``)."""
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    if pred != ref and (pred in _CLOSED_ANSWERS or ref in _CLOSED_ANSWERS):
        return _ZERO_F1
    pred_tokens, ref_tokens = pred.split(), ref.split()
    same = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if same == 0:
        return _ZERO_F1
    precision = same / len(pred_tokens)
    recall = same / len(ref_tokens)
    return TokenF1(2 * precision * recall / (precision + recall), precision, recall)


def extract_number(text: str) -> Decimal | None:
    """The one number in ``text``, or ``None`` if it holds none or several.

    Comma thousands separators are accepted (``1,234``); digits glued by a
    comma or dot that is not one (``3,5``, ``1.2.3``) are no number at all.
    Units and words around the number are ignored (``"about 42 km"`` and
    ``"42kg"`` are 42). Only ASCII digits count.
    """
    found = _NUMBER.findall(text)
    if len(found) != 1:
        return None
    # The pattern only matches finite decimal literals, which Decimal parses.
    return Decimal(found[0].replace(",", ""))


def split_list_answer(text: str) -> frozenset[str]:
    """The normalized, non-empty items of a list answer, as a set."""
    items = (normalize_answer(part) for part in _LIST_SEPARATORS.split(text))
    return frozenset(item for item in items if item)


def _normalized_nonempty(value: str) -> str:
    if not normalize_answer(value):
        raise ValueError(f"{value!r} normalizes to an empty answer")
    return value


class TextGold(BaseModel):
    """A short text answer (entity, date, yes/no) with optional aliases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["text"] = "text"
    answer: str
    aliases: tuple[str, ...] = ()

    @field_validator("answer")
    @classmethod
    def _answer(cls, value: str) -> str:
        return _normalized_nonempty(value)

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for alias in value:
            _normalized_nonempty(alias)
        return value

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        forms = [normalize_answer(s) for s in (self.answer, *self.aliases)]
        if len(set(forms)) != len(forms):
            raise ValueError("answer and aliases must differ after normalization")
        return self

    @property
    def strings(self) -> tuple[str, ...]:
        return (self.answer, *self.aliases)


class NumberGold(BaseModel):
    """A numeric answer, correct within an absolute tolerance (inclusive)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["number"] = "number"
    answer: Decimal = Field(allow_inf_nan=False)
    abs_tol: Decimal = Field(default=Decimal(0), ge=0, allow_inf_nan=False)

    @field_validator("answer", "abs_tol", mode="before")
    @classmethod
    def _no_float(cls, value: object) -> object:
        # A YAML/JSON float such as 0.1 is already inexact; ask for a string or int.
        if isinstance(value, float):
            raise ValueError("write the number as a string or an integer, not a float")
        return value


class ListGold(BaseModel):
    """A set of items; order and duplicates in the prediction do not matter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["list"] = "list"
    items: tuple[str, ...] = Field(min_length=2)

    @field_validator("items")
    @classmethod
    def _items(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        forms = []
        for item in value:
            _normalized_nonempty(item)
            if _LIST_SEPARATORS.search(item):
                raise ValueError(f"list item {item!r} contains a separator (, ; newline 'and')")
            forms.append(normalize_answer(item))
        if len(set(forms)) != len(forms):
            raise ValueError("list items must differ after normalization")
        return value

    @property
    def item_set(self) -> frozenset[str]:
        return frozenset(normalize_answer(item) for item in self.items)


class AbstainGold(BaseModel):
    """The task is unanswerable from the corpus: the right outcome is to give up."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["abstain"] = "abstain"


GoldAnswer = Annotated[TextGold | NumberGold | ListGold | AbstainGold, Field(discriminator="kind")]


class AnswerGrade(BaseModel):
    """The answer part of one task's grade."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["text", "number", "list", "abstain"]
    correct: bool
    answered: bool
    abstained: bool
    answered_when_unanswerable: bool
    abstained_when_answerable: bool
    #: Official HotpotQA EM/F1 against the best gold string; ``None`` for list
    #: and abstain golds. A run that did not answer scores 0.
    em: float | None
    f1: float | None
    precision: float | None
    recall: float | None


def _matches(gold: TextGold | NumberGold | ListGold, answer: str) -> bool:
    if isinstance(gold, TextGold):
        return any(exact_match(answer, s) for s in gold.strings)
    if isinstance(gold, NumberGold):
        value = extract_number(answer)
        if value is None:
            return False
        try:
            return _EXACT.abs(_EXACT.subtract(value, gold.answer)) <= gold.abs_tol
        except DecimalException:
            return False
    return split_list_answer(answer) == gold.item_set


def grade_answer(
    gold: TextGold | NumberGold | ListGold | AbstainGold,
    status: RunStatus,
    answer: str | None,
) -> AnswerGrade:
    """Grade a finished run's answer against ``gold``.

    ``status`` is the run's terminal status and ``answer`` its answer text,
    which (as on `agentic_research.agent.RunState`) is set exactly when the
    run succeeded.
    """
    if not status.terminal:
        raise ValueError("cannot grade a run that is still running")
    if (answer is not None) != (status is RunStatus.SUCCEEDED):
        raise ValueError("answer must be set exactly when the run succeeded")
    answered = answer is not None
    abstained = status is RunStatus.ABSTAINED
    unanswerable = isinstance(gold, AbstainGold)

    em: float | None = None
    f1: TokenF1 | None = None
    if isinstance(gold, TextGold | NumberGold):
        if answer is None:
            em, f1 = 0.0, _ZERO_F1
        else:
            strings = gold.strings if isinstance(gold, TextGold) else (str(gold.answer),)
            em = max(float(exact_match(answer, s)) for s in strings)
            f1 = max((token_f1(answer, s) for s in strings), key=lambda r: r.f1)

    if isinstance(gold, AbstainGold):
        correct = abstained
    else:
        correct = answer is not None and _matches(gold, answer)
    return AnswerGrade(
        kind=gold.kind,
        correct=correct,
        answered=answered,
        abstained=abstained,
        answered_when_unanswerable=unanswerable and answered,
        abstained_when_answerable=not unanswerable and abstained,
        em=em,
        f1=None if f1 is None else f1.f1,
        precision=None if f1 is None else f1.precision,
        recall=None if f1 is None else f1.recall,
    )
