"""Answer grader (M4): HotpotQA EM/F1 parity, numeric tolerance, set match, abstention."""

from __future__ import annotations

import string
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

import hotpot_official as official
from agentic_research.agent import RunStatus
from agentic_research.eval import (
    AbstainGold,
    GoldAnswer,
    ListGold,
    NumberGold,
    TextGold,
    TokenF1,
    exact_match,
    extract_number,
    grade_answer,
    normalize_answer,
    split_list_answer,
    token_f1,
)

S = RunStatus

# --- Official HotpotQA parity -------------------------------------------------

#: (prediction, gold) pairs in the shapes HotpotQA answers take: entities with
#: articles and punctuation, yes/no, numbers, dates, partial overlaps, repeated
#: tokens, empty and whitespace-only predictions, Unicode.
PREDICTIONS = [
    ("The Beatles", "Beatles"),
    ("the beatles!", "The Beatles"),
    ("Arthur's Magazine", "Arthur's Magazine"),
    ("Arthurs Magazine", "Arthur's Magazine"),
    ("yes", "yes"),
    ("Yes.", "yes"),
    ("yes", "no"),
    ("no", "yes"),
    ("yes it is", "yes"),
    ("yes", "yes it is"),
    ("noanswer", "noanswer"),
    ("no answer", "noanswer"),
    ("noanswer", "Paris"),
    ("Paris", "noanswer"),
    ("1,234", "1234"),
    ("3.5", "35"),
    ("May 4, 1990", "4 May 1990"),
    ("May 1990", "4 May 1990"),
    ("the the a an", "the"),
    ("", "Paris"),
    ("   ", "Paris"),
    ("", ""),
    ("an apple a day", "apple day"),
    ("New York New York", "New York"),
    ("New York", "New York New York"),
    ("Chief Executive Officer of Apple", "chief executive officer"),
    ("Zürich, Switzerland", "Zürich"),
    ("“Hello” — world", "hello world"),
    ("A\tB\nC", "a b c"),
    ("theater", "the ater"),
    ("Ann", "an n"),
    ("x“the”y", "x“”y"),
]


@pytest.mark.parametrize(("prediction", "gold"), PREDICTIONS)
def test_matches_the_official_script_on_the_fixture(prediction: str, gold: str) -> None:
    assert normalize_answer(prediction) == official.normalize_answer(prediction)
    assert exact_match(prediction, gold) == official.exact_match_score(prediction, gold)
    assert tuple(token_f1(prediction, gold)) == pytest.approx(official.f1_score(prediction, gold))


_ALPHABET = st.sampled_from(
    [*"abcdeyosnwrz", " ", "\t", "\n", *string.punctuation[:12], "é", "“", "—", "1", "2"]
)
_WORDS = st.lists(
    st.sampled_from(["a", "an", "the", "yes", "no", "noanswer", "paris", "x", "The", "A."]),
    max_size=6,
).map(" ".join)
_TEXT = st.one_of(st.text(_ALPHABET, max_size=24), _WORDS)


@settings(max_examples=400, deadline=None)
@given(prediction=_TEXT, gold=_TEXT)
def test_matches_the_official_script_on_generated_text(prediction: str, gold: str) -> None:
    assert normalize_answer(prediction) == official.normalize_answer(prediction)
    assert exact_match(prediction, gold) == official.exact_match_score(prediction, gold)
    assert tuple(token_f1(prediction, gold)) == pytest.approx(official.f1_score(prediction, gold))


def test_f1_hand_computed() -> None:
    # pred tokens: new york city (3); gold: new york (2); common 2.
    p, r = 2 / 3, 2 / 2
    assert token_f1("New York City", "New York") == pytest.approx(
        TokenF1(2 * p * r / (p + r), p, r)
    )
    # Repeated tokens count once per occurrence on both sides: common = min(2, 1) = 1.
    assert token_f1("york york", "new york") == pytest.approx(TokenF1(0.5, 0.5, 0.5))
    # Closed answers never get partial credit, even with token overlap.
    assert token_f1("yes it is", "yes") == TokenF1(0.0, 0.0, 0.0)
    assert token_f1("no", "no way") == TokenF1(0.0, 0.0, 0.0)
    assert token_f1("", "Paris") == TokenF1(0.0, 0.0, 0.0)


def test_normalization_steps() -> None:
    assert normalize_answer("  The  Lord of the Rings!  ") == "lord of rings"
    assert normalize_answer("U.S.A.") == "usa"
    # Only ASCII punctuation goes, as in the official script.
    assert normalize_answer("“Quote”—dash") == "“quote”—dash"
    assert normalize_answer("Anne") == "anne"  # "an" only as a whole word
    # An article becomes a space, not nothing: it can split two tokens.
    assert normalize_answer("x“the”y") == "x“ ”y"


# --- Gold models --------------------------------------------------------------

_GOLD: TypeAdapter[TextGold | NumberGold | ListGold | AbstainGold] = TypeAdapter(GoldAnswer)


def test_gold_union_dispatches_on_kind() -> None:
    assert isinstance(_GOLD.validate_python({"kind": "text", "answer": "Paris"}), TextGold)
    number = _GOLD.validate_python({"kind": "number", "answer": "12.5", "abs_tol": "0.1"})
    assert number == NumberGold(answer=Decimal("12.5"), abs_tol=Decimal("0.1"))
    assert isinstance(_GOLD.validate_python({"kind": "list", "items": ["a1", "b2"]}), ListGold)
    assert isinstance(_GOLD.validate_python({"kind": "abstain"}), AbstainGold)
    with pytest.raises(ValidationError):
        _GOLD.validate_python({"kind": "date", "answer": "x"})
    with pytest.raises(ValidationError):
        _GOLD.validate_python({"kind": "abstain", "answer": "x"})


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "text", "answer": "the"},  # normalizes to nothing
        {"kind": "text", "answer": "!!"},
        {"kind": "text", "answer": "Paris", "aliases": ["", "x"]},
        {"kind": "text", "answer": "The Beatles", "aliases": ["beatles"]},  # duplicate form
        {"kind": "text", "answer": "Paris", "extra": 1},
        {"kind": "number", "answer": 0.1},  # floats are inexact
        {"kind": "number", "answer": "1", "abs_tol": 0.5},
        {"kind": "number", "answer": "1", "abs_tol": "-1"},
        {"kind": "number", "answer": "NaN"},
        {"kind": "number", "answer": "Infinity"},
        {"kind": "number", "answer": True},
        {"kind": "number", "answer": "ten"},
        {"kind": "list", "items": ["only one"]},
        {"kind": "list", "items": ["Paris", "the paris"]},  # duplicate form
        {"kind": "list", "items": ["Simon and Garfunkel", "Queen"]},  # separator
        {"kind": "list", "items": ["a, b", "c"]},
        {"kind": "list", "items": ["x; y", "c"]},
        {"kind": "list", "items": ["x\ny", "c"]},
        {"kind": "list", "items": ["a", "an"]},  # both empty after normalization
    ],
)
def test_malformed_gold_is_refused(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _GOLD.validate_python(data)


def test_integer_gold_is_accepted() -> None:
    assert NumberGold.model_validate({"answer": 7, "abs_tol": 0}).answer == Decimal(7)


# --- Numbers ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("42", Decimal(42)),
        ("The answer is 42.", Decimal(42)),
        ("about 42 km", Decimal(42)),
        ("42kg", Decimal(42)),
        ("10%", Decimal(10)),
        ("$1,234,567", Decimal(1234567)),
        ("-7.5", Decimal("-7.5")),
        ("+3", Decimal(3)),
        ("1.5e3", Decimal(1500)),
        ("x86 has 4 cores", Decimal(4)),  # 86 is glued to a word
        ("3", Decimal(3)),
    ],
)
def test_extract_number_finds_the_one_number(text: str, value: Decimal) -> None:
    assert extract_number(text) == value


@pytest.mark.parametrize(
    "text",
    ["", "forty-two", "3 to 5", "3-5", "3, 5", "3,5", "1,2345", "1.2.3", "v2", "٣", "1 and 2"],
)
def test_extract_number_refuses_none_or_several(text: str) -> None:
    assert extract_number(text) is None


@pytest.mark.parametrize(
    ("answer", "correct"),
    [
        ("10", True),
        ("10.5", True),  # boundary is inclusive and exact
        ("9.5", True),
        ("10.50000000000000000000000000000001", False),
        ("10.51", False),
        ("9.49", False),
        ("about 10 m", True),
        ("10 or 11", False),
        ("ten", False),
        ("1e999999999", False),  # cannot be compared exactly: wrong, never close
        ("1" + "0" * 1200, False),
    ],
)
def test_number_tolerance(answer: str, correct: bool) -> None:
    gold = NumberGold(answer=Decimal(10), abs_tol=Decimal("0.5"))
    assert grade_answer(gold, S.SUCCEEDED, answer).correct is correct


def test_zero_tolerance_needs_the_exact_value() -> None:
    gold = NumberGold(answer=Decimal("0.3"))
    assert grade_answer(gold, S.SUCCEEDED, "0.30").correct
    assert not grade_answer(gold, S.SUCCEEDED, "0.3000001").correct


def test_number_em_f1_use_the_canonical_string() -> None:
    gold = NumberGold(answer=Decimal("42.5"), abs_tol=Decimal(1))
    exact = grade_answer(gold, S.SUCCEEDED, "42.5")
    assert (exact.correct, exact.em, exact.f1) == (True, 1.0, 1.0)
    # Correct within tolerance, but EM/F1 compare normalized strings as HotpotQA does.
    close = grade_answer(gold, S.SUCCEEDED, "43")
    assert (close.correct, close.em, close.f1) == (True, 0.0, 0.0)


# --- Lists --------------------------------------------------------------------


def test_split_list_answer() -> None:
    assert split_list_answer("Paris, Rome and Oslo; paris") == {"paris", "rome", "oslo"}
    assert split_list_answer("The Paris\nRome AND oslo,,") == {"paris", "rome", "oslo"}
    assert split_list_answer("") == frozenset()


@pytest.mark.parametrize(
    ("answer", "correct"),
    [
        ("Rome, Paris", True),
        ("Paris and Rome", True),
        ("the paris; ROME.", True),
        ("Paris, Rome, Paris", True),
        ("Paris", False),
        ("Paris, Rome, Oslo", False),
        ("Paris Rome", False),
        ("Paris, Berlin", False),
    ],
)
def test_list_set_match(answer: str, correct: bool) -> None:
    gold = ListGold(items=("Paris", "Rome"))
    grade = grade_answer(gold, S.SUCCEEDED, answer)
    assert grade.correct is correct
    assert (grade.em, grade.f1, grade.precision, grade.recall) == (None, None, None, None)


def test_every_gold_list_splits_back_into_itself() -> None:
    gold = ListGold(items=("New York", "Los Angeles", "St. Louis"))
    assert split_list_answer(", ".join(gold.items)) == gold.item_set
    assert grade_answer(gold, S.SUCCEEDED, " and ".join(gold.items)).correct


# --- Text ---------------------------------------------------------------------


def test_text_matches_answer_or_alias() -> None:
    gold = TextGold(answer="Robert Downey Jr.", aliases=("RDJ",))
    assert grade_answer(gold, S.SUCCEEDED, "robert downey jr").correct
    assert grade_answer(gold, S.SUCCEEDED, "R.D.J.").correct
    wrong = grade_answer(gold, S.SUCCEEDED, "Robert Downey")
    assert not wrong.correct
    # Best F1 over the strings: 2 of 3 tokens of the canonical answer.
    assert wrong.em == 0.0
    assert wrong.f1 == pytest.approx(0.8)
    assert (wrong.precision, wrong.recall) == pytest.approx((1.0, 2 / 3))


def test_em_and_f1_each_take_their_best_string() -> None:
    gold = TextGold(answer="United Kingdom of Great Britain", aliases=("UK",))
    grade = grade_answer(gold, S.SUCCEEDED, "uk")
    assert (grade.correct, grade.em, grade.f1) == (True, 1.0, 1.0)


def test_precision_and_recall_come_from_the_best_f1_string() -> None:
    gold = TextGold(answer="alpha beta gamma delta", aliases=("alpha beta",))
    grade = grade_answer(gold, S.SUCCEEDED, "alpha beta gamma")
    # Canonical: p=1, r=3/4, F1=6/7. Alias: p=2/3, r=1, F1=4/5 (higher recall, lower F1).
    assert (grade.f1, grade.precision, grade.recall) == pytest.approx((6 / 7, 1.0, 0.75))


def test_yes_no_answers() -> None:
    gold = TextGold(answer="yes")
    assert grade_answer(gold, S.SUCCEEDED, "Yes.").correct
    no = grade_answer(gold, S.SUCCEEDED, "no")
    assert (no.correct, no.em, no.f1) == (False, 0.0, 0.0)


# --- Terminal statuses and abstention -----------------------------------------


@pytest.mark.parametrize("status", [S.BUDGET_EXHAUSTED, S.FAILED])
def test_failed_runs_score_zero_on_answerable_tasks(status: RunStatus) -> None:
    grade = grade_answer(TextGold(answer="Paris"), status, None)
    assert not grade.correct
    assert (grade.answered, grade.abstained, grade.abstained_when_answerable) == (
        False,
        False,
        False,
    )
    assert (grade.em, grade.f1, grade.precision, grade.recall) == (0.0, 0.0, 0.0, 0.0)


def test_abstaining_on_an_answerable_task() -> None:
    grade = grade_answer(NumberGold(answer=Decimal(3)), S.ABSTAINED, None)
    assert not grade.correct
    assert grade.abstained and grade.abstained_when_answerable
    assert not grade.answered_when_unanswerable
    assert (grade.em, grade.f1) == (0.0, 0.0)


def test_abstaining_on_an_unanswerable_task_is_correct() -> None:
    grade = grade_answer(AbstainGold(), S.ABSTAINED, None)
    assert grade.correct and grade.abstained
    assert not (grade.answered_when_unanswerable or grade.abstained_when_answerable)
    assert (grade.em, grade.f1, grade.precision, grade.recall) == (None, None, None, None)


def test_answering_an_unanswerable_task() -> None:
    grade = grade_answer(AbstainGold(), S.SUCCEEDED, "I could not find it")
    assert not grade.correct
    assert grade.answered and grade.answered_when_unanswerable
    assert not grade.abstained


@pytest.mark.parametrize("status", [S.BUDGET_EXHAUSTED, S.FAILED])
def test_failing_is_not_abstaining(status: RunStatus) -> None:
    # e.g. budget_exhausted:repairs on an unanswerable task (ADR-0004): no credit.
    grade = grade_answer(AbstainGold(), status, None)
    assert not grade.correct
    assert not grade.abstained
    assert not grade.answered_when_unanswerable


def test_answer_must_match_the_status() -> None:
    with pytest.raises(ValueError, match="still running"):
        grade_answer(TextGold(answer="Paris"), S.RUNNING, None)
    with pytest.raises(ValueError, match="exactly when the run succeeded"):
        grade_answer(TextGold(answer="Paris"), S.SUCCEEDED, None)
    with pytest.raises(ValueError, match="exactly when the run succeeded"):
        grade_answer(TextGold(answer="Paris"), S.ABSTAINED, "Paris")


def test_empty_answer_on_a_succeeded_run_is_graded_not_refused() -> None:
    grade = grade_answer(TextGold(answer="Paris"), S.SUCCEEDED, "")
    assert grade.answered and not grade.correct
    assert (grade.em, grade.f1) == (0.0, 0.0)
