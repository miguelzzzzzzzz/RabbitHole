"""Reference copy of the official HotpotQA answer metrics, for parity tests only.

Copied from ``hotpot_evaluate_v1.py`` in https://github.com/hotpotqa/hotpot
at commit 3635853403a8735609ee997664e1528f4480762a (Apache License 2.0,
Copyright the HotpotQA authors). The logic is unchanged:
type annotations were added (the suite is type-checked with ``mypy --strict``),
the code was reformatted by ``ruff format`` (quotes and line breaks only),
and the script's unused imports (``sys``, ``ujson``, ``pickle``) and its
supporting-fact and ``eval`` functions were left out. ``tests/test_eval_answers.py``
checks `agentic_research.eval.answers` against these functions.
"""

# ruff: noqa: N806

import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if (
        normalized_prediction in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_ground_truth
    ):
        return ZERO_METRIC
    if (
        normalized_ground_truth in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_ground_truth
    ):
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)
