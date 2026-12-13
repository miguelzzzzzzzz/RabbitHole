"""Evaluation (M4): graders, task suites and the eval runner.

Graders are deterministic programs over the run result, the trace and gold
labels; no model is ever called to grade (ADR-0004).
"""

from agentic_research.eval.answers import (
    AbstainGold,
    AnswerGrade,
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
from agentic_research.eval.tasks import (
    SPLITS,
    SUITE_FILE,
    Gold,
    GoldSpan,
    GoldTools,
    SuiteProblem,
    TaskCategory,
    TaskSpec,
    TaskSuite,
    TaskSuiteError,
    check_suite,
    load_suite,
    require_valid_suite,
)

__all__ = [
    "SPLITS",
    "SUITE_FILE",
    "AbstainGold",
    "AnswerGrade",
    "Gold",
    "GoldAnswer",
    "GoldSpan",
    "GoldTools",
    "ListGold",
    "NumberGold",
    "SuiteProblem",
    "TaskCategory",
    "TaskSpec",
    "TaskSuite",
    "TaskSuiteError",
    "TextGold",
    "TokenF1",
    "check_suite",
    "exact_match",
    "extract_number",
    "grade_answer",
    "load_suite",
    "normalize_answer",
    "require_valid_suite",
    "split_list_answer",
    "token_f1",
]
