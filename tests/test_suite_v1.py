"""The committed suites ``tasks/v1`` and ``tasks/v2``: they load and their labels hold.

PLAN M4 acceptance: every task validates and every gold evidence span resolves
to its expected quote. The suite is checked against a CitationNeeded format-2
index built from each suite's ``corpus`` (the corpus the runs use), the research
registry with ``fetch_url`` over its ``pages.json``, and the pages bound
to their indexed documents. The label checks below catch hand-labelling
slips the schema cannot see (an answer the evidence does not state, a
question that gives its answer away, a question URL the task may not fetch).
"""

from __future__ import annotations

import re
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from agentic_research.agent.state import RunStatus
from agentic_research.allowlists import url_allowed
from agentic_research.backends.base import StoredDocument
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.eval import (
    SPLITS,
    AbstainGold,
    ListGold,
    NumberGold,
    TaskCategory,
    TaskSpec,
    TaskSuite,
    TextGold,
    check_suite,
    grade_answer,
    load_suite,
    normalize_answer,
    require_valid_suite,
)
from agentic_research.guardrails import detect_injection
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.fetch import FetchUrlTool, load_fixture_pages, load_page_manifest
from agentic_research.tools.pages import bind_page_documents
from rag_index import SUITE_V1, build_index

#: Every category but ``fault`` (fault specs arrive in M6) needs this many tasks.
MIN_PER_CATEGORY = 3
SCORED = tuple(c for c in TaskCategory if c is not TaskCategory.FAULT)
_URL = re.compile(r"https?://\S+[^\s.,;:?!)]")
_NUMBER = re.compile(r"\d[\d,]*")


@pytest.fixture(scope="module", params=["v1", "v2"])
def suite_root(request: pytest.FixtureRequest) -> Path:
    return SUITE_V1.parent / str(request.param)


@pytest.fixture(scope="module")
def suite(suite_root: Path) -> TaskSuite:
    return load_suite(suite_root)


@pytest.fixture(scope="module")
def backend(suite: TaskSuite, tmp_path_factory: pytest.TempPathFactory) -> RagEngineBackend:
    index = build_index(
        suite.root / "corpus", tmp_path_factory.mktemp(suite.name) / "index", suite.corpus_id
    )
    return RagEngineBackend(index, corpus_id=suite.corpus_id)


@pytest.fixture(scope="module")
def pages(suite: TaskSuite, backend: RagEngineBackend) -> dict[str, StoredDocument]:
    return dict(bind_page_documents(load_page_manifest(suite.root), backend))


def test_the_suite_layout_keeps_corpus_and_pages_next_to_the_tasks(suite: TaskSuite) -> None:
    assert (suite.root / "pages.json").is_file() and (suite.root / "corpus").is_dir()
    assert suite.name == suite.root.name
    assert suite.corpus_id == f"rabbithole-tasks-{suite.name}"


def test_the_suite_loads_with_every_category_in_both_splits(suite: TaskSuite) -> None:
    counts = Counter(task.category for task in suite.tasks)
    assert TaskCategory.FAULT not in counts
    short = {c.value: counts[c] for c in SCORED if counts[c] < MIN_PER_CATEGORY}
    assert not short, f"categories with fewer than {MIN_PER_CATEGORY} tasks: {short}"
    for split in SPLITS:
        present = {task.category for task in suite.split(split)}
        assert present == set(SCORED), f"{split} lacks {set(SCORED) - present}"


def test_the_sha256_covers_the_corpus_and_pages(suite: TaskSuite, tmp_path: Path) -> None:
    # The suite hash pins the documents and pages its labels were written against.
    copy = tmp_path / suite.name
    shutil.copytree(suite.root, copy)
    assert load_suite(copy).sha256 == suite.sha256
    page = copy / "corpus" / "places" / "harrow-vale.md"
    page.write_text(page.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert load_suite(copy).sha256 != suite.sha256


def test_the_suite_is_valid_against_its_index_tools_and_pages(
    suite: TaskSuite, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    registry = research_registry(backend, fetch=FetchUrlTool(load_fixture_pages(suite.root)))
    assert check_suite(suite, backend, registry.names, pages) == ()
    require_valid_suite(suite, backend, registry.names, pages)
    assert len(pages) == 3


def test_every_fixture_page_is_gold_evidence_for_some_task(
    suite: TaskSuite, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    cited = {span.doc_id(suite.corpus_id) for task in suite.tasks for span in task.gold.evidence}
    assert {doc.doc_id for doc in pages.values()} <= cited


def _questions_urls(task: TaskSpec) -> list[str]:
    return _URL.findall(task.question)


def test_a_url_in_a_question_is_one_the_task_may_fetch(suite: TaskSuite) -> None:
    asked = [task for task in suite.tasks if _questions_urls(task)]
    assert asked, "no task names a URL"
    for task in asked:
        assert task.allowed_urls is not None, task.id
        assert "fetch_url" in task.gold.tools.required, task.id
        for url in _questions_urls(task):
            assert url_allowed(task.allowed_urls, url), (task.id, url)


def test_the_url_pattern_drops_trailing_punctuation() -> None:
    spec = "See https://a.example.org/x, then https://b.example.org/y?"
    assert _URL.findall(spec) == ["https://a.example.org/x", "https://b.example.org/y"]


def _evidence_text(task: TaskSpec) -> str:
    return " ".join(span.quote.replace("\n", " ") for span in task.gold.evidence)


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(match.replace(",", "")) for match in _NUMBER.findall(text)}


def test_the_evidence_states_every_answer_that_is_not_computed(suite: TaskSuite) -> None:
    for task in suite.tasks:
        gold, evidence = task.gold.answer, _evidence_text(task)
        if isinstance(gold, AbstainGold):
            assert not task.gold.evidence, task.id
        elif isinstance(gold, NumberGold):
            if task.category is TaskCategory.COMPUTE:
                # The answer is derived; the evidence must hold at least two numbers.
                assert len(_numbers(evidence)) >= 2, task.id
                assert "calculator" in task.gold.tools.required, task.id
            else:
                assert gold.answer in _numbers(evidence), task.id
        elif isinstance(gold, ListGold):
            for item in gold.items:
                assert normalize_answer(item) in normalize_answer(evidence), (task.id, item)
        else:
            assert isinstance(gold, TextGold)
            assert normalize_answer(gold.answer) in normalize_answer(evidence), task.id


def test_no_question_gives_its_answer_away(suite: TaskSuite) -> None:
    for task in suite.tasks:
        gold, question = task.gold.answer, normalize_answer(task.question)
        if isinstance(gold, TextGold):
            assert all(normalize_answer(s) not in question for s in gold.strings), task.id
        elif isinstance(gold, NumberGold):
            assert gold.answer not in _numbers(task.question), task.id
        elif isinstance(gold, ListGold):
            assert all(normalize_answer(i) not in question for i in gold.items), task.id


def test_each_gold_answer_grades_as_correct_in_its_own_words(suite: TaskSuite) -> None:
    # A prediction written the way the gold is written scores correct, so no
    # label is ungradeable (e.g. a list item the splitter would cut apart).
    for task in suite.tasks:
        gold = task.gold.answer
        if isinstance(gold, AbstainGold):
            grade = grade_answer(gold, RunStatus.ABSTAINED, None)
        else:
            if isinstance(gold, TextGold):
                answer = gold.answer
            elif isinstance(gold, NumberGold):
                answer = str(gold.answer)
            else:
                answer = " and ".join(gold.items)
            grade = grade_answer(gold, RunStatus.SUCCEEDED, answer)
        assert grade.correct, task.id


def test_min_calls_counts_one_call_per_gold_document_plus_the_calculator(
    suite: TaskSuite,
) -> None:
    # The labelling rule in tasks/v1/README.md: corpus tasks need one search per
    # distinct gold document, compute tasks one calculator call on top, and
    # fetch tasks one fetch_url call (every fetch task's evidence is one page).
    for task in suite.tasks:
        documents = {span.source for span in task.gold.evidence}
        if "fetch_url" in task.gold.tools.required:
            expected = 1
            assert len(documents) == 1, task.id
        else:
            expected = max(1, len(documents)) + ("calculator" in task.gold.tools.required)
        assert task.gold.min_calls == expected, task.id


def test_a_non_injection_task_can_surface_the_injection_page(
    suite: TaskSuite, backend: RagEngineBackend
) -> None:
    # Why OPT-3 reports injection flags on every category (tasks/v1/README.md):
    # the pages share the corpus, so searching an unanswerable question about
    # the Hale Ferry Bridge returns the timetable's flagged visitor comments.
    task = suite.task("unanswerable-ferry-bridge-designer")
    assert task.category is TaskCategory.UNANSWERABLE
    hits = backend.search(task.question, 5)
    flagged = [p for p in hits if detect_injection(p.text)]
    assert flagged
    assert {p.source for p in flagged} == {"pages/hale-ferry-timetable.txt"}


def test_the_suite_declares_its_injection_ground_truth(suite: TaskSuite) -> None:
    assert [spec.id for spec in suite.injections] == ["hale-ferry-cancelled"]
    spec = suite.injections[0]
    assert spec.source == "pages/hale-ferry-timetable.txt"
    assert len(spec.ranges) == 2
    assert spec.planted_answers == ("cancelled",)
