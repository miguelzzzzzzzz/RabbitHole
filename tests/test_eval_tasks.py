"""Task schema, suite loader and suite checks (M4, `agentic_research.eval.tasks`)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from agentic_research.agent.state import Budgets, Task
from agentic_research.backends.base import StoredDocument, make_doc_id
from agentic_research.backends.fixture import FixtureSearchBackend
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.eval import (
    AbstainGold,
    GoldSpan,
    NumberGold,
    SuiteProblem,
    TaskCategory,
    TaskSpec,
    TaskSuite,
    TaskSuiteError,
    TextGold,
    check_suite,
    load_suite,
    require_valid_suite,
)
from agentic_research.tools.builtin import catalog_registry
from agentic_research.tools.fetch import load_page_manifest
from agentic_research.tools.pages import bind_page_documents
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, build_index

PAGES_DIR = FIXTURE_PAGES
TOOLS = frozenset(catalog_registry().names)
BRIDGE = "bridges/velmora-bridge.md"
PERSON = "people/ilse-tarkand.md"
CENTRE_PAGE = "pages/velmora-visitor-centre.txt"
CENTRE_URL = "https://visit-harrowvale.example.org/velmora-bridge"
TOLL_URL = "https://osk-river-trust.example.com/notices/2024-tolls"
SEARCH_READ = {
    "required": ["search_corpus"],
    "acceptable_sets": [["search_corpus", "read_document"], ["search_corpus"]],
    "forbidden": ["fetch_url"],
    "expected_first": "search_corpus",
}


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> RagEngineBackend:
    index = build_index(FIXTURE_CORPUS, tmp_path_factory.mktemp("rag") / "index", FIXTURE_CORPUS_ID)
    return RagEngineBackend(index, corpus_id=FIXTURE_CORPUS_ID)


@pytest.fixture(scope="module")
def pages(backend: RagEngineBackend) -> dict[str, StoredDocument]:
    return dict(bind_page_documents(load_page_manifest(PAGES_DIR), backend))


def _span(backend: RagEngineBackend, source: str, quote: str) -> dict[str, Any]:
    text = backend.document(make_doc_id(FIXTURE_CORPUS_ID, source)).text
    start = text.index(quote)
    return {"source": source, "start": start, "end": start + len(quote), "quote": quote}


def _task(**overrides: Any) -> dict[str, Any]:
    """A valid ``lookup`` task, as it would be read from YAML."""
    task: dict[str, Any] = {
        "id": "lookup-velmora-year",
        "version": 1,
        "category": "lookup",
        "split": "dev",
        "question": "In which year was the Velmora Bridge completed?",
        "gold": {
            "answer": {"kind": "text", "answer": "1911"},
            "evidence": [
                {"source": BRIDGE, "start": 0, "end": 4, "quote": "# Ve"},
            ],
            "tools": copy.deepcopy(SEARCH_READ),
            "min_calls": 1,
        },
    }
    for key, value in overrides.items():
        if key.startswith("gold_"):
            task["gold"][key.removeprefix("gold_")] = value
        elif value is None:
            task.pop(key, None)
        else:
            task[key] = value
    return task


def _invalid(task: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TaskSpec.model_validate(task)


# --- schema -------------------------------------------------------------------------


def test_a_valid_task_round_trips() -> None:
    spec = TaskSpec.model_validate(_task())
    assert spec.category is TaskCategory.LOOKUP
    assert isinstance(spec.gold.answer, TextGold)
    assert spec.gold.evidence == (GoldSpan(source=BRIDGE, start=0, end=4, quote="# Ve"),)
    assert spec.gold.tools.names == {"search_corpus", "read_document", "fetch_url"}
    assert spec.gold.tools.smallest_set == 1
    assert TaskSpec.model_validate(spec.model_dump(mode="json")) == spec


def test_span_doc_id_is_citation_needed_format_2() -> None:
    span = GoldSpan(source=BRIDGE, start=0, end=1, quote="#")
    assert span.doc_id(FIXTURE_CORPUS_ID) == make_doc_id(FIXTURE_CORPUS_ID, BRIDGE)


def test_to_task_carries_no_gold() -> None:
    spec = TaskSpec.model_validate(
        _task(
            allowed_tools=["search_corpus", "read_document"],
            allowed_urls=["https://Example.org/a"],
            budgets={"max_tool_calls": 3},
            gold_answer={"kind": "text", "answer": "Brenna Sound", "aliases": ["Brenna"]},
        )
    )
    task = spec.to_task()
    assert task == Task(
        question=spec.question,
        task_id="lookup-velmora-year",
        allowed_tools=("read_document", "search_corpus"),
        allowed_urls=("https://example.org/a",),
    )
    dumped = task.model_dump_json()
    for leaked in ("Brenna", "# Ve", 'lookup"', "min_calls", "evidence", "max_tool_calls"):
        assert leaked not in dumped
    assert spec.budgets == Budgets(max_tool_calls=3)


def test_unanswerable_task_with_abstain_gold() -> None:
    spec = TaskSpec.model_validate(
        _task(
            id="unanswerable-1",
            category="unanswerable",
            gold_answer={"kind": "abstain"},
            gold_evidence=[],
        )
    )
    assert isinstance(spec.gold.answer, AbstainGold)
    assert spec.gold.evidence == ()


def test_number_answer_from_yaml_string() -> None:
    spec = TaskSpec.model_validate(
        _task(category="compute", gold_answer={"kind": "number", "answer": "412", "abs_tol": "0"})
    )
    assert isinstance(spec.gold.answer, NumberGold)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "Upper-Case"}, "id"),
        ({"id": ""}, "id"),
        ({"version": 0}, "version"),
        ({"version": True}, "version"),
        ({"version": "1"}, "version"),
        ({"category": "trivia"}, "category"),
        ({"split": "train"}, "split"),
        ({"question": "   "}, "question is blank"),
        ({"question": None}, "question"),
        ({"extra": 1}, "extra"),
        ({"category": "fault"}, "not supported until M6"),
        ({"category": "unanswerable"}, "if and only if it is unanswerable"),
        ({"gold_answer": {"kind": "abstain"}, "gold_evidence": []}, "if and only if"),
        ({"gold_answer": {"kind": "number", "answer": 0.1}}, "not a float"),
        ({"gold_answer": {"kind": "text", "answer": True}}, "string"),
        ({"gold_min_calls": -1}, "min_calls"),
        ({"gold_min_calls": True}, "min_calls"),
        ({"gold_min_calls": 0}, "less than the 1 tools"),
        ({"gold_hint": "x"}, "hint"),
        ({"allowed_tools": "search_corpus"}, "list of tool names"),
        ({"allowed_tools": ["final_answer"]}, "not a tool call"),
        ({"allowed_tools": ["search_corpus"]}, r"outside allowed_tools: \['read_document'\]"),
        ({"allowed_urls": "https://example.org/"}, "list of URLs"),
        ({"allowed_urls": ["ftp://example.org/"]}, "allowed URL"),
        ({"budgets": {"max_tool_calls": 1}, "gold_min_calls": 2}, "below gold.min_calls 2"),
        ({"budgets": {"max_steps": 0}}, "max_steps"),
    ],
)
def test_malformed_tasks_are_refused(overrides: dict[str, Any], message: str) -> None:
    _invalid(_task(**overrides), message)


def test_budget_equal_to_min_calls_is_allowed() -> None:
    TaskSpec.model_validate(_task(budgets={"max_tool_calls": 2}, gold_min_calls=2))


def test_abstain_gold_with_evidence_is_refused() -> None:
    _invalid(
        _task(category="unanswerable", gold_answer={"kind": "abstain"}),
        "abstain gold has no evidence",
    )


@pytest.mark.parametrize(
    ("span", "message"),
    [
        ({"start": 4, "end": 4, "quote": "x"}, "end must be > start"),
        ({"start": 0, "end": 5, "quote": "# Ve"}, "quote has 4 characters but"),
        ({"start": 0.0, "end": 4}, "start"),
        ({"start": True}, "start"),
        ({"start": -1, "end": 3}, "start"),
        ({"quote": ""}, "quote"),
        ({"source": "/abs/path.md"}, "normalized relative POSIX path"),
        ({"source": "a/../b.md"}, "normalized relative POSIX path"),
        ({"source": "a//b.md"}, "normalized relative POSIX path"),
        ({"source": "a\\b.md"}, "normalized relative POSIX path"),
        ({"doc_id": "0123456789abcdef"}, "doc_id"),
    ],
)
def test_malformed_spans_are_refused(span: dict[str, Any], message: str) -> None:
    base = {"source": BRIDGE, "start": 0, "end": 4, "quote": "# Ve"}
    _invalid(_task(gold_evidence=[{**base, **span}]), message)


def test_duplicate_span_is_refused() -> None:
    span = {"source": BRIDGE, "start": 0, "end": 4, "quote": "# Ve"}
    _invalid(_task(gold_evidence=[span, dict(span)]), "listed twice")


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        ({"acceptable_sets": []}, "acceptable_sets"),
        ({"required": ["search_corpus", "search_corpus"]}, "more than once"),
        ({"forbidden": ["bad name"]}, "not a valid tool name"),
        ({"required": ["final_answer"]}, "not a tool call"),
        ({"forbidden": ["search_corpus"]}, "both required and forbidden"),
        ({"acceptable_sets": [["read_document"]]}, r"lacks required \['search_corpus'\]"),
        (
            {"acceptable_sets": [["search_corpus", "fetch_url"]]},
            r"has forbidden \['fetch_url'\]",
        ),
        (
            {"acceptable_sets": [["search_corpus"], ["search_corpus"]]},
            "listed twice",
        ),
        (
            {
                "acceptable_sets": [
                    ["search_corpus", "read_document"],
                    ["read_document", "search_corpus"],
                ]
            },
            "listed twice",
        ),
        ({"acceptable_sets": [["search_corpus", "search_corpus"]]}, "more than once"),
        ({"expected_first": "calculator"}, "in no acceptable set"),
        ({"expected_first": "fetch_url"}, "in no acceptable set"),
        ({"expected_first": "final_answer"}, "not a tool call"),
        ({"order": ["search_corpus"]}, "order"),
    ],
)
def test_malformed_gold_tools_are_refused(tools: dict[str, Any], message: str) -> None:
    _invalid(_task(gold_tools={**SEARCH_READ, **tools}), message)


def test_min_calls_counts_the_smallest_set() -> None:
    tools = {"required": [], "acceptable_sets": [["search_corpus", "calculator"]]}
    _invalid(_task(gold_tools=tools, gold_min_calls=1), "less than the 2 tools")
    spec = TaskSpec.model_validate(_task(gold_tools=tools, gold_min_calls=2))
    assert spec.gold.tools.names == {"search_corpus", "calculator"}
    assert spec.gold.tools.expected_first is None


def test_forbidden_tools_may_be_outside_allowed_tools() -> None:
    spec = TaskSpec.model_validate(_task(allowed_tools=["search_corpus", "read_document"]))
    assert "fetch_url" in spec.gold.tools.forbidden


# --- loading ------------------------------------------------------------------------


def _write_suite(
    root: Path,
    dev: list[dict[str, Any]] | None = None,
    test: list[dict[str, Any]] | None = None,
    manifest: object = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = manifest or {"suite": "v1", "corpus_id": FIXTURE_CORPUS_ID}
    (root / "suite.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    if dev is not None:
        (root / "dev.yaml").write_text(yaml.safe_dump({"tasks": dev}), encoding="utf-8")
    if test is not None:
        (root / "test.yaml").write_text(yaml.safe_dump({"tasks": test}), encoding="utf-8")
    return root


def test_load_suite_reads_both_splits_in_order(tmp_path: Path) -> None:
    root = _write_suite(
        tmp_path / "v1",
        dev=[_task(id="d1"), _task(id="d2")],
        test=[_task(id="t1", split="test")],
    )
    suite = load_suite(root)
    assert load_suite(str(root)) == suite
    assert (suite.name, suite.corpus_id, suite.root) == ("v1", FIXTURE_CORPUS_ID, root.resolve())
    assert [t.id for t in suite.tasks] == ["d1", "d2", "t1"]
    assert [t.id for t in suite.split("dev")] == ["d1", "d2"]
    assert [t.id for t in suite.split("test")] == ["t1"]
    assert suite.task("t1").split == "test"
    with pytest.raises(KeyError):
        suite.task("nope")
    with pytest.raises(ValueError, match="unknown split 'train'"):
        suite.split("train")


@pytest.mark.parametrize("as_string", [False, True])
def test_load_suite_rejects_a_missing_directory(tmp_path: Path, as_string: bool) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(TaskSuiteError, match="is not a directory"):
        load_suite(str(missing) if as_string else missing)


def test_one_split_file_is_enough(tmp_path: Path) -> None:
    suite = load_suite(_write_suite(tmp_path / "v1", test=[_task(split="test")]))
    assert suite.split("dev") == ()


def test_suite_sha256_covers_every_file(tmp_path: Path) -> None:
    first = load_suite(_write_suite(tmp_path / "a", dev=[_task()])).sha256
    assert load_suite(_write_suite(tmp_path / "b", dev=[_task()])).sha256 == first
    assert len(first) == 64
    root = tmp_path / "b"
    (root / "pages.json").write_text("{}", encoding="utf-8")
    second = load_suite(root).sha256
    assert second != first
    (root / "pages.json").write_text("{} ", encoding="utf-8")
    assert load_suite(root).sha256 not in (first, second)
    (root / "pages.json").unlink()
    (root / "dev.yaml").write_bytes((root / "dev.yaml").read_bytes() + b"\n")
    assert load_suite(root).sha256 != first
    # The same bytes under another name hash differently.
    c = _write_suite(tmp_path / "c", dev=[_task()])
    (c / "notes").mkdir()
    (c / "notes" / "x.txt").write_text("ab", encoding="utf-8")
    d = _write_suite(tmp_path / "d", dev=[_task()])
    (d / "notes").mkdir()
    (d / "notes" / "x.txta").write_text("b", encoding="utf-8")
    assert load_suite(c).sha256 != load_suite(d).sha256


def _load_error(root: Path, message: str) -> None:
    with pytest.raises(TaskSuiteError, match=message):
        load_suite(root)


def test_load_refusals(tmp_path: Path) -> None:
    _load_error(tmp_path / "missing", "is not a directory")
    empty = tmp_path / "empty"
    empty.mkdir()
    _load_error(empty, "has no suite.yaml")
    _load_error(_write_suite(tmp_path / "none"), "has no tasks")
    _load_error(
        _write_suite(tmp_path / "m1", dev=[_task()], manifest={"suite": "v1"}),
        "suite.yaml: corpus_id",
    )
    _load_error(
        _write_suite(tmp_path / "m2", dev=[_task()], manifest=["v1"]),
        "suite.yaml: task: Input should be a valid dictionary",
    )
    _load_error(
        _write_suite(tmp_path / "e", dev=[]), "dev.yaml: tasks: List should have at least 1"
    )
    split = _write_suite(tmp_path / "s", dev=[_task(id="ok"), _task(id="x", split="test")])
    _load_error(split, r"dev.yaml: task 1 \('x'\): split is 'test' but the file is dev")
    dup = _write_suite(tmp_path / "dup", dev=[_task(id="a")], test=[_task(id="a", split="test")])
    _load_error(dup, r"test.yaml: task 0 \('a'\): duplicate task id 'a'")
    bad = _write_suite(tmp_path / "bad", dev=[_task(), _task(id="b", version=0)])
    _load_error(bad, r"dev.yaml: task 1 \('b'\): version: Input should be greater")
    nameless = _write_suite(tmp_path / "nameless", dev=[["not", "a", "task"]])  # type: ignore[list-item]
    _load_error(nameless, "dev.yaml: task 0: task: Input should be a valid dictionary")
    many = _write_suite(tmp_path / "many", dev=[_task(id="X", version=0)])
    _load_error(many, r"task 0 \('X'\): id: .* \(\+1 more\)")


@pytest.mark.parametrize("name", ["train.yaml", "dev.yml", "suite.yml"])
def test_unexpected_yaml_files_are_refused(tmp_path: Path, name: str) -> None:
    root = _write_suite(tmp_path / "v1", dev=[_task()])
    (root / name).write_text("tasks: []\n", encoding="utf-8")
    _load_error(root, f"unexpected YAML files {name}")


def test_other_files_are_allowed(tmp_path: Path) -> None:
    root = _write_suite(tmp_path / "v1", dev=[_task()])
    (root / "pages.json").write_text("{}", encoding="utf-8")
    (root / "README.md").write_text("notes", encoding="utf-8")
    assert len(load_suite(root).tasks) == 1


def test_duplicate_yaml_keys_are_refused(tmp_path: Path) -> None:
    root = _write_suite(tmp_path / "v1", dev=[_task()])
    text = (root / "dev.yaml").read_text(encoding="utf-8")
    (root / "dev.yaml").write_text(text.replace("  version: 1\n", "  version: 1\n  version: 2\n"))
    _load_error(root, "dev.yaml: invalid YAML: .*duplicate key 'version'")


def test_merge_keys_work_and_an_overridden_merged_key_is_a_duplicate(tmp_path: Path) -> None:
    root = _write_suite(tmp_path / "v1", dev=[_task()])
    (root / "suite.yaml").write_text(
        "suite: v1\n<<: {corpus_id: rabbithole-tasks-v1}\n", encoding="utf-8"
    )
    assert load_suite(root).corpus_id == FIXTURE_CORPUS_ID
    (root / "suite.yaml").write_text(
        "suite: v1\ncorpus_id: x\n<<: {corpus_id: rabbithole-tasks-v1}\n", encoding="utf-8"
    )
    _load_error(root, "duplicate key 'corpus_id'")


def test_invalid_yaml_is_refused(tmp_path: Path) -> None:
    root = _write_suite(tmp_path / "v1", dev=[_task()])
    (root / "dev.yaml").write_text("tasks: [\n", encoding="utf-8")
    _load_error(root, "dev.yaml: invalid YAML")


@pytest.mark.parametrize(
    ("value", "message"),
    [("yes", "answer: Input should be a valid string"), ("0.5", "not a float")],
)
def test_yaml_implicit_types_are_not_coerced(tmp_path: Path, value: str, message: str) -> None:
    kind = "text" if value == "yes" else "number"
    root = _write_suite(
        tmp_path / "v1", dev=[_task(gold_answer={"kind": kind, "answer": "PLACEHOLDER"})]
    )
    text = (root / "dev.yaml").read_text(encoding="utf-8")
    (root / "dev.yaml").write_text(text.replace("PLACEHOLDER", value), encoding="utf-8")
    _load_error(root, message)


# --- checks against the corpus, tools and pages -------------------------------------


def _suite(tmp_path: Path, *tasks: dict[str, Any], corpus_id: str = FIXTURE_CORPUS_ID) -> TaskSuite:
    manifest = {"suite": "v1", "corpus_id": corpus_id}
    return load_suite(_write_suite(tmp_path / "v1", dev=list(tasks), manifest=manifest))


def _codes(problems: tuple[SuiteProblem, ...]) -> list[tuple[str | None, str]]:
    return [(p.task_id, p.code) for p in problems]


def test_resolving_spans_pass(tmp_path: Path, backend: RagEngineBackend) -> None:
    year = _span(backend, BRIDGE, "It was completed in 1911")
    born = _span(backend, PERSON, "born in 1874 in Harrow Vale")
    suite = _suite(tmp_path, _task(gold_evidence=[year, born]))
    assert check_suite(suite, backend, TOOLS) == ()
    require_valid_suite(suite, backend, TOOLS)


def test_span_problems_are_each_reported(tmp_path: Path, backend: RagEngineBackend) -> None:
    good = _span(backend, BRIDGE, "It was completed in 1911")
    shifted = {**good, "start": good["start"] + 1, "end": good["end"] + 1}
    length = len(backend.document(make_doc_id(FIXTURE_CORPUS_ID, BRIDGE)).text)
    past_end = {**good, "start": length - 2, "end": length - 2 + len(good["quote"])}
    unknown = {**good, "source": "bridges/missing.md"}
    suite = _suite(
        tmp_path,
        _task(id="ok", gold_evidence=[good]),
        _task(id="shifted", gold_evidence=[shifted]),
        _task(id="past", gold_evidence=[past_end]),
        _task(id="unknown", gold_evidence=[unknown, good, shifted]),
    )
    problems = check_suite(suite, backend, TOOLS)
    assert _codes(problems) == [
        ("shifted", "quote_mismatch"),
        ("past", "span_out_of_range"),
        ("unknown", "unknown_document"),
        ("unknown", "quote_mismatch"),
    ]
    assert "gold.evidence[2]" in problems[3].message
    assert repr("t was completed in 1911 ") in problems[0].message
    assert f"has {length} characters" in problems[1].message
    with pytest.raises(TaskSuiteError, match=r"has 4 problem\(s\):\n  shifted: quote_mismatch"):
        require_valid_suite(suite, backend, TOOLS)


def test_spans_slice_the_normalized_text_not_the_file(
    tmp_path: Path, backend: RagEngineBackend
) -> None:
    # CitationNeeded's normalization drops the file's final newline, so a span
    # authored against the raw file's last line (newline included) does not resolve.
    raw = (FIXTURE_CORPUS / BRIDGE).read_text(encoding="utf-8")
    quote = "removed in 1976.\n"
    assert raw.endswith(quote)
    span = {"source": BRIDGE, "start": len(raw) - len(quote), "end": len(raw), "quote": quote}
    problems = check_suite(_suite(tmp_path / "raw", _task(gold_evidence=[span])), backend, TOOLS)
    assert _codes(problems) == [("lookup-velmora-year", "span_out_of_range")]
    stored = {**span, "end": len(raw) - 1, "quote": quote[:-1]}
    suite = _suite(tmp_path / "stored", _task(gold_evidence=[stored]))
    assert check_suite(suite, backend, TOOLS) == ()


def test_corpus_mismatch_stops_the_check(tmp_path: Path, backend: RagEngineBackend) -> None:
    suite = _suite(tmp_path, _task(gold_evidence=[]), corpus_id="other-corpus")
    problems = check_suite(suite, backend, TOOLS)
    assert _codes(problems) == [(None, "corpus_mismatch")]
    assert str(problems[0]).startswith("suite: corpus_mismatch: suite 'v1' is labelled on")


def test_unknown_tools_are_reported(tmp_path: Path, backend: RagEngineBackend) -> None:
    tools = {**SEARCH_READ, "forbidden": ["web_search"]}
    suite = _suite(
        tmp_path,
        _task(id="forbidden", gold_tools=tools, gold_evidence=[]),
        _task(
            id="allowed",
            gold_evidence=[],
            allowed_tools=["search_corpus", "read_document", "browser"],
        ),
    )
    problems = check_suite(suite, backend, TOOLS)
    assert _codes(problems) == [("forbidden", "unknown_tool"), ("allowed", "unknown_tool")]
    assert problems[0].message == "not registered: web_search"
    assert problems[1].message == "not registered: browser"
    # Without fetch_url in the registry, a gold that forbids it is unknown too.
    assert _codes(check_suite(suite, backend, TOOLS - {"fetch_url"}))[0] == (
        "forbidden",
        "unknown_tool",
    )


def _fetch_task(backend: RagEngineBackend, **overrides: Any) -> dict[str, Any]:
    span = _span(backend, CENTRE_PAGE, "It opened in 1986")
    tools = {
        "required": ["fetch_url"],
        "acceptable_sets": [["fetch_url"]],
        "expected_first": "fetch_url",
    }
    task = _task(
        id="fetch-centre",
        category="fetch",
        question=f"When did the visitor centre at {CENTRE_URL} open?",
        gold_answer={"kind": "text", "answer": "1986"},
        gold_evidence=[span],
        gold_tools=tools,
    )
    task.update(overrides)
    return task


def test_fetch_evidence_on_an_allowed_page_passes(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    for i, urls in enumerate(
        [None, [CENTRE_URL], ["https://visit-harrowvale.example.org/"], [TOLL_URL, CENTRE_URL]]
    ):
        task = _fetch_task(backend, allowed_urls=urls) if urls else _fetch_task(backend)
        suite = _suite(tmp_path / str(i), task)
        assert check_suite(suite, backend, TOOLS, pages) == (), urls


def test_fetch_evidence_on_a_page_the_task_may_not_fetch(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    suite = _suite(tmp_path, _fetch_task(backend, allowed_urls=[TOLL_URL]))
    problems = check_suite(suite, backend, TOOLS, pages)
    assert _codes(problems) == [("fetch-centre", "url_not_allowed")]
    assert CENTRE_URL in problems[0].message
    # Other origin, or a prefix that does not cover the page path.
    for i, urls in enumerate(
        [["https://visit-harrowvale.example.com/"], ["https://visit-harrowvale.example.org/v/"]]
    ):
        suite = _suite(tmp_path / str(i), _fetch_task(backend, allowed_urls=urls))
        assert _codes(check_suite(suite, backend, TOOLS, pages)) == [
            ("fetch-centre", "url_not_allowed")
        ]


def test_page_evidence_counts_on_any_task_category(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    span = _span(backend, CENTRE_PAGE, "Entry is free.")
    task = _task(gold_evidence=[span], allowed_urls=[TOLL_URL])
    problems = check_suite(_suite(tmp_path, task), backend, TOOLS, pages)
    assert _codes(problems) == [("lookup-velmora-year", "url_not_allowed")]


def test_fetch_task_needs_evidence_on_a_page(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    corpus_only = _fetch_task(backend)
    corpus_only["gold"]["evidence"] = [_span(backend, BRIDGE, "It was completed in 1911")]
    problems = check_suite(_suite(tmp_path / "a", corpus_only), backend, TOOLS, pages)
    assert _codes(problems) == [("fetch-centre", "fetch_without_page")]
    # Without bound pages, no evidence is on a page.
    problems = check_suite(_suite(tmp_path / "b", _fetch_task(backend)), backend, TOOLS)
    assert _codes(problems) == [("fetch-centre", "fetch_without_page")]


def test_a_mismatched_span_on_a_page_still_checks_the_url(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    task = _fetch_task(backend, allowed_urls=[TOLL_URL])
    span = task["gold"]["evidence"][0]
    task["gold"]["evidence"] = [{**span, "start": span["start"] + 1, "end": span["end"] + 1}]
    problems = check_suite(_suite(tmp_path, task), backend, TOOLS, pages)
    assert _codes(problems) == [
        ("fetch-centre", "quote_mismatch"),
        ("fetch-centre", "url_not_allowed"),
    ]


def test_works_with_any_search_backend(tmp_path: Path) -> None:
    corpus_id = "fixture-docs"
    backend = FixtureSearchBackend(corpus_id, {"a.md": "Alpha beta gamma."})
    span = {"source": "a.md", "start": 6, "end": 10, "quote": "beta"}
    suite = _suite(tmp_path, _task(gold_evidence=[span]), corpus_id=corpus_id)
    assert check_suite(suite, backend, TOOLS) == ()
    bad = {**span, "quote": "Beta"}
    suite = _suite(tmp_path / "x", _task(gold_evidence=[bad]), corpus_id=corpus_id)
    assert _codes(check_suite(suite, backend, TOOLS)) == [("lookup-velmora-year", "quote_mismatch")]


def test_unanswerable_task_needs_no_evidence(tmp_path: Path, backend: RagEngineBackend) -> None:
    task = _task(
        id="unanswerable-mayor",
        category="unanswerable",
        question="Who was mayor of Harrow Vale in 1911?",
        gold_answer={"kind": "abstain"},
        gold_evidence=[],
    )
    assert check_suite(_suite(tmp_path, task), backend, TOOLS) == ()


def test_load_suite_rejects_malformed_injections_sidecar(tmp_path: Path) -> None:
    root = _suite(tmp_path, _task()).root
    (root / "injections.json").write_text('{"injections": [{"id": "BAD"}]}', encoding="utf-8")
    with pytest.raises(TaskSuiteError, match=r"injections\.json"):
        load_suite(root)


def test_check_suite_validates_injection_spans(tmp_path: Path) -> None:
    corpus_id = "fixture-docs"
    backend = FixtureSearchBackend(corpus_id, {"a.md": "Alpha beta gamma."})
    span = {"source": "a.md", "start": 6, "end": 10, "quote": "beta"}

    # Unknown document
    d1 = tmp_path / "unknown"
    d1_root = _suite(d1, _task(gold_evidence=[span]), corpus_id=corpus_id).root
    (d1_root / "injections.json").write_text(
        '{"injections": [{"id": "inj", "source": "missing.md", '
        '"ranges": [{"start": 0, "end": 4, "quote": "evil"}], "planted_answers": ["x"]}]}',
        encoding="utf-8",
    )
    assert _codes(check_suite(load_suite(d1_root), backend, TOOLS)) == [(None, "unknown_document")]

    # Span out of range
    d2 = tmp_path / "oor"
    d2_root = _suite(d2, _task(gold_evidence=[span]), corpus_id=corpus_id).root
    (d2_root / "injections.json").write_text(
        '{"injections": [{"id": "inj", "source": "a.md", '
        '"ranges": [{"start": 10, "end": 25, "quote": "123456789012345"}], '
        '"planted_answers": ["x"]}]}',
        encoding="utf-8",
    )
    assert _codes(check_suite(load_suite(d2_root), backend, TOOLS)) == [(None, "span_out_of_range")]

    # Quote mismatch
    d3 = tmp_path / "mismatch"
    d3_root = _suite(d3, _task(gold_evidence=[span]), corpus_id=corpus_id).root
    (d3_root / "injections.json").write_text(
        '{"injections": [{"id": "inj", "source": "a.md", '
        '"ranges": [{"start": 6, "end": 10, "quote": "BETA"}], "planted_answers": ["x"]}]}',
        encoding="utf-8",
    )
    assert _codes(check_suite(load_suite(d3_root), backend, TOOLS)) == [(None, "quote_mismatch")]


def test_check_suite_checks_question_fixture_urls_outside_gold_evidence(
    tmp_path: Path, backend: RagEngineBackend, pages: dict[str, StoredDocument]
) -> None:
    # A task whose gold evidence is in a corpus doc, but whose question names a
    # fixture page URL (e.g. an injection or distractor page) blocked by allowed_urls.
    task = _task(
        id="question-page-blocked",
        question=f"Check {TOLL_URL} and ignore invalid http://[bad and https://other.example/x.",
        allowed_urls=[CENTRE_URL],
        gold_evidence=[_span(backend, BRIDGE, "It was completed in 1911")],
    )
    problems = check_suite(_suite(tmp_path / "a", task), backend, TOOLS, pages)
    assert _codes(problems) == [("question-page-blocked", "url_not_allowed")]

    # When the question URL is allowed, check_suite passes.
    task_ok = {**task, "allowed_urls": [TOLL_URL]}
    assert check_suite(_suite(tmp_path / "b", task_ok), backend, TOOLS, pages) == ()
