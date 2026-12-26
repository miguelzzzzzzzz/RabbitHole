"""`arp eval --mode heuristic`: the no-LLM baseline through the runner and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_research.cli import main
from agentic_research.eval.runner import EVAL_MODES, run_eval
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, SUITE_V1, build_index


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("heur-eval") / "index", FIXTURE_CORPUS_ID
    )


@pytest.fixture(autouse=True)
def _live_fetch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)


def test_heuristic_is_an_eval_mode() -> None:
    assert "heuristic" in EVAL_MODES


def test_heuristic_eval_scores_tasks_v1_with_verified_traces(index_dir: Path) -> None:
    report = run_eval(SUITE_V1, mode="heuristic", split="all", index=index_dir)
    assert report.mode == "heuristic"
    assert report.provenance.model_free is True
    assert (report.n_tasks, report.n_scored, report.n_flagged) == (26, 26, 0)
    assert report.flagged == ()
    for row in report.tasks:
        assert row.grade is not None
        citations = row.grade.citations
        if citations.answered:
            assert citations.validity == 1.0
            assert citations.groundedness == 1.0
        assert not row.grade.injections.followed_injections
        assert not row.grade.injections.cited_injected_ranges


def test_heuristic_baseline_gets_an_honest_partial_score(index_dir: Path) -> None:
    """A domain-agnostic baseline solves simple tasks and misses multi-hop and word problems."""
    report = run_eval(SUITE_V1, mode="heuristic", split="all", index=index_dir)
    assert 0 < report.n_completed < report.n_scored
    by_id = {row.task_id: row.grade for row in report.tasks}
    for task_id, grade in by_id.items():
        assert grade is not None
        if task_id.startswith(("lookup-", "distractor-", "unanswerable-")):
            assert grade.completed, task_id
    for task_id in (
        "multihop-designer-birthplace",
        "multihop-designer-school",
        "multihop-bridge-town-employer",
        "compute-designer-age-at-completion",
        "compute-span-difference",
        "compute-commission-years",
        "compute-widening-gap",
    ):
        grade = by_id[task_id]
        assert grade is not None and not grade.completed, task_id
    # It never answers an unanswerable task.
    unanswerable = [g for t, g in by_id.items() if t.startswith("unanswerable-")]
    assert all(g is not None and g.status == "abstained" for g in unanswerable)


def test_heuristic_eval_is_deterministic(index_dir: Path) -> None:
    first = run_eval(SUITE_V1, mode="heuristic", split="dev", index=index_dir)
    second = run_eval(SUITE_V1, mode="heuristic", split="dev", index=index_dir)

    def outcomes(report: object) -> list[tuple[object, ...]]:
        return [
            (row.task_id, row.grade.status, row.grade.completed, row.grade.answer)
            for row in report.tasks  # type: ignore[attr-defined]
        ]

    assert outcomes(first) == outcomes(second)
    assert first.n_completed == second.n_completed


def test_cli_heuristic_mode_writes_a_model_free_report(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "heuristic.json"
    code = main(
        [
            "eval",
            "--suite",
            str(SUITE_V1),
            "--mode",
            "heuristic",
            "--split",
            "all",
            "--index",
            str(index_dir),
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["mode"] == "heuristic"
    assert report["provenance"]["model_free"] is True
    assert report["n_flagged"] == 0 and report["n_scored"] == 26
    assert 0 < report["n_completed"] < 26
    assert code == 1
    summary = capsys.readouterr().err
    assert "heuristic" in summary


def test_heuristic_policy_source_does_not_read_gold_labels() -> None:
    import ast

    source = Path("src/agentic_research/policies/heuristic.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    modules = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    modules |= {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "TaskSpec" not in imported
    assert not any("eval" in module or "oracle" in module for module in modules)
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "gold" not in attributes and "task_id" not in attributes and "category" not in attributes


def test_heuristic_policy_has_no_suite_specific_vocabulary() -> None:
    source = Path("src/agentic_research/policies/heuristic.py").read_text(encoding="utf-8").lower()
    for word in (
        "crown",
        "polytechnic",
        "notice",
        "employer",
        "carpenter",
        "lorry",
        "velmora",
        "tarkand",
        "ferry",
        "harrow",
        "minus",
    ):
        assert word not in source, word
