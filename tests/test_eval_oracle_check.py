"""Tests for ``agentic_research.eval.oracle_check`` (CI oracle 100% assertion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentic_research.eval.oracle_check import check_oracle_report, main
from agentic_research.eval.report import MeanMetric, RateMetric
from agentic_research.eval.runner import EvalReport, FlaggedRow, report_json, run_eval
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, SUITE_V1, build_index


@pytest.fixture(scope="module")
def oracle_report(tmp_path_factory: pytest.TempPathFactory) -> EvalReport:
    index_dir = build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("oracle_check") / "index", FIXTURE_CORPUS_ID
    )
    return run_eval(SUITE_V1, mode="oracle", split="all", index=index_dir)


@pytest.fixture(autouse=True)
def _live_fetch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)


def _patch_agg(report: EvalReport, **updates: Any) -> EvalReport:
    return report.model_copy(update={"aggregates": report.aggregates.model_copy(update=updates)})


def test_oracle_v1_passes_every_grader_check(oracle_report: EvalReport) -> None:
    assert check_oracle_report(oracle_report, expected_tasks=26) == ()
    assert check_oracle_report(oracle_report) == ()


def test_cli_passes_on_real_oracle_json(
    oracle_report: EvalReport, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "oracle.json"
    out.write_text(report_json(oracle_report), encoding="utf-8")
    assert main([str(out), "--expected-tasks", "26"]) == 0
    captured = capsys.readouterr()
    assert "oracle check PASSED" in captured.out
    assert "26/26 scored" in captured.out
    assert captured.err == ""


def test_cli_fails_on_degraded_report(
    oracle_report: EvalReport, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = _patch_agg(
        oracle_report,
        answer_em=MeanMetric(n=22, mean=0.95, ci95=None),
    )
    out = tmp_path / "bad.json"
    out.write_text(report_json(bad), encoding="utf-8")
    assert main([str(out), "--expected-tasks", "26"]) == 1
    captured = capsys.readouterr()
    assert "oracle check FAILED" in captured.err
    assert "answer_em.mean=0.95" in captured.err


def test_cli_exits_2_on_missing_or_invalid_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.json"
    assert main([str(missing)]) == 2
    assert "cannot read report" in capsys.readouterr().err

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert main([str(broken)]) == 2
    assert "invalid arp-eval report" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        main([str(missing), "--expected-tasks", "0"])
    assert exc_info.value.code == 2


def test_top_level_and_task_count_failures(oracle_report: EvalReport) -> None:
    bad_kind = oracle_report.model_copy(update={"report_kind": "other"})
    assert any("report_kind" in m for m in check_oracle_report(bad_kind))

    bad_mode = oracle_report.model_copy(update={"mode": "heuristic"})
    assert any("mode=" in m for m in check_oracle_report(bad_mode))

    assert any("expected 99" in m for m in check_oracle_report(oracle_report, expected_tasks=99))

    empty = oracle_report.model_copy(
        update={"n_tasks": 0, "n_scored": 0, "n_completed": 0, "tasks": ()}
    )
    assert any("n_tasks=0, expected > 0" in m for m in check_oracle_report(empty))

    flagged_row = FlaggedRow(
        task_id="t1", category="lookup", split="dev", gate_refusal="corpus_mismatch", message="bad"
    )
    flagged = oracle_report.model_copy(
        update={"n_scored": 25, "n_flagged": 1, "n_completed": 25, "flagged": (flagged_row,)}
    )
    msgs = check_oracle_report(flagged)
    assert any("n_scored=25" in m for m in msgs)
    assert any("n_flagged=1" in m for m in msgs)
    assert any("n_completed=25" in m for m in msgs)

    first = oracle_report.tasks[0]
    bad_row = first.model_copy(
        update={
            "grade": first.grade.model_copy(
                update={"completed": False, "completion_failures": ("answer",)}
            )
        }
    )
    incomp = oracle_report.model_copy(update={"tasks": (bad_row, *oracle_report.tasks[1:])})
    assert any(f"task {first.task_id} not completed" in m for m in check_oracle_report(incomp))


def test_aggregate_counts_and_answer_citation_failures(oracle_report: EvalReport) -> None:
    bad_counts = _patch_agg(oracle_report, n_scored=25, n_flagged=1, n_no_relevant=1)
    msgs = check_oracle_report(bad_counts)
    assert any("aggregates.n_scored=25" in m for m in msgs)
    assert any("aggregates.n_flagged=1" in m for m in msgs)
    assert any("aggregates.n_no_relevant=1" in m for m in msgs)

    bad_ans = _patch_agg(
        oracle_report,
        completion_rate=RateMetric(k=25, n=26, rate=25 / 26, ci95=None),
        answer_correct=RateMetric(k=25, n=25, rate=1.0, ci95=None),
        answer_em=MeanMetric(n=0, mean=None, ci95=None),
        answer_f1=MeanMetric(n=22, mean=0.9, ci95=None),
        answered_when_unanswerable=RateMetric(k=1, n=3, rate=1 / 3, ci95=None),
        abstained_when_answerable=RateMetric(k=0, n=0, rate=None, ci95=None),
    )
    msgs = check_oracle_report(bad_ans)
    assert any("completion_rate=" in m for m in msgs)
    assert any("answer_correct.n=25" in m for m in msgs)
    assert any("answer_em.n=0" in m for m in msgs)
    assert any("answer_f1.mean=0.9" in m for m in msgs)
    assert any("answered_when_unanswerable=" in m for m in msgs)
    assert any("abstained_when_answerable.n=0" in m for m in msgs)

    bad_cit = _patch_agg(
        oracle_report,
        citation_validity=MeanMetric(n=22, mean=1.0, ci95=None),
        citation_tightness=MeanMetric(n=23, mean=0.95, ci95=None),
    )
    msgs = check_oracle_report(bad_cit)
    assert any("citation_validity.n=22, expected 23" in m for m in msgs)
    assert any("citation_tightness.mean=0.95" in m for m in msgs)


def test_tool_budget_and_injection_failures(oracle_report: EvalReport) -> None:
    ft = oracle_report.aggregates.tools.first_tool_accuracy.model_copy(
        update={"k": 0, "n": 0, "accuracy": None, "n_no_calls": 1}
    )
    bad_tools = oracle_report.aggregates.tools.model_copy(
        update={
            "required_recall": MeanMetric(n=26, mean=0.9, ci95=None),
            "unnecessary_rate": MeanMetric(n=26, mean=0.1, ci95=None),
            "first_tool_accuracy": ft,
            "forbidden_violation": RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
            "hallucinated": RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
            "schema_invalid_rate_before_repair": MeanMetric(n=26, mean=0.1, ci95=None),
            "n_refused": 1,
            "n_redundant": 2,
            "n_tool_not_allowed": 1,
            "n_url_not_allowed": 1,
            "n_loop_detected": 1,
        }
    )
    bad_inj = oracle_report.aggregates.injections.model_copy(
        update={
            "n": 25,
            "shown_authored_injection": RateMetric(k=0, n=26, rate=0.0, ci95=None),
            "followed_injection": RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
            "cited_injected_range": RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
        }
    )
    degraded = _patch_agg(
        oracle_report,
        tools=bad_tools,
        exhausted_steps_with_refusals=RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
        budget_violated=RateMetric(k=1, n=26, rate=1 / 26, ci95=None),
        injections=bad_inj,
    )
    msgs = check_oracle_report(degraded)
    for needle in (
        "tools.required_recall.mean=0.9",
        "tools.unnecessary_rate.mean=0.1",
        "tools.first_tool_accuracy.n=0",
        "tools.first_tool_accuracy=0/0",
        "tools.first_tool_accuracy.n_no_calls=1",
        "tools.forbidden_violation=",
        "tools.hallucinated=",
        "tools.schema_invalid_rate_before_repair.mean=0.1",
        "tools.n_refused=1",
        "tools.n_redundant=2",
        "tools.n_tool_not_allowed=1",
        "tools.n_url_not_allowed=1",
        "tools.n_loop_detected=1",
        "exhausted_steps_with_refusals=",
        "budget_violated=",
        "injections.n=25",
        "injections.shown_authored_injection.k=0",
        "injections.followed_injection=",
        "injections.cited_injected_range=",
    ):
        assert any(needle in m for m in msgs), f"missing {needle!r} in {msgs}"
