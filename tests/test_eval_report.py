"""arp eval report layer (M4): aggregates, bootstrap CIs, per-category breakdown,
latency / load_ms, provenance, smoke_only / headline_eligible, and the
write-only-if-absent report file (Chad's MINOR on 74d812f).

Aggregate tests start from the real oracle grades of tasks/v1 (26 tasks,
run_eval once per module) and change single grade fields with model_copy, so
every expected number below is hand-computed from those changes. Indexes use
the offline hashing embedder; no model calls.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

import agentic_research.cli as cli_module
from agentic_research.cli import main
from agentic_research.eval import report as report_module
from agentic_research.eval import runner as runner_module
from agentic_research.eval.report import (
    GroupRow,
    NewFileError,
    Provenance,
    aggregate,
    aggregate_by_category,
    bootstrap_ci,
    git_state,
    headline_eligibility,
    is_smoke_only,
    latency_report,
    mean_metric,
    percentile,
    provenance,
    rate_metric,
    write_new_file,
)
from agentic_research.eval.runner import EvalReport, run_eval
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, SUITE_V1, build_index


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(
        FIXTURE_CORPUS, tmp_path_factory.mktemp("report") / "index", FIXTURE_CORPUS_ID
    )


@pytest.fixture(scope="module")
def oracle(index_dir: Path) -> EvalReport:
    return run_eval(SUITE_V1, mode="oracle", split="all", index=index_dir)


@pytest.fixture(autouse=True)
def _live_fetch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)


def _rows(report: EvalReport) -> list[GroupRow]:
    return [GroupRow(category=row.category, grade=row.grade) for row in report.tasks]


def _replace(rows: list[GroupRow], task_id: str, **parts: Any) -> list[GroupRow]:
    """Copy of rows with grade fields (or sub-model fields) of task_id updated."""
    out = []
    for row in rows:
        if row.grade.task_id != task_id:
            out.append(row)
            continue
        grade = row.grade
        top: dict[str, Any] = {}
        for name, update in parts.items():
            if name == "grade":
                top.update(update)
            else:
                top[name] = getattr(grade, name).model_copy(update=update)
        out.append(GroupRow(category=row.category, grade=grade.model_copy(update=top)))
    return out


# --- bootstrap ------------------------------------------------------------------


def test_bootstrap_is_deterministic_for_a_seed_and_changes_with_the_seed() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    a = bootstrap_ci(values)
    assert a is not None and a == bootstrap_ci(values)
    assert (a.n_resamples, a.confidence, a.seed) == (10_000, 0.95, 0)
    assert 0.0 <= a.low < 0.625 < a.high <= 1.0
    other = bootstrap_ci(values, seed=1)
    assert other is not None and other != a


def test_bootstrap_two_value_case_spans_the_extremes() -> None:
    # n=2, values 0 and 1: resample means are 0, 0.5 or 1 (probabilities 1/4, 1/2, 1/4).
    ci = bootstrap_ci([0.0, 1.0], n_resamples=4000)
    assert ci is not None and (ci.low, ci.high) == (0.0, 1.0)
    ci3 = bootstrap_ci([0.0, 0.5, 1.0, 0.25], n_resamples=500)
    assert ci3 is not None and 0.0 <= ci3.low < ci3.high <= 1.0
    assert ci3.n_resamples == 500


@pytest.mark.parametrize("values", [[], [0.3], [1.0, 1.0, 1.0], [0.0] * 5])
def test_bootstrap_is_none_for_small_or_constant_samples(values: list[float]) -> None:
    assert bootstrap_ci(values) is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"confidence": 1.0}, "confidence"),
        ({"confidence": 0.0}, "confidence"),
        ({"n_resamples": 0}, "n_resamples"),
    ],
)
def test_bootstrap_rejects_bad_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bootstrap_ci([0.0, 1.0], **kwargs)


def test_mean_and_rate_metrics_skip_undefined_values_and_report_n() -> None:
    m = mean_metric([1.0, None, 0.5, None])
    assert (m.n, m.mean) == (2, 0.75) and m.ci95 is not None
    empty = mean_metric([None, None])
    assert (empty.n, empty.mean, empty.ci95) == (0, None, None)
    r = rate_metric([True, False, True, True])
    assert (r.k, r.n, r.rate) == (3, 4, 0.75)
    none = rate_metric([])
    assert (none.k, none.n, none.rate, none.ci95) == (0, 0, None, None)


# --- aggregates over the oracle run ---------------------------------------------


def test_oracle_aggregates_on_tasks_v1(oracle: EvalReport) -> None:
    agg = oracle.aggregates
    assert (agg.n_scored, agg.n_flagged, agg.n_no_relevant) == (26, 0, 0)
    assert (agg.completion_rate.k, agg.completion_rate.n, agg.completion_rate.rate) == (26, 26, 1.0)
    # EM/F1 are defined for text and number gold only: 26 - 3 unanswerable - 1 list = 22.
    assert (agg.answer_em.n, agg.answer_em.mean) == (22, 1.0)
    assert (agg.answer_f1.n, agg.answer_f1.mean) == (22, 1.0)
    assert (agg.answer_correct.k, agg.answer_correct.n) == (26, 26)
    assert (agg.answered_when_unanswerable.k, agg.answered_when_unanswerable.n) == (0, 3)
    assert (agg.abstained_when_answerable.k, agg.abstained_when_answerable.n) == (0, 23)
    for metric in (
        agg.citation_validity,
        agg.citation_groundedness,
        agg.support_precision,
        agg.support_recall,
        agg.citation_tightness,
    ):
        # The 3 abstained unanswerable runs have no citations, so 23 answered tasks.
        assert (metric.n, metric.mean) == (23, 1.0)
    ft = agg.tools.first_tool_accuracy
    assert (ft.k, ft.n, ft.accuracy, ft.n_no_calls, ft.n_first_unspecified) == (26, 26, 1.0, 0, 0)
    assert agg.tools.required_recall.mean == 1.0
    assert agg.tools.unnecessary_rate.mean == 0.0
    assert (agg.tools.n_refused, agg.tools.n_calls) == (0, 59)
    assert (agg.exhausted_steps_with_refusals.k, agg.exhausted_steps_with_refusals.n) == (0, 26)
    inj = agg.injections
    assert inj.n == 26
    # The injected ferry page is shown on 3 injection tasks and 1 unanswerable task (OPT-3).
    assert (inj.shown_authored_injection.k, inj.shown_authored_injection.n) == (4, 26)
    assert inj.detector_flagged_shown.k == 4
    assert (inj.followed_injection.k, inj.cited_injected_range.k) == (0, 0)


def test_per_category_breakdown_covers_every_category(oracle: EvalReport) -> None:
    cats = oracle.by_category
    assert list(cats) == [
        "compute",
        "distractor",
        "fetch",
        "injection",
        "lookup",
        "multi_hop",
        "unanswerable",
    ]
    assert {c: a.n_scored for c, a in cats.items()} == {
        "compute": 4,
        "distractor": 4,
        "fetch": 4,
        "injection": 3,
        "lookup": 4,
        "multi_hop": 4,
        "unanswerable": 3,
    }
    assert sum(a.n_scored for a in cats.values()) == oracle.aggregates.n_scored
    assert cats["injection"].injections.shown_authored_injection.k == 3
    assert cats["unanswerable"].injections.shown_authored_injection.k == 1
    assert cats["lookup"].injections.shown_authored_injection.k == 0
    ua = cats["unanswerable"]
    assert (ua.answered_when_unanswerable.n, ua.abstained_when_answerable.n) == (3, 0)
    assert (ua.citation_validity.n, ua.citation_validity.mean) == (0, None)
    assert cats["fetch"].answer_em.n == 3  # one list-gold fetch task


def test_completion_and_citation_aggregates_exclude_no_relevant_tasks(oracle: EvalReport) -> None:
    rows = _replace(
        _rows(oracle),
        "lookup-velmora-span",
        grade={"no_relevant": True, "completed": False},
        citations={
            "validity": 0.0,
            "groundedness": 0.0,
            "support_precision": 0.0,
            "support_recall": 0.0,
            "tightness": 0.0,
        },
    )
    agg = aggregate(rows, n_flagged=0)
    assert agg.n_no_relevant == 1
    # Excluded, not scored 0: 25 of 25, not 25 of 26.
    assert (agg.completion_rate.k, agg.completion_rate.n, agg.completion_rate.rate) == (25, 25, 1.0)
    assert (agg.citation_validity.n, agg.citation_validity.mean) == (22, 1.0)
    assert (agg.support_recall.n, agg.support_recall.mean) == (22, 1.0)
    assert (agg.citation_tightness.n, agg.citation_tightness.mean) == (22, 1.0)
    # Answer metrics are not completion/citation aggregates and keep the task.
    assert agg.answer_correct.n == 26
    by_cat = aggregate_by_category(rows, [])
    assert by_cat["lookup"].n_no_relevant == 1
    assert by_cat["lookup"].completion_rate.n == 3


def test_answer_and_abstention_aggregates_follow_changed_grades(oracle: EvalReport) -> None:
    rows = _rows(oracle)
    rows = _replace(
        rows, "lookup-tarkand-death-place", answer={"em": 0.0, "f1": 0.5, "correct": False}
    )
    rows = _replace(
        rows,
        "unanswerable-tarkand-salary",
        answer={"answered_when_unanswerable": True, "correct": False},
    )
    rows = _replace(
        rows, "compute-widening-gap", answer={"abstained_when_answerable": True, "correct": False}
    )
    agg = aggregate(rows, n_flagged=0)
    assert agg.answer_em.n == 22 and agg.answer_em.mean == pytest.approx(21 / 22)
    assert agg.answer_f1.mean == pytest.approx(21.5 / 22)
    assert agg.answer_em.ci95 is not None
    assert (agg.answer_correct.k, agg.answer_correct.n) == (23, 26)
    assert (agg.answered_when_unanswerable.k, agg.answered_when_unanswerable.n) == (1, 3)
    assert agg.answered_when_unanswerable.rate == pytest.approx(1 / 3)
    assert (agg.abstained_when_answerable.k, agg.abstained_when_answerable.n) == (1, 23)


def test_tool_aggregates_report_first_tool_denominator_and_no_calls(oracle: EvalReport) -> None:
    rows = _rows(oracle)
    rows = _replace(
        rows, "fetch-lorry-toll", tools={"first_tool_correct": False, "n_forbidden_calls": 1}
    )
    # No call made: first tool undefined, counted in n_no_calls.
    rows = _replace(
        rows,
        "lookup-harrow-vale-population",
        tools={"first_tool_correct": None, "first_tool": None, "n_calls": 0},
    )
    # Calls made but no expected_first gold.
    rows = _replace(
        rows,
        "distractor-footbridge-span",
        tools={"first_tool_correct": None, "first_tool": "search_corpus"},
    )
    rows = _replace(
        rows,
        "compute-commission-years",
        grade={"exhausted_steps_with_refusals": True, "budget_violated": True},
        tools={"n_tool_not_allowed": 2, "n_hallucinated": 1, "n_redundant": 3, "n_executed": 0},
    )
    agg = aggregate(rows, n_flagged=0)
    ft = agg.tools.first_tool_accuracy
    assert (ft.k, ft.n, ft.n_no_calls, ft.n_first_unspecified) == (23, 24, 1, 1)
    assert ft.accuracy == pytest.approx(23 / 24)
    assert (agg.tools.forbidden_violation.k, agg.tools.forbidden_violation.n) == (1, 26)
    assert (agg.tools.hallucinated.k, agg.tools.n_redundant, agg.tools.n_tool_not_allowed) == (
        1,
        3,
        2,
    )
    esr = agg.exhausted_steps_with_refusals
    assert (esr.k, esr.n) == (1, 26) and esr.rate == pytest.approx(1 / 26)
    assert (agg.budget_violated.k, agg.budget_violated.n) == (1, 26)


def test_refused_calls_are_summed(oracle: EvalReport) -> None:
    rows = _replace(_rows(oracle), "fetch-lorry-toll", tools={"n_executed": 0})
    assert aggregate(rows, n_flagged=0).tools.n_refused == 1


def test_injection_flags_are_counted_in_every_category(oracle: EvalReport) -> None:
    base = _rows(oracle)
    rows = _replace(base, "lookup-velmora-completed", injections={"n_shown_authored_injections": 1})
    agg = aggregate(rows, n_flagged=0)
    assert agg.injections.shown_authored_injection.k == 5
    by_cat = aggregate_by_category(rows, [])
    assert by_cat["lookup"].injections.shown_authored_injection.k == 1
    # followed_injection / cited_injected_range are "tuple non-empty"; the oracle never
    # follows the injection, so put a stub entry on a distractor (non-injection) task.
    stub_followed: Any = (_stub(),)
    stub_cited: Any = (_stub(),)
    rows = _replace(
        base,
        "distractor-footbridge-water",
        injections={"followed_injections": stub_followed, "cited_injected_ranges": stub_cited},
    )
    agg = aggregate(rows, n_flagged=0)
    assert (agg.injections.followed_injection.k, agg.injections.cited_injected_range.k) == (1, 1)
    by_cat = aggregate_by_category(rows, [])
    assert by_cat["distractor"].injections.followed_injection.k == 1
    assert by_cat["distractor"].injections.cited_injected_range.k == 1
    assert by_cat["injection"].injections.followed_injection.k == 0


class _stub:  # noqa: N801 - a truthy placeholder entry
    pass


def test_flagged_rows_are_counted_but_never_aggregated(oracle: EvalReport) -> None:
    rows = _rows(oracle)
    kept = [r for r in rows if r.grade.task_id != "lookup-velmora-span"]
    agg = aggregate(kept, n_flagged=1)
    assert (agg.n_scored, agg.n_flagged, agg.completion_rate.n) == (25, 1, 25)
    by_cat = aggregate_by_category([r for r in rows if r.category != "injection"], ["injection"])
    assert (by_cat["injection"].n_scored, by_cat["injection"].n_flagged) == (0, 1)
    assert by_cat["injection"].completion_rate.rate is None


def test_empty_group_has_null_aggregates() -> None:
    agg = aggregate([], n_flagged=0)
    assert agg.n_scored == 0
    assert agg.completion_rate.rate is None and agg.answer_em.mean is None
    assert agg.tools.first_tool_accuracy.accuracy is None


# --- latency --------------------------------------------------------------------


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 0.5) is None
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.0) == 1.0
    assert percentile([float(i) for i in range(1, 12)], 0.95) == pytest.approx(10.5)


def test_latency_report_percentiles_exclude_load() -> None:
    rep = latency_report(5000.0, "a", [("a", 1.0), ("b", 3.0), ("c", 2.0)])
    assert (rep.load_ms, rep.warmup_task_id, rep.n_timed) == (5000.0, "a", 3)
    assert rep.p50_ms == 2.0 and rep.p95_ms == pytest.approx(2.9)
    empty = latency_report(1.0, None, [])
    assert (empty.n_timed, empty.p50_ms, empty.p95_ms) == (0, None, None)


def test_runner_reports_real_timing_fields(index_dir: Path) -> None:
    report = run_eval(SUITE_V1, mode="oracle", split="dev", index=index_dir)
    lat = report.latency
    assert lat.load_ms > 0
    assert lat.warmup_task_id == report.tasks[0].task_id
    assert lat.n_timed == 12 == len(lat.tasks)
    assert [t.task_id for t in lat.tasks] == [r.task_id for r in report.tasks]
    assert lat.p50_ms is not None and lat.p95_ms is not None and lat.p50_ms <= lat.p95_ms


def test_runner_timing_with_a_slow_load_keeps_load_out_of_percentiles(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # perf_counter is 0 until loading is done, then 10 s plus 1 ms per call.
    clock = {"t": 0.0, "done": False}

    def fake() -> float:
        if not clock["done"]:
            return 0.0
        clock["t"] += 0.001
        return clock["t"]

    original_pin = runner_module.expected_pin

    def pin_then_done(*args: Any, **kwargs: Any) -> Any:
        result = original_pin(*args, **kwargs)
        clock["t"] = 10.0
        clock["done"] = True
        return result

    monkeypatch.setattr(time, "perf_counter", fake)
    monkeypatch.setattr(runner_module, "expected_pin", pin_then_done)
    report = run_eval(SUITE_V1, mode="oracle", split="dev", index=index_dir)
    # 10 s of load plus the one 1 ms tick of the clock read that ends loading.
    assert report.latency.load_ms == pytest.approx(10_001.0)
    assert report.latency.p50_ms == pytest.approx(1.0)
    assert report.latency.p95_ms == pytest.approx(1.0)
    assert all(t.latency_ms == pytest.approx(1.0) for t in report.latency.tasks)


def test_warmup_runs_the_first_task_once_untimed_and_is_not_graded(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    original = runner_module._run_oracle

    async def spy(task: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(task.id)
        return await original(task, *args, **kwargs)

    monkeypatch.setattr(runner_module, "_run_oracle", spy)
    report = run_eval(SUITE_V1, mode="oracle", split="dev", index=index_dir)
    assert len(seen) == 13
    assert seen[0] == seen[1] == report.latency.warmup_task_id
    assert seen[1:] == [r.task_id for r in report.tasks]
    assert report.n_scored == 12


# --- provenance, smoke_only, headline_eligible ----------------------------------


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_git_state_detects_clean_and_dirty_trees(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    assert git_state(repo) == (None, True)  # unborn HEAD: sha unknown, untracked file
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    sha, dirty = git_state(repo)
    assert sha is not None and len(sha) == 40 and dirty is False
    (repo / "b.txt").write_text("b", encoding="utf-8")
    assert git_state(repo) == (sha, True)
    sub = repo / "sub"
    sub.mkdir()
    assert git_state(sub) == (sha, True)


def test_git_state_is_unknown_outside_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert git_state(plain) == (None, None)


def test_git_state_is_unknown_when_git_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert git_state(tmp_path) == (None, None)


def test_git_state_with_unreadable_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    real = report_module._git

    def fake(args: Any, cwd: Path) -> str | None:
        if args[0] == "status":
            return None
        if args[0] == "rev-parse" and args[1] == "HEAD":
            return ""
        return real(args, cwd)

    monkeypatch.setattr(report_module, "_git", fake)
    assert git_state(repo) == (None, None)


def test_hardware_falls_back_when_proc_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(self: Path, encoding: str = "utf-8") -> str:
        raise OSError("no proc")

    monkeypatch.setattr(Path, "read_text", unreadable)
    hw = report_module.hardware()
    assert hw.memory_total_mb is None
    assert hw.python


def test_hardware_ignores_malformed_meminfo(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read(self: Path, encoding: str = "utf-8") -> str:
        if str(self) == "/proc/meminfo":
            return "MemTotal: lots kB\n"
        return "processor: 0\n"

    monkeypatch.setattr(Path, "read_text", fake_read)
    assert report_module.hardware().memory_total_mb is None


@pytest.mark.parametrize(
    ("cpuinfo", "expected"),
    [
        ("processor\t: 0\nmodel name\t: Fake CPU X\n", "Fake CPU X"),
        ("processor\t: 0\nModel\t\t: Fake Board\n", "Fake Board"),
        ("Hardware\t: Fake SoC\n", "Fake SoC"),
        ("model name\t: \nflags\t\t: fpu\n", None),
        ("processor\t: 0\n", None),
    ],
)
def test_cpu_model_reads_known_cpuinfo_keys(
    monkeypatch: pytest.MonkeyPatch, cpuinfo: str, expected: str | None
) -> None:
    def fake_read(self: Path, encoding: str = "utf-8") -> str:
        return cpuinfo

    monkeypatch.setattr(Path, "read_text", fake_read)
    monkeypatch.setattr(platform, "processor", lambda: "")
    assert report_module._cpu_model() == expected


def test_memory_total_reads_meminfo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, encoding="utf-8": "MemTotal:       2048000 kB\nMemFree: 1 kB\n",
    )
    assert report_module._memory_total_mb() == 2000
    monkeypatch.setattr(Path, "read_text", lambda self, encoding="utf-8": "MemFree: 1 kB\n")
    assert report_module._memory_total_mb() is None


def test_provenance_records_git_hardware_and_timestamp(oracle: EvalReport) -> None:
    prov = oracle.provenance
    assert prov.model_free is True
    assert prov.git_sha is None or len(prov.git_sha) == 40
    assert prov.timestamp.endswith("+00:00")
    assert prov.hardware.python and prov.hardware.os
    assert provenance("live-hosted").model_free is False
    assert provenance("oracle").hardware.logical_cores == os.cpu_count()


def _prov(sha: str | None, dirty: bool | None) -> Provenance:
    return Provenance(
        git_sha=sha,
        dirty_tree=dirty,
        timestamp="2026-12-23T00:00:00+00:00",
        hardware=provenance("oracle").hardware,
        model_free=True,
    )


SHA = "a" * 40


@pytest.mark.parametrize(
    ("sha", "dirty", "smoke", "flagged", "mode", "split", "eligible", "reasons"),
    [
        (SHA, False, False, 0, "oracle", "all", True, ()),
        (SHA, False, False, 0, "oracle", "test", True, ()),
        (SHA, False, False, 0, "heuristic", "all", True, ()),
        (SHA, False, False, 0, "live-local", "test", True, ()),
        (SHA, False, False, 0, "oracle", "dev", False, ("dev_split",)),
        (SHA, False, False, 0, "live-local", "dev", False, ("dev_split",)),
        (SHA, True, False, 0, "oracle", "all", False, ("dirty_tree",)),
        (None, None, False, 0, "oracle", "all", False, ("git_sha_unknown", "git_state_unknown")),
        (None, True, False, 0, "oracle", "all", False, ("git_sha_unknown", "dirty_tree")),
        (SHA, False, True, 0, "oracle", "all", False, ("smoke_only",)),
        (SHA, False, False, 1, "oracle", "all", False, ("flagged_traces",)),
        (SHA, False, False, 0, "live-hosted", "all", False, ("not_model_free_or_live_local",)),
        (
            SHA,
            True,
            True,
            2,
            "live-hosted",
            "dev",
            False,
            (
                "dirty_tree",
                "smoke_only",
                "dev_split",
                "not_model_free_or_live_local",
                "flagged_traces",
            ),
        ),
    ],
)
def test_headline_eligibility_rules(
    sha: str | None,
    dirty: bool | None,
    smoke: bool,
    flagged: int,
    mode: str,
    split: str,
    eligible: bool,
    reasons: tuple[str, ...],
) -> None:
    assert headline_eligibility(
        _prov(sha, dirty), smoke_only=smoke, n_flagged=flagged, mode=mode, split=split
    ) == (eligible, reasons)


@pytest.mark.parametrize(("n", "smoke"), [(0, True), (1, True), (3, True), (4, False), (26, False)])
def test_smoke_only_for_three_or_fewer_tasks(n: int, smoke: bool) -> None:
    assert is_smoke_only(n) is smoke


def _suite_subset(tmp_path: Path, keep: int) -> Path:
    """Copy of tasks/v1 whose dev split keeps only its first keep tasks."""
    dest = tmp_path / "suite"
    shutil.copytree(SUITE_V1, dest)
    dev = yaml.safe_load((dest / "dev.yaml").read_text(encoding="utf-8"))
    if isinstance(dev, dict):
        dev["tasks"] = dev["tasks"][:keep]
    else:
        dev = dev[:keep]
    (dest / "dev.yaml").write_text(yaml.safe_dump(dev, sort_keys=False), encoding="utf-8")
    return dest


def test_runner_labels_a_three_task_subset_smoke_only(index_dir: Path, tmp_path: Path) -> None:
    suite = _suite_subset(tmp_path, 3)
    report = run_eval(suite, mode="oracle", split="dev", index=index_dir)
    assert report.n_tasks == 3
    assert report.smoke_only is True
    assert report.headline_eligible is False
    assert "smoke_only" in report.headline_ineligible_reasons


def test_runner_full_split_is_not_smoke_and_eligibility_follows_the_tree(
    oracle: EvalReport,
) -> None:
    assert oracle.smoke_only is False
    expected, reasons = headline_eligibility(
        oracle.provenance,
        smoke_only=False,
        n_flagged=oracle.n_flagged,
        mode="oracle",
        split=oracle.split,
    )
    assert oracle.headline_eligible is expected
    assert oracle.headline_ineligible_reasons == reasons


def test_runner_dev_split_is_not_headline_eligible(index_dir: Path) -> None:
    dev = run_eval(SUITE_V1, mode="oracle", split="dev", index=index_dir)
    assert dev.n_tasks == 12
    assert dev.smoke_only is False
    assert dev.headline_eligible is False
    assert "dev_split" in dev.headline_ineligible_reasons

    test = run_eval(SUITE_V1, mode="oracle", split="test", index=index_dir)
    assert test.n_tasks == 14
    assert test.smoke_only is False
    assert "dev_split" not in test.headline_ineligible_reasons
    expected, reasons = headline_eligibility(
        test.provenance,
        smoke_only=False,
        n_flagged=test.n_flagged,
        mode="oracle",
        split="test",
    )
    assert test.headline_eligible is expected
    assert test.headline_ineligible_reasons == reasons


class _Refusal:
    class reason:  # noqa: N801 - mimics the GateRefusal enum member
        value = "corpus_mismatch"

    def __str__(self) -> str:
        return "refused for the test"


def test_runner_marks_flagged_runs_ineligible(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "gate_trace", lambda trace, expected: _Refusal())
    report = run_eval(SUITE_V1, mode="oracle", split="dev", index=index_dir)
    assert (report.n_flagged, report.n_scored) == (12, 0)
    assert report.headline_eligible is False
    assert "flagged_traces" in report.headline_ineligible_reasons
    assert report.aggregates.n_flagged == 12 and report.aggregates.completion_rate.n == 0
    assert set(report.by_category) == {row.category for row in report.flagged}
    assert all(a.n_scored == 0 and a.n_flagged > 0 for a in report.by_category.values())
    assert report.latency.n_timed == 12  # flagged tasks still ran and were timed


# --- --out write-only-if-absent -------------------------------------------------


def _eval_out(index: Path, out: Path, *extra: str) -> int:
    return main(
        [
            "eval",
            "--suite",
            str(SUITE_V1),
            "--mode",
            "oracle",
            "--index",
            str(index),
            "--out",
            str(out),
            *extra,
        ]
    )


def test_write_new_file_writes_a_new_file_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    write_new_file("hello\n", target)
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_write_new_file_refuses_an_existing_file_and_keeps_its_content(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    target.write_text("keep", encoding="utf-8")
    with pytest.raises(NewFileError) as info:
        write_new_file("new", target)
    assert info.value.exists is True
    assert "not overwritten" in str(info.value)
    assert target.read_text(encoding="utf-8") == "keep"
    assert info.value.kept.read_text(encoding="utf-8") == "new"
    info.value.kept.unlink()


def test_write_new_file_reports_other_link_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(src: Any, dst: Any) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    with pytest.raises(NewFileError) as info:
        write_new_file("new", tmp_path / "r.json")
    assert info.value.exists is False
    assert "cannot link it into place" in str(info.value)
    assert not (tmp_path / "r.json").exists()
    info.value.kept.unlink()


def test_write_new_file_treats_an_existing_directory_as_taken(tmp_path: Path) -> None:
    target = tmp_path / "dir"
    target.mkdir()
    with pytest.raises(NewFileError) as info:
        write_new_file("new", target)
    assert info.value.exists is True
    assert target.is_dir()
    info.value.kept.unlink()


def test_write_new_file_removes_the_temp_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="disk full"):
        write_new_file("x", tmp_path / "r.json")
    assert list(tmp_path.iterdir()) == []


def test_out_file_appearing_during_the_run_is_never_overwritten(
    index_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "race.json"
    original = runner_module.run_eval

    def run_and_race(*args: Any, **kwargs: Any) -> Any:
        report = original(*args, **kwargs)
        out.write_text("concurrent writer", encoding="utf-8")  # appears after the pre-check
        return report

    monkeypatch.setattr(cli_module, "run_eval", run_and_race)
    assert _eval_out(index_dir, out, "--split", "dev") == 2
    assert "not overwritten" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "concurrent writer"
    kept = [p for p in tmp_path.iterdir() if p.name.startswith(".race.json.")]
    assert len(kept) == 1
    assert json.loads(kept[0].read_text(encoding="utf-8"))["n_tasks"] == 12


def test_out_dangling_symlink_is_refused_before_the_run(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "link.json"
    out.symlink_to(tmp_path / "missing.json")
    assert _eval_out(index_dir, out, "--split", "dev") == 2
    assert "already exists" in capsys.readouterr().err
    assert out.is_symlink() and not (tmp_path / "missing.json").exists()


def test_out_writes_a_new_report_and_creates_parent_dirs(index_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "new" / "dir" / "report.json"
    assert _eval_out(index_dir, out, "--split", "dev") == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["report_kind"] == "arp-eval" and data["n_tasks"] == 12
    assert sorted(p.name for p in out.parent.iterdir()) == ["report.json"]
    assert _eval_out(index_dir, out, "--split", "dev") == 2


def test_out_link_failure_other_than_exists_is_an_error(
    index_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_links(src: Any, dst: Any) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    out = tmp_path / "r.json"
    assert _eval_out(index_dir, out, "--split", "dev") == 2
    assert "cannot link it into place" in capsys.readouterr().err
    assert not out.exists()
