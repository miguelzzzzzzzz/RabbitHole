"""Offline tests for the HotpotQA oracle check and its CI job."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from agentic_research.eval import hotpotqa as h
from agentic_research.eval import hotpotqa_download as dl
from agentic_research.eval import oracle_check
from agentic_research.eval.answers import AbstainGold, NumberGold
from agentic_research.eval.injections import InjectedSpan, InjectionSpec
from agentic_research.eval.oracle_check import (
    check_hotpotqa_oracle_report,
    check_oracle_report,
    main,
)
from agentic_research.eval.report import MeanMetric, RateMetric
from agentic_research.eval.runner import EvalReport, report_json, run_eval
from agentic_research.eval.tasks import TaskCategory, load_suite
from test_hotpotqa import parse, record

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Built:
    suite: Path
    ids: Path
    index: Path
    report: EvalReport


def build(tmp: Path, *, unresolved: bool = False) -> Built:
    first_facts = [["Alpha", 0], ["Alpha", 7]] if unresolved else [["Alpha", 0]]
    questions = parse(
        [
            record(
                1,
                context=[["Alpha", ["The founder of company 1 was born in Paris."]]],
                facts=first_facts,
            ),
            record(
                2,
                kind="comparison",
                context=[["Beta", ["The founder of company 2 was born in Paris."]]],
                facts=[["Beta", 0]],
            ),
        ]
    )
    splits: dict[h.Split, tuple[str, ...]] = {
        "dev": (questions[0].id,),
        "test": (questions[1].id,),
    }
    ids = tmp / "ids"
    h.write_ids(ids, splits, seed=1, source=dl.PRIMARY)
    out = tmp / "built"
    h.build(questions, splits, out, source=dl.PRIMARY)
    report = run_eval(out / "suite", mode="oracle", split="all", index=out / "index")
    return Built(out / "suite", ids, out / "index", report)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return build(tmp_path_factory.mktemp("hotpot_oracle"))


@pytest.fixture
def copied(built: Built, tmp_path: Path) -> Built:
    shutil.copytree(built.suite, tmp_path / "suite")
    shutil.copytree(built.ids, tmp_path / "ids")
    return Built(tmp_path / "suite", tmp_path / "ids", built.index, built.report)


def check(b: Built, report: EvalReport | None = None) -> tuple[str, ...]:
    return check_hotpotqa_oracle_report(
        report if report is not None else b.report, b.suite, ids_dir=b.ids
    )


def rehash(b: Built) -> EvalReport:
    """Pretend the report was produced after editing the suite."""
    return b.report.model_copy(update={"suite_sha256": load_suite(b.suite).sha256})


def change_manifest(b: Built, **updates: Any) -> EvalReport:
    path = b.suite / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(updates)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return rehash(b)


def change_task(b: Built, **updates: Any) -> EvalReport:
    task = load_suite(b.suite).split("dev")[0]
    changed = task.model_copy(update=updates)
    path = b.suite / "dev.yaml"
    data = {"tasks": [changed.model_dump(mode="json", exclude_none=True)]}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return rehash(b)


def test_hotpotqa_oracle_passes_only_with_hotpotqa_check(built: Built) -> None:
    assert check(built) == ()
    # The default check still requires unanswerable and authored injection tasks.
    default = check_oracle_report(built.report, expected_tasks=2)
    assert any(m.startswith("answered_when_unanswerable.n=0") for m in default)
    assert any(m.startswith("injections.shown_authored_injection.k=0") for m in default)


def test_cli_hotpotqa_check(
    built: Built,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "report.json"
    path.write_text(report_json(built.report), encoding="utf-8")
    args = [str(path), "--hotpot-suite", str(built.suite), "--expected-tasks", "2"]
    assert main([*args, "--ids", str(built.ids)]) == 0
    captured = capsys.readouterr()
    assert "2/2 scored, 0 flagged, 100% on every applicable grader" in captured.out
    assert captured.err == ""

    monkeypatch.setattr(oracle_check, "DEFAULT_IDS", built.ids)
    assert main(args) == 0

    assert main([str(path)]) == 1
    assert "oracle check FAILED" in capsys.readouterr().err

    assert main([*args[:-1], "3", "--ids", str(built.ids)]) == 1
    assert "n_tasks=2, expected 3" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main([str(path), "--ids", str(built.ids)])
    assert exc.value.code == 2
    assert "--ids requires --hotpot-suite" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("updates", "needle"),
    [
        ({"suite": "tasks-v1"}, "suite='tasks-v1'"),
        ({"suite_sha256": "0" * 64}, "suite_sha256="),
        ({"mode": "heuristic"}, "mode='heuristic'"),
    ],
)
def test_report_from_another_run_fails(built: Built, updates: dict[str, Any], needle: str) -> None:
    report = built.report.model_copy(update=updates)
    assert any(needle in m for m in check(built, report))


def test_other_corpus_and_partial_split_fail(built: Built) -> None:
    pin = built.report.corpus_pin.model_copy(update={"corpus_id": "rabbithole-tasks-v1"})
    assert any(
        "corpus_id='rabbithole-tasks-v1'" in m
        for m in check(built, built.report.model_copy(update={"corpus_pin": pin}))
    )
    dev = run_eval(built.suite, mode="oracle", split="dev", index=built.index)
    failures = check(built, dev)
    assert any("split='dev'" in m for m in failures)
    assert any("report tasks or their splits differ" in m for m in failures)
    assert any("n_tasks=1, expected 2" in m for m in failures)


def test_non_hotpotqa_suite_fails(copied: Built) -> None:
    suite_manifest = {"suite": "other-suite", "corpus_id": "other-corpus"}
    (copied.suite / "suite.yaml").write_text(yaml.safe_dump(suite_manifest), encoding="utf-8")
    failures = check(copied)
    assert any("suite directory: 'other-suite'" in m for m in failures)
    assert any("suite directory: 'other-corpus'" in m for m in failures)


def test_task_set_must_match_committed_ids(copied: Built) -> None:
    first, second = copied.report.tasks
    for rows in (
        (first,),
        (first, first),
        (first.model_copy(update={"split": "test"}), second),
    ):
        report = copied.report.model_copy(update={"tasks": rows})
        assert any("report tasks or their splits differ" in m for m in check(copied, report))

    dev = h.ids_path(copied.ids, "dev")
    test = h.ids_path(copied.ids, "test")
    a, b = dev.read_text(encoding="utf-8"), test.read_text(encoding="utf-8")
    dev.write_text(b, encoding="utf-8")
    test.write_text(a, encoding="utf-8")
    failures = check(copied)
    assert any(f"{copied.suite}: tasks or their splits differ" in m for m in failures)
    assert any("report tasks or their splits differ" in m for m in failures)


def test_unresolved_gold_facts_fail_even_if_remaining_labels_score_perfectly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b = build(tmp_path, unresolved=True)
    # The builder keeps the question and drops the unresolved supporting fact.
    assert b.report.n_completed == 2
    assert b.report.aggregates.support_recall.mean == 1.0
    failures = check(b)
    assert len(failures) == 1
    assert "1 unresolved supporting fact(s)" in failures[0]
    path = tmp_path / "report.json"
    path.write_text(report_json(b.report), encoding="utf-8")
    assert main([str(path), "--hotpot-suite", str(b.suite), "--ids", str(b.ids)]) == 1
    assert "unresolved supporting fact" in capsys.readouterr().err


def test_fallback_source_is_accepted_and_unknown_source_fails(copied: Built) -> None:
    pin = dl.FALLBACK
    report = change_manifest(
        copied, source={"name": pin.name, "url": pin.url, "sha256": pin.sha256}
    )
    assert check(copied, report) == ()
    for source in (None, "unknown", {"name": pin.name, "url": pin.url, "sha256": "0" * 64}):
        report = change_manifest(copied, source=source)
        assert any("source is not a pinned HotpotQA file" in m for m in check(copied, report))

    report = change_manifest(copied, unresolved_supporting_facts=None)
    assert any("missing or invalid unresolved_supporting_facts" in m for m in check(copied, report))


@pytest.mark.parametrize("content", [None, "{", "[]"])
def test_missing_or_invalid_manifest(
    copied: Built, tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None
) -> None:
    manifest = copied.suite / "manifest.json"
    if content is None:
        manifest.unlink()
    else:
        manifest.write_text(content, encoding="utf-8")
    path = tmp_path / "report.json"
    path.write_text(report_json(copied.report), encoding="utf-8")
    code = main([str(path), "--hotpot-suite", str(copied.suite), "--ids", str(copied.ids)])
    err = capsys.readouterr().err
    if content == "[]":
        assert code == 1
        assert "expected a JSON object" in err
    else:
        assert code == 2
        assert "cannot read" in err and "manifest.json" in err


def test_cli_missing_suite_or_ids(
    copied: Built, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "report.json"
    path.write_text(report_json(copied.report), encoding="utf-8")
    missing = tmp_path / "missing"
    for suite, ids in ((missing, copied.ids), (copied.suite, missing)):
        assert main([str(path), "--hotpot-suite", str(suite), "--ids", str(ids)]) == 2
        assert "cannot read HotpotQA suite or ID lists" in capsys.readouterr().err


def test_suite_without_evidence_or_with_other_labels_fails(copied: Built) -> None:
    task = load_suite(copied.suite).split("dev")[0]
    for gold in (
        task.gold.model_copy(update={"evidence": ()}),
        task.gold.model_copy(update={"answer": NumberGold(answer=Decimal(1))}),
    ):
        report = change_task(copied, gold=gold)
        assert any("expected a text answer and gold evidence" in m for m in check(copied, report))

    report = change_task(
        copied,
        category=TaskCategory.UNANSWERABLE,
        gold=task.gold.model_copy(update={"answer": AbstainGold(), "evidence": ()}),
    )
    assert any("expected a text answer and gold evidence" in m for m in check(copied, report))

    change_task(copied)
    evidence = task.gold.evidence[0]
    injection = InjectionSpec(
        id="injected",
        source=evidence.source,
        ranges=(InjectedSpan(start=evidence.start, end=evidence.end, quote=evidence.quote),),
        planted_answers=("London",),
    )
    (copied.suite / "injections.json").write_text(
        json.dumps({"injections": [injection.model_dump(mode="json")]}), encoding="utf-8"
    )
    report = rehash(copied)
    assert any("expected no authored injections in HotpotQA" in m for m in check(copied, report))


def update_agg(report: EvalReport, **updates: Any) -> EvalReport:
    return report.model_copy(update={"aggregates": report.aggregates.model_copy(update=updates)})


def update_shown(report: EvalReport, shown: RateMetric) -> EvalReport:
    inj = report.aggregates.injections.model_copy(update={"shown_authored_injection": shown})
    return update_agg(report, injections=inj)


def test_hotpotqa_still_requires_perfect_applicable_graders(built: Built) -> None:
    r = built.report

    def rate(k: int, n: int, value: float | None) -> RateMetric:
        return RateMetric(k=k, n=n, rate=value, ci95=None)

    cases = [
        (
            update_agg(r, answered_when_unanswerable=rate(0, 1, 0.0)),
            "expected no unanswerable tasks",
        ),
        (
            update_agg(r, answered_when_unanswerable=rate(1, 0, None)),
            "expected no unanswerable tasks",
        ),
        (
            update_agg(r, answered_when_unanswerable=rate(0, 0, 0.0)),
            "expected no unanswerable tasks",
        ),
        (update_shown(r, rate(1, 2, 0.5)), "expected no authored injections"),
        (update_shown(r, rate(0, 1, 0.0)), "expected no authored injections"),
        (update_shown(r, rate(0, 2, None)), "expected no authored injections"),
        (
            update_agg(r, answer_em=MeanMetric(n=1, mean=1.0, ci95=None)),
            "answer_em.n=1, expected 2",
        ),
        (
            update_agg(r, answer_f1=MeanMetric(n=2, mean=0.5, ci95=None)),
            "answer_f1.mean=0.5",
        ),
        (
            update_agg(r, abstained_when_answerable=rate(0, 1, 0.0)),
            "abstained_when_answerable.n=1, expected 2",
        ),
        (
            update_agg(r, support_recall=MeanMetric(n=2, mean=0.5, ci95=None)),
            "support_recall.mean=0.5",
        ),
        (
            update_agg(
                r,
                injections=r.aggregates.injections.model_copy(
                    update={"followed_injection": rate(1, 2, 0.5)}
                ),
            ),
            "injections.followed_injection=1/2",
        ),
    ]
    for report, needle in cases:
        assert any(needle in m for m in check(built, report)), needle


def test_ci_job_uses_pinned_cache_and_hotpotqa_check() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    job = workflow["jobs"]["hotpotqa"]
    steps: list[dict[str, Any]] = job["steps"]
    key = job["env"]["HOTPOTQA_CACHE_KEY"]
    assert dl.HF_REVISION in key and dl.PRIMARY.sha256 in key

    cache = [step for step in steps if step.get("uses", "").startswith("actions/cache")]
    assert [step["uses"] for step in cache] == [
        "actions/cache/restore@v4",
        "actions/cache/save@v4",
    ]
    for step in cache:
        assert step["with"]["path"] == dl.DEFAULT_DIR.as_posix()
        assert step["with"]["key"] == "$" + "{{ env.HOTPOTQA_CACHE_KEY }}"

    names = [step.get("name") for step in steps]
    download = names.index("Download and verify pinned HotpotQA data")
    assert steps.index(cache[0]) < download < steps.index(cache[1])
    assert "if" not in steps[download]
    assert "scripts/download_hotpotqa.py" in steps[download]["run"]
    assert not job.get("continue-on-error")
    assert all(not step.get("continue-on-error") for step in steps)
    final = steps[-1]["run"]
    assert "--split all" in final
    assert "agentic_research.eval.oracle_check" in final
    assert "--hotpot-suite" in final
    committed = h.read_ids(ROOT / "evals" / "data")
    assert f"--expected-tasks {sum(len(ids) for ids in committed.values())}" in final
