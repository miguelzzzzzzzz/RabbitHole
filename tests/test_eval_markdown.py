"""Tests for ``agentic_research.eval.markdown``: claim tables and their exclusions."""

from __future__ import annotations

import html
import math
import shutil
import stat
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml

from agentic_research.eval import markdown
from agentic_research.eval.markdown import (
    END,
    START,
    MarkdownError,
    NoEligibleReportsError,
    SourceReport,
    exclusion_reasons,
    main,
    render_markdown,
    replace_section,
)
from agentic_research.eval.report import (
    GroupRow,
    MeanMetric,
    RateMetric,
    aggregate,
    aggregate_by_category,
)
from agentic_research.eval.runner import EvalReport, FlaggedRow, report_json, run_eval
from agentic_research.eval.tasks import load_suite
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, SUITE_V1, build_index

ROOT = Path(__file__).resolve().parent.parent
ORACLE = ROOT / "evals" / "results" / "v2-oracle-20270102.json"
HEURISTIC = ROOT / "evals" / "results" / "v2-heuristic-20270102.json"


def _load(path: Path) -> EvalReport:
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def full_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, EvalReport]:
    """Fresh runs of both modes over the whole suite, for rendering tests."""
    tmp = tmp_path_factory.mktemp("markdown-full")
    index = build_index(FIXTURE_CORPUS, tmp / "index", FIXTURE_CORPUS_ID)
    out: dict[str, EvalReport] = {}
    modes: tuple[Literal["oracle", "heuristic"], ...] = ("oracle", "heuristic")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)
        for mode in modes:
            report = run_eval(SUITE_V1, mode=mode, split="all", index=index)
            out[mode] = report.model_copy(
                update={
                    "provenance": report.provenance.model_copy(
                        update={"git_sha": "a" * 40, "dirty_tree": False}
                    ),
                    "headline_eligible": True,
                    "headline_ineligible_reasons": (),
                }
            )
    return out


@pytest.fixture(scope="module")
def oracle(full_runs: dict[str, EvalReport]) -> EvalReport:
    return full_runs["oracle"]


@pytest.fixture(scope="module")
def heuristic(full_runs: dict[str, EvalReport]) -> EvalReport:
    return full_runs["heuristic"]


@pytest.fixture(scope="module")
def live_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, EvalReport]:
    tmp = tmp_path_factory.mktemp("markdown")
    index = build_index(FIXTURE_CORPUS, tmp / "index", FIXTURE_CORPUS_ID)
    smoke = tmp / "smoke"
    shutil.copytree(SUITE_V1, smoke)
    data = yaml.safe_load((smoke / "test.yaml").read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data["tasks"] = data["tasks"][:3]
    else:
        data = data[:3]
    (smoke / "test.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)
        return {
            "dev": run_eval(SUITE_V1, mode="oracle", split="dev", index=index),
            "test": run_eval(SUITE_V1, mode="heuristic", split="test", index=index),
            "smoke": run_eval(smoke, mode="oracle", split="test", index=index),
        }


def _clean(report: EvalReport) -> EvalReport:
    """Give a freshly executed test run known provenance, independent of the checkout."""
    return report.model_copy(
        update={
            "provenance": report.provenance.model_copy(
                update={"git_sha": "a" * 40, "dirty_tree": False}
            ),
            "headline_eligible": True,
            "headline_ineligible_reasons": (),
        }
    )


def _src(report: EvalReport, name: str = "report.json") -> SourceReport:
    return SourceReport(path=Path(name), report=report)


def _write(path: Path, report: EvalReport) -> Path:
    path.write_text(report_json(report), encoding="utf-8")
    return path


def _row(text: str, name: str) -> str:
    matches = [line for line in text.splitlines() if line.startswith(f"| {name} |")]
    assert len(matches) == 1, (name, matches)
    return matches[0]


def test_renders_full_runs_with_counts_intervals_and_provenance(
    oracle: EvalReport, heuristic: EvalReport
) -> None:
    oracle_path = Path("evals/results/oracle.json")
    heuristic_path = Path("evals/results/heuristic.json")
    text = render_markdown(
        [SourceReport(oracle_path, oracle), SourceReport(heuristic_path, heuristic)], base=ROOT
    )
    completion = heuristic.aggregates.completion_rate
    assert _row(text, "Task completion").startswith("| Task completion | 26/26 (1.000) | ")
    assert f"{completion.k}/{completion.n}" in _row(text, "Task completion").split("|")[3]
    assert _row(text, "Answer exact match") == (
        "| Answer exact match | 1.000 (n=22) | 0.636 (n=22) [0.455, 0.818] |"
    )
    assert _row(text, "Tool calls") == "| Tool calls | 59 | 26 |"
    assert "oracle (harness check)" in text
    assert "heuristic (no model)" in text
    assert "fixed expression 1+1" in text
    assert "both the dev and the test tasks" in text
    for path, report in ((oracle_path, oracle), (heuristic_path, heuristic)):
        assert f"({path.as_posix()})" in text
        assert report.provenance.git_sha is not None
        assert report.provenance.git_sha in text
        assert report.latency.p95_ms is not None
        assert f"{report.latency.p95_ms:.2f}" in text
    assert str(ROOT) not in text


def test_renders_committed_runs_with_counts_intervals_and_provenance() -> None:
    oracle = _load(ORACLE)
    heuristic = _load(HEURISTIC)
    text = render_markdown(
        [SourceReport(ORACLE, oracle), SourceReport(HEURISTIC, heuristic)], base=ROOT
    )
    assert _row(text, "Task completion") == (
        "| Task completion | 26/26 (1.000) | 16/26 (0.615) [0.423, 0.808] |"
    )
    assert _row(text, "Completed with all gold evidence cited (secondary)") == (
        "| Completed with all gold evidence cited (secondary) | 26/26 (1.000) | "
        "16/26 (0.615) [0.423, 0.808] |"
    )
    assert _row(text, "Answer exact match") == (
        "| Answer exact match | 1.000 (n=22) | 0.591 (n=22) [0.364, 0.773] |"
    )
    assert _row(text, "multi_hop") == "| multi_hop | 4/4 | 0/4 |"
    assert _row(text, "Tool calls") == "| Tool calls | 59 | 26 |"
    assert "oracle (harness check)" in text
    assert "heuristic (no model)" in text
    assert "fixed expression 1+1" in text
    assert "both the dev and the test tasks" in text
    for path, report in ((ORACLE, oracle), (HEURISTIC, heuristic)):
        assert f"(evals/results/{path.name})" in text
        assert report.provenance.git_sha is not None
        assert report.provenance.git_sha in text
        assert report.latency.p95_ms is not None
        assert f"{report.latency.p95_ms:.2f}" in text
    assert str(ROOT) not in text


def test_committed_reports_are_clean_and_readme_matches() -> None:
    suite = load_suite(ROOT / "tasks" / "v2")
    old = load_suite(SUITE_V1)
    for mode in ("oracle", "heuristic"):
        previous = _load(ROOT / "evals" / "results" / f"v1-{mode}-20261231.json")
        assert previous.mode == mode and previous.suite == old.name
        assert previous.suite_sha256 == old.sha256
        assert exclusion_reasons(previous) == ()
    for path, mode in ((ORACLE, "oracle"), (HEURISTIC, "heuristic")):
        report = _load(path)
        assert report.mode == mode
        assert report.provenance.dirty_tree is False
        assert exclusion_reasons(report) == ()
        assert report.suite_sha256 == suite.sha256
    assert main([str(ORACLE), str(HEURISTIC), "--readme", str(ROOT / "README.md"), "--check"]) == 0


def test_test_split_renders_without_oracle_note(live_runs: dict[str, EvalReport]) -> None:
    report = _clean(live_runs["test"])
    text = render_markdown([_src(report)])
    assert "split: test; tasks: 14;" in text
    assert "both the dev and the test tasks" not in text
    assert "The oracle derives" not in text
    completed = report.aggregates.completion_rate
    assert f"{completed.k}/{completed.n}" in _row(text, "Task completion")


def test_actual_dev_and_smoke_runs_are_excluded(
    live_runs: dict[str, EvalReport], oracle: EvalReport
) -> None:
    # Even if the stored eligibility flags claim otherwise, recompute them.
    dev = _clean(live_runs["dev"])
    smoke = _clean(live_runs["smoke"]).model_copy(update={"smoke_only": False})
    assert exclusion_reasons(dev) == ("dev_split",)
    assert exclusion_reasons(smoke) == ("smoke_only",)
    text = render_markdown(
        [_src(oracle, "oracle.json"), _src(dev, "dev.json"), _src(smoke, "smoke.json")]
    )
    assert "Excluded from these tables (no metrics shown):" in text
    assert "- [dev.json](dev.json): dev_split" in text
    assert "- [smoke.json](smoke.json): smoke_only" in text
    assert _row(text, "Task completion") == "| Task completion | 26/26 (1.000) |"
    with pytest.raises(NoEligibleReportsError, match="smoke_only"):
        render_markdown([_src(smoke)])


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({"dirty_tree": True}, ("dirty_tree",)),
        ({"dirty_tree": None}, ("git_state_unknown",)),
        ({"git_sha": None}, ("git_sha_unknown",)),
        ({"model_free": False}, ("model_free_mismatch",)),
    ],
)
def test_provenance_excludes_report_despite_stored_eligibility(
    oracle: EvalReport, updates: dict[str, Any], expected: tuple[str, ...]
) -> None:
    report = oracle.model_copy(update={"provenance": oracle.provenance.model_copy(update=updates)})
    assert report.headline_eligible
    assert exclusion_reasons(report) == expected
    with pytest.raises(NoEligibleReportsError):
        render_markdown([_src(report)])


def test_flagged_and_stored_ineligible_reports_are_excluded(oracle: EvalReport) -> None:
    flagged = FlaggedRow(
        task_id="t", category="lookup", split="test", gate_refusal="corpus_mismatch", message="x"
    )
    assert exclusion_reasons(oracle.model_copy(update={"flagged": (flagged,)})) == (
        "flagged_traces",
    )
    assert exclusion_reasons(oracle.model_copy(update={"headline_eligible": False})) == (
        "headline_ineligible",
    )
    stored = oracle.model_copy(
        update={"headline_eligible": False, "headline_ineligible_reasons": ("custom_reason",)}
    )
    assert exclusion_reasons(stored) == ("custom_reason",)
    with pytest.raises(NoEligibleReportsError, match="no headline-eligible reports"):
        render_markdown([])


def test_inconsistent_summaries_are_refused(oracle: EvalReport) -> None:
    first = oracle.tasks[0]
    changed_grade = first.model_copy(
        update={"grade": first.grade.model_copy(update={"task_id": "different"})}
    )
    cases: list[tuple[dict[str, Any], str]] = [
        ({"n_completed": 25}, "task counts"),
        (
            {
                "aggregates": oracle.aggregates.model_copy(
                    update={
                        "answer_em": oracle.aggregates.answer_em.model_copy(update={"mean": 0.5})
                    }
                )
            },
            "aggregates",
        ),
        ({"by_category": {}}, "by_category"),
        ({"latency": oracle.latency.model_copy(update={"p95_ms": 999.0})}, "latency"),
        ({"tasks": (first, first, *oracle.tasks[2:])}, "duplicate task ids"),
        ({"tasks": (changed_grade, *oracle.tasks[1:])}, "grade metadata"),
        ({"split": "test"}, "task splits"),
    ]
    for updates, message in cases:
        with pytest.raises(MarkdownError, match=message):
            render_markdown([_src(oracle.model_copy(update=updates))])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("suite", "other"),
        ("suite_sha256", "0" * 64),
        ("corpus_pin", None),
        ("provenance", None),
    ],
)
def test_incomparable_reports_are_refused(
    oracle: EvalReport, heuristic: EvalReport, field: str, value: Any
) -> None:
    if field == "corpus_pin":
        value = heuristic.corpus_pin.model_copy(update={"retrieval": "hybrid"})
    if field == "provenance":
        value = heuristic.provenance.model_copy(update={"git_sha": "b" * 40})
    other = heuristic.model_copy(update={field: value})
    expected = "git_sha" if field == "provenance" else field
    with pytest.raises(MarkdownError, match=f"different {expected}"):
        render_markdown([_src(oracle, "a.json"), _src(other, "b.json")])


def test_different_splits_and_tasks_are_refused(
    oracle: EvalReport, live_runs: dict[str, EvalReport]
) -> None:
    test = _clean(live_runs["test"])
    provenance = test.provenance.model_copy(update={"git_sha": oracle.provenance.git_sha})
    test = test.model_copy(update={"provenance": provenance})
    test = test.model_copy(
        update={"corpus_pin": test.corpus_pin.model_copy(update={"retrieval": "hybrid"})}
    )
    with pytest.raises(MarkdownError, match="different split, corpus_pin, tasks"):
        render_markdown([_src(oracle, "a.json"), _src(test, "b.json")])


def test_consistency_allows_only_floating_point_rounding(oracle: EvalReport) -> None:
    efficiency = oracle.aggregates.tools.efficiency_ratio
    assert efficiency.mean is not None

    def changed(mean: float) -> EvalReport:
        tools = oracle.aggregates.tools.model_copy(
            update={"efficiency_ratio": efficiency.model_copy(update={"mean": mean})}
        )
        return oracle.model_copy(
            update={"aggregates": oracle.aggregates.model_copy(update={"tools": tools})}
        )

    name = "Tool efficiency (calls / minimum calls)"
    rounded = changed(math.nextafter(efficiency.mean, math.inf))
    assert _row(render_markdown([_src(rounded)]), name) == _row(
        render_markdown([_src(oracle)]), name
    )
    for mean in (efficiency.mean + 0.000001, math.nan, math.inf):
        with pytest.raises(MarkdownError, match="aggregates"):
            render_markdown([_src(changed(mean))])


def test_duplicate_reports_and_modes_are_refused(oracle: EvalReport, tmp_path: Path) -> None:
    a = _write(tmp_path / "a.json", oracle)
    b = _write(tmp_path / "b.json", oracle)
    with pytest.raises(MarkdownError, match="duplicate report"):
        render_markdown([SourceReport(a, oracle), SourceReport(tmp_path / "." / "a.json", oracle)])
    with pytest.raises(MarkdownError, match="more than one eligible report for mode oracle"):
        render_markdown([SourceReport(a, oracle), SourceReport(b, oracle)])


def test_undefined_metrics_and_untrusted_text(oracle: EvalReport) -> None:
    # A category whose tasks all lack relevant gold evidence has no completion rate.
    rows = []
    for row in oracle.tasks:
        grade = row.grade
        if row.category == "lookup":
            citations = grade.citations.model_copy(
                update={
                    "n_gold": 0,
                    "n_gold_supported": 0,
                    "support_precision": None,
                    "support_recall": None,
                    "tightness": None,
                }
            )
            grade = grade.model_copy(update={"no_relevant": True, "citations": citations})
        rows.append(row.model_copy(update={"grade": grade}))
    groups = [GroupRow(category=row.category, grade=row.grade) for row in rows]
    hardware = oracle.provenance.hardware.model_copy(update={"cpu": None, "logical_cores": None})
    report = oracle.model_copy(
        update={
            "suite": "evil | <script>\n[link](javascript:x) **bold**",
            "tasks": tuple(rows),
            "aggregates": aggregate(groups, n_flagged=0),
            "by_category": aggregate_by_category(groups, []),
            "provenance": oracle.provenance.model_copy(update={"hardware": hardware}),
        }
    )
    text = render_markdown([SourceReport(Path("/private/location/report.json"), report)])
    assert _row(text, "lookup") == "| lookup | n/a (0/0) |"
    assert _row(text, "Tasks without relevant gold evidence").endswith("| 4 |")
    assert "<script>" not in text
    assert "[link](javascript:x)" not in text
    assert "**bold**" not in text
    assert "evil | <script>" in html.unescape(text)
    assert "unknown CPU, unknown core count" in text
    assert "/private/location" not in text
    assert "[report.json]" not in text


def test_escaping_and_missing_values() -> None:
    escaped = markdown._text("a|b\n<script>& _x_ multi_hop\x01")
    assert "|" not in escaped
    assert "<" not in escaped
    assert "\n" not in escaped
    assert "multi_hop" in escaped
    assert "&#95;x&#95;" in escaped
    assert markdown._ms(None) == "n/a"
    assert markdown._metric(MeanMetric(n=0, mean=None, ci95=None)) == "n/a (n=0)"
    assert markdown._metric(RateMetric(k=0, n=0, rate=None, ci95=None)) == "n/a (0/0)"


def _document(newline: str = "\n") -> str:
    return newline.join(["# Title", "", START, "old content", END, "", "Footer", ""])


def test_cli_stdout_and_new_output_file(
    tmp_path: Path, oracle: EvalReport, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path / "oracle.json", oracle)
    dirty = _write(
        tmp_path / "dirty.json",
        oracle.model_copy(
            update={"provenance": oracle.provenance.model_copy(update={"dirty_tree": True})}
        ),
    )
    assert main([str(report), str(dirty)]) == 0
    captured = capsys.readouterr()
    assert "| Task completion | 26/26 (1.000) |" in captured.out
    assert "dirty_tree" in captured.err
    assert str(tmp_path) not in captured.out

    out = tmp_path / "table.md"
    assert main([str(report), "--out", str(out)]) == 0
    original = out.read_text(encoding="utf-8")
    assert "[oracle.json](oracle.json)" in original
    assert main([str(report), "--out", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == original
    assert "not overwritten" in capsys.readouterr().err


def test_cli_readme_update_is_idempotent_and_check_detects_drift(
    tmp_path: Path, oracle: EvalReport, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path / "oracle.json", oracle)
    readme = tmp_path / "README.md"
    readme.write_text(_document(), encoding="utf-8")
    readme.chmod(0o640)
    args = [str(report), "--readme", str(readme)]

    assert main([*args, "--check"]) == 1
    assert readme.read_text(encoding="utf-8") == _document()
    assert "out of date" in capsys.readouterr().err

    assert main(args) == 0
    updated = readme.read_text(encoding="utf-8")
    assert updated.startswith("# Title\n\n" + START + "\n")
    assert updated.endswith(END + "\n\nFooter\n")
    assert "old content" not in updated
    assert "| Task completion | 26/26 (1.000) |" in updated
    assert stat.S_IMODE(readme.stat().st_mode) == 0o640

    inode = readme.stat().st_ino
    assert main(args) == 0
    assert main([*args, "--check"]) == 0
    assert readme.stat().st_ino == inode
    assert readme.read_text(encoding="utf-8") == updated
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "oracle.json"]


@pytest.mark.parametrize(
    "document",
    [
        "no markers\n",
        START + "\n",
        END + "\n" + START + "\n",
        START + "\n" + START + "\n" + END + "\n",
        "inline " + START + "\n" + END + "\n",
    ],
)
def test_cli_refuses_bad_markers_without_changing_document(
    tmp_path: Path, oracle: EvalReport, document: str
) -> None:
    report = _write(tmp_path / "oracle.json", oracle)
    readme = tmp_path / "README.md"
    readme.write_text(document, encoding="utf-8")
    assert main([str(report), "--readme", str(readme)]) == 2
    assert readme.read_text(encoding="utf-8") == document


def test_replace_section_preserves_crlf() -> None:
    result = replace_section(_document("\r\n"), "new\n")
    assert result == "\r\n".join(["# Title", "", START, "", "new", "", END, "", "Footer", ""])


def test_cli_invalid_inputs_leave_readme_unchanged(
    tmp_path: Path, oracle: EvalReport, capsys: pytest.CaptureFixture[str]
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(_document(), encoding="utf-8")
    good = _write(tmp_path / "good.json", oracle)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe")
    for bad, message in (
        (tmp_path / "missing.json", "cannot read report"),
        (binary, "cannot read report"),
        (broken, "invalid arp-eval report"),
    ):
        assert main([str(good), str(bad), "--readme", str(readme)]) == 2
        assert message in capsys.readouterr().err
        assert readme.read_text(encoding="utf-8") == _document()

    dirty = _write(
        tmp_path / "dirty.json",
        oracle.model_copy(
            update={"provenance": oracle.provenance.model_copy(update={"dirty_tree": True})}
        ),
    )
    assert main([str(dirty), "--readme", str(readme)]) == 1
    assert readme.read_text(encoding="utf-8") == _document()

    with pytest.raises(SystemExit) as exc:
        main([str(good), "--check"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main([str(good), "--readme", str(readme), "--out", str(tmp_path / "x.md")])
    assert exc.value.code == 2


def test_cli_readme_links_and_symlinks(
    tmp_path: Path, oracle: EvalReport, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path / "oracle.json", oracle)
    sub = tmp_path / "docs"
    sub.mkdir()
    readme = sub / "README.md"
    readme.write_text(_document(), encoding="utf-8")
    assert main([str(report), "--readme", str(readme)]) == 2
    assert "must be inside" in capsys.readouterr().err
    assert readme.read_text(encoding="utf-8") == _document()

    out = sub / "table.md"
    assert main([str(report), "--out", str(out)]) == 0
    assert "oracle.json" in out.read_text(encoding="utf-8")
    assert "](" not in out.read_text(encoding="utf-8")

    link_target = tmp_path / "target.md"
    link_target.write_text(_document(), encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(link_target)
    assert main([str(report), "--readme", str(link)]) == 2
    assert "symbolic link" in capsys.readouterr().err

    special = _write(tmp_path / "my report (1).json", oracle)
    root_readme = tmp_path / "README.md"
    root_readme.write_text(_document(), encoding="utf-8")
    assert main([str(special), "--readme", str(root_readme)]) == 0
    assert "(my%20report%20%281%29.json)" in root_readme.read_text(encoding="utf-8")


def test_failed_or_concurrent_readme_write_preserves_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("original", encoding="utf-8")

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk failure")

    with monkeypatch.context() as mp:
        mp.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk failure"):
            markdown._replace_file(readme, "original", "updated")
    assert readme.read_text(encoding="utf-8") == "original"

    readme.write_text("changed by someone else", encoding="utf-8")
    with pytest.raises(MarkdownError, match="changed while"):
        markdown._replace_file(readme, "original", "updated")
    assert readme.read_text(encoding="utf-8") == "changed by someone else"
    assert [p.name for p in tmp_path.iterdir()] == ["README.md"]
