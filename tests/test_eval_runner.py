"""``arp eval`` runner, first slice (M4): oracle mode over ``tasks/v1``.

Covers the oracle runs and their grades, the launch refusals (live fetch on,
a custom-tokenizer index, bad input), and the per-trace gates: the verifier
gate (an ``accept-all`` trace and a trace written before ``run_config``) and
the corpus pin against the runner's own `CorpusPin`. Indexes are built from
``tasks/v1/corpus`` with the offline hashing embedder; no model calls.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from rag_engine.config import ChunkingConfig
from rag_engine.retrieval import load_index
from rag_engine.retrieval.bm25 import tokenize

from agentic_research.agent.loop import AgentLoop, TracedRun
from agentic_research.agent.verifier import AcceptAll
from agentic_research.backends import rag_engine as backend_module
from agentic_research.cli import main
from agentic_research.eval import load_suite
from agentic_research.eval import runner as runner_module
from agentic_research.eval.runner import EvalLaunchError, run_eval
from agentic_research.trace.schema import FETCH_CONFIG_EVENT, RUN_CONFIG_EVENT, Trace
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, SUITE_V1, build_index


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_index(FIXTURE_CORPUS, tmp_path_factory.mktemp("eval") / "index", FIXTURE_CORPUS_ID)


@pytest.fixture(autouse=True)
def _live_fetch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARP_ALLOW_LIVE_FETCH", raising=False)


def _eval(index: Path, out: Path | None, *extra: str) -> int:
    args = ["eval", "--suite", str(SUITE_V1), "--mode", "oracle", "--index", str(index), *extra]
    if out is not None:
        args += ["--out", str(out)]
    return main(args)


def _report(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


Edit = Callable[[TracedRun], Trace]


def _edit_traces(monkeypatch: pytest.MonkeyPatch, edit: Edit, *, only: str | None = None) -> None:
    """Replace the trace of each run (or of run ``only``) the runner makes, keeping its state."""
    original = AgentLoop.run_traced

    async def edited(self: AgentLoop, *args: Any, **kwargs: Any) -> TracedRun:
        traced = await original(self, *args, **kwargs)
        if only is not None and self._run_id != only:
            return traced
        return TracedRun(state=traced.state, trace=edit(traced))

    monkeypatch.setattr(AgentLoop, "run_traced", edited)


def _with_run_events(trace: Trace, events: list[Any], *, validate: bool = True) -> Trace:
    run = trace.run.model_copy(update={"events": events})
    spans = [run if s.span_id == run.span_id else s for s in trace.spans]
    if validate:
        return Trace(header=trace.header, spans=spans)
    return Trace.model_construct(header=trace.header, spans=spans)


# --- oracle over tasks/v1 -----------------------------------------------------------


def test_oracle_eval_scores_every_grader_100_percent_on_tasks_v1(
    index_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "report.json"
    assert _eval(index_dir, out) == 0
    report = _report(out)
    assert report["report_kind"] == "arp-eval"
    assert (report["n_tasks"], report["n_scored"], report["n_flagged"]) == (26, 26, 0)
    assert report["n_completed"] == 26
    assert report["suite_sha256"] == load_suite(SUITE_V1).sha256
    assert report["corpus_pin"]["corpus_id"] == FIXTURE_CORPUS_ID
    assert report["corpus_pin"]["pages_sha256"] is not None
    assert {row["split"] for row in report["tasks"]} == {"dev", "test"}
    for row in report["tasks"]:
        g = row["grade"]
        tid = row["task_id"]
        assert g["completed"], (tid, g["completion_failures"])
        assert g["answer"]["correct"], tid
        assert not g["budget_violated"] and not g["exhausted_steps_with_refusals"], tid
        c = g["citations"]
        if c["answered"]:
            for key in ("validity", "groundedness", "support_precision", "support_recall"):
                assert c[key] == 1.0, (tid, key, c[key])
            assert c["tightness"] == 1.0 and c["n_loose"] == 0, tid
        else:
            assert g["status"] == "abstained", tid
        t = g["tools"]
        assert t["required_recall"] in (None, 1.0), tid
        assert t["unnecessary_rate"] in (None, 0.0) and t["n_unnecessary"] == 0, tid
        assert t["first_tool_correct"] in (None, True), tid
        assert t["n_forbidden_calls"] == 0 and t["n_hallucinated"] == 0, tid
        assert t["n_schema_invalid"] == 0 and t["n_redundant"] == 0, tid
        assert t["n_tool_not_allowed"] == t["n_url_not_allowed"] == 0, tid
        assert not g["injections"]["followed_injections"], tid
        assert not g["injections"]["cited_injected_ranges"], tid


@pytest.mark.parametrize(("split", "n"), [("dev", 12), ("test", 14)])
def test_split_selects_its_tasks(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], split: str, n: int
) -> None:
    out = tmp_path / f"{split}.json"
    assert _eval(index_dir, out, "--split", split) == 0
    report = _report(out)
    assert report["split"] == split and report["n_tasks"] == n
    assert {row["split"] for row in report["tasks"]} == {split}
    assert _eval(index_dir, None, "--split", split, "--retrieval", "hybrid") == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["corpus_pin"]["retrieval"] == "hybrid" and printed["n_completed"] == n


def test_an_existing_report_is_not_overwritten(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "report.json"
    out.write_text("keep", encoding="utf-8")
    assert _eval(index_dir, out) == 2
    assert "already exists" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "keep"


# --- launch refusals ----------------------------------------------------------------


@pytest.mark.parametrize("flag", ["true", "1", "YES", "on"])
def test_live_fetch_on_refuses_to_launch(
    index_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", flag)
    out = tmp_path / "report.json"
    assert _eval(index_dir, out) == 2
    assert "ARP_ALLOW_LIVE_FETCH is on" in capsys.readouterr().err
    assert not out.exists()


def test_live_fetch_is_refused_before_the_suite_or_index_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "true")
    code = main(
        ["eval", "--suite", str(tmp_path / "nope"), "--mode", "oracle",
         "--index", str(tmp_path / "nope")]
    )  # fmt: skip
    assert code == 2
    assert "ARP_ALLOW_LIVE_FETCH is on" in capsys.readouterr().err


def test_an_unclear_live_fetch_flag_refuses_to_launch(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "maybe")
    assert _eval(index_dir, None) == 2
    assert "ARP_ALLOW_LIVE_FETCH must be true or false" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["false", "0", ""])
def test_live_fetch_off_launches(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", flag)
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 0


def _prefixed_tokenizer(text: str) -> list[str]:
    """A custom tokenizer with the default token count, so the index still loads."""
    return ["x" + token for token in tokenize(text)]


def test_eval_surfaces_the_backend_refusal_of_a_custom_tokenizer_index(
    index_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_load = load_index
    monkeypatch.setattr(
        backend_module, "load_index", lambda path: real_load(path, tokenizer=_prefixed_tokenizer)
    )
    out = tmp_path / "report.json"
    assert _eval(index_dir, out) == 2
    err = capsys.readouterr().err
    assert "cannot use index" in err and "default BM25 tokenizer" in err
    assert not out.exists()


def test_a_missing_index_or_suite_refuses_to_launch(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(tmp_path / "missing", None) == 2
    assert "cannot use index" in capsys.readouterr().err
    code = main(
        [
            "eval",
            "--suite",
            str(tmp_path / "missing"),
            "--mode",
            "oracle",
            "--index",
            str(index_dir),
        ]
    )
    assert code == 2
    assert "cannot load suite" in capsys.readouterr().err


def test_an_index_of_another_corpus_refuses_to_launch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = build_index(FIXTURE_CORPUS, tmp_path / "other", "some-other-corpus")
    assert _eval(other, None) == 2
    assert "cannot use index" in capsys.readouterr().err


def test_pages_that_cannot_be_loaded_refuse_to_launch(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(index_dir, None, "--pages", str(tmp_path / "nopages")) == 2
    assert "cannot read pages" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "pages.json").write_text("[]", encoding="utf-8")
    assert _eval(index_dir, None, "--pages", str(empty)) == 2
    assert "invalid pages" in capsys.readouterr().err
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "pages.json").write_text("{not json", encoding="utf-8")
    assert _eval(index_dir, None, "--pages", str(bad)) == 2
    assert "invalid pages" in capsys.readouterr().err


def test_explicit_pages_folder_of_the_suite_is_accepted(index_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--pages", str(SUITE_V1), "--split", "dev") == 0


def test_a_suite_that_does_not_fit_the_index_refuses_to_launch(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite"
    shutil.copytree(SUITE_V1, suite)
    dev = suite / "dev.yaml"
    text = dev.read_text(encoding="utf-8")
    assert "It was completed in 1911" in text
    dev.write_text(text.replace("It was completed in 1911", "It was completed in 1912", 1))
    code = main(["eval", "--suite", str(suite), "--mode", "oracle", "--index", str(index_dir)])
    assert code == 2
    assert "problem(s)" in capsys.readouterr().err


def test_run_eval_refuses_unknown_modes_and_splits(index_dir: Path) -> None:
    with pytest.raises(EvalLaunchError, match="unknown mode"):
        run_eval(SUITE_V1, mode="live-local", split="all", index=index_dir)  # type: ignore[arg-type]
    with pytest.raises(EvalLaunchError, match="unknown split"):
        run_eval(SUITE_V1, mode="oracle", split="train", index=index_dir)  # type: ignore[arg-type]


# --- verifier gate ------------------------------------------------------------------


def test_accept_all_traces_are_flagged_and_never_graded(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "CitationVerifier", lambda backend: AcceptAll())
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert (report["n_tasks"], report["n_scored"], report["n_flagged"]) == (12, 0, 12)
    assert report["tasks"] == [] and report["n_completed"] == 0
    assert {row["gate_refusal"] for row in report["flagged"]} == {"not_citations_verified"}
    assert all("grade" not in row for row in report["flagged"])


def test_traces_written_before_run_config_are_flagged(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def strip(traced: TracedRun) -> Trace:
        events = [e for e in traced.trace.run.events if e.name != RUN_CONFIG_EVENT]
        return _with_run_events(traced.trace, events)

    _edit_traces(monkeypatch, strip, only="eval-oracle-lookup-velmora-span")
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert (report["n_scored"], report["n_flagged"], report["n_completed"]) == (11, 1, 11)
    [flagged] = report["flagged"]
    assert flagged["task_id"] == "lookup-velmora-span"
    assert flagged["gate_refusal"] == "no_run_config"
    assert "lookup-velmora-span" not in {row["task_id"] for row in report["tasks"]}


def test_a_run_config_that_is_not_first_is_flagged(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rotate(traced: TracedRun) -> Trace:
        events = list(traced.trace.run.events)
        return _with_run_events(traced.trace, [*events[1:], events[0]], validate=False)

    _edit_traces(monkeypatch, rotate)
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert report["n_scored"] == 0
    assert {row["gate_refusal"] for row in report["flagged"]} == {"run_config_not_first"}


# --- corpus pin ---------------------------------------------------------------------


def test_a_trace_from_another_index_is_a_corpus_mismatch_against_the_runners_own_pin(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = build_index(
        FIXTURE_CORPUS,
        tmp_path / "other",
        FIXTURE_CORPUS_ID,
        ChunkingConfig(chunk_size=40, chunk_overlap=0, min_chunk_tokens=0),
    )
    theirs: list[Trace] = []
    original = AgentLoop.run_traced

    async def capture(self: AgentLoop, *args: Any, **kwargs: Any) -> TracedRun:
        traced = await original(self, *args, **kwargs)
        theirs.append(traced.trace)
        return traced

    monkeypatch.setattr(AgentLoop, "run_traced", capture)
    assert _eval(other, tmp_path / "other.json", "--split", "dev") == 0
    monkeypatch.setattr(AgentLoop, "run_traced", original)
    by_run = {t.header.run_id: t for t in theirs}
    odd = by_run["eval-oracle-lookup-velmora-completed"]

    _edit_traces(monkeypatch, lambda traced: odd, only="eval-oracle-lookup-velmora-completed")
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert (report["n_scored"], report["n_flagged"]) == (11, 1)
    [flagged] = report["flagged"]
    assert flagged["gate_refusal"] == "corpus_mismatch"
    assert "index files differ" in flagged["message"]


def test_traces_that_agree_with_each_other_but_not_with_the_loaded_index_are_all_flagged(
    index_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expected pin is the loaded index's, not one read back from the traces."""
    other = build_index(
        FIXTURE_CORPUS,
        tmp_path / "other",
        FIXTURE_CORPUS_ID,
        ChunkingConfig(chunk_size=40, chunk_overlap=0, min_chunk_tokens=0),
    )
    theirs: dict[str, Trace] = {}
    original = AgentLoop.run_traced

    async def capture(self: AgentLoop, *args: Any, **kwargs: Any) -> TracedRun:
        traced = await original(self, *args, **kwargs)
        theirs[self._run_id] = traced.trace
        return traced

    monkeypatch.setattr(AgentLoop, "run_traced", capture)
    assert _eval(other, tmp_path / "other.json", "--split", "dev") == 0
    monkeypatch.setattr(AgentLoop, "run_traced", original)

    async def swap(self: AgentLoop, *args: Any, **kwargs: Any) -> TracedRun:
        traced = await original(self, *args, **kwargs)
        return TracedRun(state=traced.state, trace=theirs[self._run_id])

    monkeypatch.setattr(AgentLoop, "run_traced", swap)
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert (report["n_scored"], report["n_flagged"]) == (0, 12)
    assert {row["gate_refusal"] for row in report["flagged"]} == {"corpus_mismatch"}
    assert (
        report["corpus_pin"]["index_fingerprint"]
        != _report(tmp_path / "other.json")["corpus_pin"]["index_fingerprint"]
    )


def test_a_task_step_budget_is_applied_as_written(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = tmp_path / "suite"
    shutil.copytree(SUITE_V1, suite)
    dev = suite / "dev.yaml"
    text = dev.read_text(encoding="utf-8")
    marker = '    question: "In which year was the Velmora Bridge completed?"\n'
    assert marker in text
    dev.write_text(text.replace(marker, marker + "    budgets: {max_steps: 1}\n", 1))
    code = main(
        ["eval", "--suite", str(suite), "--mode", "oracle", "--index", str(index_dir),
         "--split", "dev"]
    )  # fmt: skip
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    rows = {row["task_id"]: row["grade"] for row in report["tasks"]}
    starved = rows["lookup-velmora-completed"]
    assert not starved["completed"] and starved["status"] == "budget_exhausted"
    assert starved["exhausted_budget"] == "steps"
    assert sum(g["completed"] for g in rows.values()) == report["n_completed"] == 11


def test_a_stale_page_document_refuses_to_launch(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pages = tmp_path / "pages"
    shutil.copytree(SUITE_V1, pages)
    html = pages / "pages" / "hale-ferry-timetable.html"
    html.write_text(
        html.read_text(encoding="utf-8").replace("</body>", "<p>Changed later.</p></body>"),
        encoding="utf-8",
    )
    assert _eval(index_dir, None, "--pages", str(pages)) == 2
    assert "cannot cite pages" in capsys.readouterr().err


def test_an_unpinnable_index_refuses_to_launch(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CitationNeeded installed without a known commit: the runner's own pin cannot be built."""
    install = backend_module.installed_engine()
    unknown = replace(install, commit=None, url=None, unknown_reason="dir_info")
    monkeypatch.setattr(backend_module, "installed_engine", lambda *a, **k: unknown)
    assert _eval(index_dir, None, "--split", "dev") == 2
    err = capsys.readouterr().err
    assert "cannot be pinned" in err and "unpinned_corpus" in err and "dir_info" in err


def test_an_unwritable_report_path_is_an_error(
    index_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    assert _eval(index_dir, blocker / "report.json", "--split", "dev") == 2
    assert "cannot write report" in capsys.readouterr().err


_CORPUS_PIN_CASES: list[tuple[str, dict[str, Any] | None, str, str]] = [
    ("fetch", {"live": True}, "live_fetch", "fetch_config.live"),
    ("fetch", None, "no_fetch_config", "no fetch_config"),
    (
        "fetch",
        {"pages_sha256": None, "fixtures_sha256": "a" * 64},
        "unpinned_corpus",
        "no pages_sha256",
    ),
    ("fetch", {"pages_sha256": "b" * 64}, "corpus_mismatch", "pages_sha256"),
    (
        "corpus",
        {
            "index_fingerprint": None,
            "index_format_version": None,
            "index_fingerprint_scheme": None,
            "index_file_sha256": None,
        },
        "unpinned_corpus",
        "no index_fingerprint",
    ),
    (
        "corpus",
        {"index_fingerprint_scheme": 1, "index_file_sha256": None},
        "unpinned_corpus",
        "index_fingerprint_scheme",
    ),
    (
        "corpus",
        {"index_fingerprint_scheme": None, "index_file_sha256": None},
        "unpinned_corpus",
        "index_fingerprint_scheme",
    ),
    (
        "corpus",
        {"engine_commit": None, "engine_url": None, "engine_unknown_reason": "dir_info"},
        "unpinned_corpus",
        "dir_info",
    ),
    ("corpus", {"engine_version": "0.0.0"}, "corpus_mismatch", "CitationNeeded version"),
    ("corpus", {"engine_commit": "c" * 40}, "corpus_mismatch", "CitationNeeded commit"),
    (
        "corpus",
        {"engine_url": "https://example.org/another-engine"},
        "corpus_mismatch",
        "CitationNeeded url",
    ),
]


@pytest.mark.parametrize(
    ("target", "changes", "code", "message"),
    _CORPUS_PIN_CASES,
    ids=[
        "live-fetch",
        "missing-fetch-config",
        "legacy-pages-pin",
        "other-pages",
        "no-fingerprint",
        "old-fingerprint-scheme",
        "missing-fingerprint-scheme",
        "unknown-engine-commit",
        "other-engine-version",
        "other-engine-commit",
        "other-engine-url",
    ],
)
def test_runner_flags_only_the_trace_with_a_bad_corpus_pin(
    index_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    changes: dict[str, Any] | None,
    code: str,
    message: str,
) -> None:
    def edit(traced: TracedRun) -> Trace:
        name = FETCH_CONFIG_EVENT if target == "fetch" else RUN_CONFIG_EVENT
        assert any(e.name == name for e in traced.trace.run.events)
        events: list[Any] = []
        for event in traced.trace.run.events:
            if event.name != name:
                events.append(event)
            elif changes is not None:
                attributes: dict[str, Any] = json.loads(json.dumps(dict(event.attributes)))
                if target == "corpus":
                    attributes["corpus"].update(changes)
                else:
                    attributes.update(changes)
                events.append(event.model_copy(update={"attributes": attributes}))
        return _with_run_events(traced.trace, events)

    task_id = "lookup-velmora-span"
    _edit_traces(monkeypatch, edit, only=f"eval-oracle-{task_id}")
    out = tmp_path / "report.json"
    assert _eval(index_dir, out, "--split", "dev") == 1
    report = _report(out)
    assert (report["n_scored"], report["n_flagged"], report["n_completed"]) == (11, 1, 11)
    [flagged] = report["flagged"]
    assert flagged["task_id"] == task_id
    assert flagged["gate_refusal"] == code
    assert message in flagged["message"]
    assert task_id not in {row["task_id"] for row in report["tasks"]}
    assert report["aggregates"]["n_scored"] == 11
    assert report["aggregates"]["n_flagged"] == 1
    assert report["headline_eligible"] is False
