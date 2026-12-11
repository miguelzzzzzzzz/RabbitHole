"""``publish_trace`` and ``arp run`` never overwrite a trace (Chad's M2 review MINOR-1).

``arp run`` refuses an existing ``--trace-out`` before the run; these tests
cover a file that appears at that path while the run is going, which the
earlier rename-into-place replaced.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

import pytest

from agentic_research.agent import AgentLoop
from agentic_research.cli import main
from agentic_research.trace import (
    Trace,
    TracePublishError,
    dumps_trace,
    publish_trace,
    read_trace,
)

TWO_STEP = Path(__file__).parent / "fixtures" / "scripts" / "two_step.json"
OTHER = "another run's trace\n"


def arp_run(*args: str | Path) -> int:
    return main(["run", "--provider", "scripted", "--script", str(TWO_STEP), *map(str, args)])


@pytest.fixture
def trace(tmp_path_factory: pytest.TempPathFactory) -> Trace:
    """A real trace from the two-step scripted run."""
    out = tmp_path_factory.mktemp("source") / "two_step.jsonl"
    assert arp_run("--run-id", "source", "--trace-out", out) == 0
    return read_trace(out)


def names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def test_publish_writes_a_new_file_and_leaves_no_temp(trace: Trace, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    publish_trace(trace, path)
    assert path.read_text(encoding="utf-8") == dumps_trace(trace)
    assert read_trace(path) == trace
    assert names(tmp_path) == ["run.jsonl"]
    assert path.stat().st_nlink == 1


def test_publish_never_replaces_an_existing_file(trace: Trace, tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(OTHER, encoding="utf-8")
    with pytest.raises(TracePublishError) as caught:
        publish_trace(trace, path)
    err = caught.value
    assert err.exists and err.path == path
    assert path.read_text(encoding="utf-8") == OTHER
    # The trace is not lost: the temp file beside the target holds all of it.
    assert err.kept.parent == tmp_path and err.kept.name.startswith(".run.jsonl.")
    assert read_trace(err.kept) == trace
    assert names(tmp_path) == sorted(["run.jsonl", err.kept.name])
    assert "another file appeared there first; it was not overwritten" in str(err)
    assert f"this trace is kept at {err.kept}" in str(err)
    assert isinstance(err.__cause__, FileExistsError)


def test_a_file_created_after_the_temp_is_written_is_not_replaced(
    trace: Trace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The race the pre-run check cannot see: the target appears just before publishing."""
    path = tmp_path / "run.jsonl"
    real_fsync = os.fsync

    def fsync_then_race(fd: int) -> None:
        real_fsync(fd)
        path.write_text(OTHER, encoding="utf-8")

    monkeypatch.setattr("agentic_research.trace.io.os.fsync", fsync_then_race)
    with pytest.raises(TracePublishError) as caught:
        publish_trace(trace, path)
    assert caught.value.exists
    assert path.read_text(encoding="utf-8") == OTHER
    assert read_trace(caught.value.kept) == trace


def test_a_link_failure_keeps_the_trace_and_creates_nothing(
    trace: Trace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E.g. a filesystem without hard links: the error says so and names the kept trace."""

    def no_links(src: Any, dst: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr("agentic_research.trace.io.os.link", no_links)
    path = tmp_path / "run.jsonl"
    with pytest.raises(TracePublishError) as caught:
        publish_trace(trace, path)
    err = caught.value
    assert not err.exists
    assert "cannot link it into place: Operation not permitted" in str(err)
    assert not path.exists()
    assert read_trace(err.kept) == trace
    assert names(tmp_path) == [err.kept.name]


def test_a_write_failure_removes_the_temp_file(
    trace: Trace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_: Trace) -> str:
        raise RuntimeError("disk full")

    monkeypatch.setattr("agentic_research.trace.io.dumps_trace", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        publish_trace(trace, tmp_path / "run.jsonl")
    assert names(tmp_path) == []


def test_arp_run_does_not_clobber_a_trace_created_during_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "traces" / "t.jsonl"
    real_run_traced = AgentLoop.run_traced

    async def run_then_race(self: AgentLoop, *args: Any, **kwargs: Any) -> Any:
        traced = await real_run_traced(self, *args, **kwargs)
        # Another run takes the same path while this one is going.
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(OTHER, encoding="utf-8")
        return traced

    monkeypatch.setattr(AgentLoop, "run_traced", run_then_race)
    assert arp_run("--run-id", "racer", "--trace-out", out) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"arp: run racer ended succeeded, but {out}: another file")
    assert out.read_text(encoding="utf-8") == OTHER
    (kept,) = [p for p in out.parent.iterdir() if p != out]
    assert f"this trace is kept at {kept}" in captured.err
    kept_trace = read_trace(kept)
    assert kept_trace.header.run_id == "racer"
    assert kept_trace.run.status.value == "answered"
    assert kept_trace.run.answer == "6*7 = 42."


def test_arp_run_publishes_into_a_new_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "a" / "b" / "t.jsonl"
    assert arp_run("--run-id", "fresh", "--trace-out", out) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"trace: {out}"
    assert names(out.parent) == ["t.jsonl"]
    assert read_trace(out).header.run_id == "fresh"
