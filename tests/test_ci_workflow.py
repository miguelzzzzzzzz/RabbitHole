"""CI jobs install and run the dependencies recorded in uv.lock."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("job_name", "extra", "count"), [("quality", "dev", 11), ("hotpotqa", "hotpot", 4)]
)
def test_ci_installs_from_the_lock_and_runs_in_that_environment(
    job_name: str, extra: str, count: int
) -> None:
    workflow: dict[str, Any] = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    steps: list[dict[str, Any]] = workflow["jobs"][job_name]["steps"]
    installs = [i for i, step in enumerate(steps) if "uv sync" in step.get("run", "")]
    assert len(installs) == 1
    commands = [line.strip() for line in steps[installs[0]]["run"].splitlines() if line.strip()]
    [sync] = [line for line in commands if line.startswith("uv sync")]
    args = sync.split()
    assert "--frozen" in args
    assert args[args.index("--extra") + 1] == extra
    assert commands.index("uv lock --check") < commands.index(sync)

    executed = 0
    for i, step in enumerate(steps):
        for raw in step.get("run", "").splitlines():
            line = raw.strip().removeprefix("data=$(")
            if "pip install" in line:
                assert i == installs[0]
                assert re.fullmatch(r"python -m pip install uv==[0-9]+(?:\.[0-9]+)*", line)
            assert not re.match(
                r"(?:ruff|mypy|pytest|rag-engine|arp|python -m agentic_research)\b", line
            )
            assert "python scripts/" not in line or line.startswith("uv run ")
            if line.startswith("uv run "):
                assert i > installs[0]
                assert line.startswith("uv run --frozen --no-sync ")
                executed += 1
    assert executed == count
