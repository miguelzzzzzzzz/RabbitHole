"""Per-task tool and URL allowlists (PLAN M3 guardrails, ADR-0007).

A call outside a task's allowlist is refused by the loop before the executor
sees it (a guardrail step and a trace event), and a ``fetch_url`` URL
allowlist only narrows what the tool would fetch: the tool's own fixture map
and live-fetch policy still apply to every call the task allows.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from agentic_research.agent import (
    AgentLoop,
    Budgets,
    FinalAnswer,
    GiveUp,
    RunState,
    Task,
    ToolCall,
)
from agentic_research.agent.guards import (
    LOOP_DETECTED,
    TOOL_NOT_ALLOWED,
    URL_NOT_ALLOWED,
    task_refusal,
)
from agentic_research.agent.loop import MAX_TRACED_URL_CHARS
from agentic_research.allowlists import (
    MAX_ALLOWLIST_ENTRIES,
    normalize_tool_allowlist,
    normalize_url_allowlist,
    url_allowed,
)
from agentic_research.backends import FixtureSearchBackend
from agentic_research.cli import main
from agentic_research.policies import LLMPolicy, OraclePolicy
from agentic_research.policies.llm import JSON_SYSTEM_PROMPT
from agentic_research.providers import ScriptedProvider
from agentic_research.tools import ToolExecutor
from agentic_research.tools.builtin import research_registry
from agentic_research.tools.fetch import FetchUrlTool, LiveFetchPolicy, load_fixture_pages
from agentic_research.trace import (
    TASK_ALLOWLISTS_EVENT,
    StepSpan,
    ToolCallSpan,
    Trace,
    read_trace,
    write_trace,
)
from agentic_research.trace.show import format_trace
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES

FIXTURES = Path(__file__).parent / "fixtures"
PAGES_DIR = FIXTURE_PAGES
TWO_STEP = FIXTURES / "scripts" / "two_step.json"
VISITOR_URL = "https://visit-harrowvale.example.org/velmora-bridge"
FERRY_URL = "https://osk-river-trust.example.com/ferry/timetable"
LIVE_HOST = "docs.example.net"
LIVE_URL = f"https://{LIVE_HOST}/page"
QUESTION = "When did the Velmora Bridge visitor centre open?"
CALC = ToolCall(tool="calculator", args={"expression": "6*7"})


def _fetch(url: object) -> ToolCall:
    return ToolCall(tool="fetch_url", args={"url": url})


# --- normalizing the allowlists ---------------------------------------------------------


def test_a_task_has_no_allowlists_by_default() -> None:
    task = Task(question="q")
    assert (task.allowed_tools, task.allowed_urls) == (None, None)
    assert task_refusal(task, CALC) is None
    assert task_refusal(task, _fetch("ftp://anything")) is None


def test_allowlists_are_deduplicated_sorted_and_normalized() -> None:
    task = Task(
        question="q",
        allowed_tools=("search_corpus", "calculator", "calculator"),
        allowed_urls=("HTTPS://Example.ORG:443/docs/#part", "https://example.org/docs/", FERRY_URL),
    )
    assert task.allowed_tools == ("calculator", "search_corpus")
    assert task.allowed_urls == ("https://example.org/docs/", FERRY_URL)


def test_empty_allowlists_are_kept_and_differ_from_none() -> None:
    task = Task(question="q", allowed_tools=(), allowed_urls=())
    assert (task.allowed_tools, task.allowed_urls) == ((), ())


def test_a_task_with_allowlists_round_trips_through_run_state_json() -> None:
    task = Task(question="q", allowed_tools=("fetch_url",), allowed_urls=(VISITOR_URL,))
    restored = RunState.from_json(RunState(task=task).to_json())
    assert restored.task == task
    # Lists (as JSON has them) validate to the same tuples.
    assert Task.model_validate_json(task.model_dump_json()) == task


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("allowed_tools", "calculator", "list of strings"),
        ("allowed_tools", {"calculator": True}, "list of strings"),
        ("allowed_tools", 3, "list of tool names"),
        ("allowed_tools", ("calc ulator",), "not a valid tool name"),
        ("allowed_tools", ("",), "not a valid tool name"),
        ("allowed_tools", (7,), "not a valid tool name"),
        ("allowed_tools", ("final_answer",), "answering is always allowed"),
        ("allowed_urls", VISITOR_URL, "list of strings"),
        ("allowed_urls", 3, "list of URLs"),
        ("allowed_urls", (7,), "is not a string"),
        ("allowed_urls", ("ftp://example.org/",), "only http and https"),
        ("allowed_urls", ("https://user@example.org/",), "user info"),
        ("allowed_urls", ("example.org",), "only http and https"),
    ],
)
def test_invalid_allowlists_are_refused(field: str, value: object, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Task.model_validate({"question": "q", field: value})


def test_allowlists_are_bounded() -> None:
    names = [f"tool_{i}" for i in range(MAX_ALLOWLIST_ENTRIES + 1)]
    with pytest.raises(ValueError, match="more than"):
        normalize_tool_allowlist(names)
    assert len(normalize_tool_allowlist(names[:-1])) == MAX_ALLOWLIST_ENTRIES
    urls = [f"https://example.org/{i}" for i in range(MAX_ALLOWLIST_ENTRIES + 1)]
    with pytest.raises(ValueError, match="more than"):
        normalize_url_allowlist(urls)


# --- URL matching -----------------------------------------------------------------------

EXACT = "https://example.org/docs/page.html"
PREFIX = "https://example.org/docs/"


@pytest.mark.parametrize(
    ("entry", "url", "allowed"),
    [
        (EXACT, EXACT, True),
        (EXACT, EXACT + "?v=2", False),  # an exact entry pins the query too
        (EXACT, "https://example.org/docs/page.htm", False),
        (EXACT, "http://example.org/docs/page.html", False),
        (PREFIX, PREFIX, True),
        (PREFIX, "https://example.org/docs/a/b.html", True),
        (PREFIX, "https://example.org/docs/a?q=1", True),
        (PREFIX, "https://example.org/docs", False),
        (PREFIX, "https://example.org/docs-private/a", False),  # the boundary is the "/"
        (PREFIX, "https://example.org/other/", False),
        (PREFIX, "http://example.org/docs/a", False),  # scheme
        (PREFIX, "https://example.org:8443/docs/a", False),  # port
        (PREFIX, "https://www.example.org/docs/a", False),  # host
        (PREFIX, "https://example.org/docs/../admin", False),
        (PREFIX, "https://example.org/docs/%2e%2e/admin", False),
        (PREFIX, "https://example.org/docs/.%2E/admin", False),
        (PREFIX, "https://example.org/docs/..%2fadmin", False),
        (PREFIX, "https://example.org/docs/./a", False),
        (PREFIX, "https://example.org/docs/..%5cadmin", False),
        (PREFIX, "https://example.org/docs/a..b/c.d", True),  # dots inside a segment are fine
        # The rest after a prefix entry must be plain (Chad's M3 MINOR-1): no "%", ";" or
        # backslash and no dot segment, whatever a server might decode or strip.
        (PREFIX, "https://example.org/docs/..;/admin", False),  # path parameter after ".."
        (PREFIX, "https://example.org/docs/.;/admin", False),
        (PREFIX, "https://example.org/docs/%252e%252e/admin", False),  # double-encoded
        (PREFIX, "https://example.org/docs/%2e;/admin", False),
        (PREFIX, "https://example.org/docs/%2E%2E/admin", False),
        (PREFIX, "https://example.org/docs/a/%2e%2e/%2e%2e/admin", False),
        (PREFIX, "https://example.org/docs/a%2fb", False),  # encoded "/"
        (PREFIX, "https://example.org/docs/a%20b.html", False),  # any encoding: list it exactly
        (PREFIX, "https://example.org/docs/a;v=1", False),
        (PREFIX, "https://example.org/docs/a\\b", False),  # a literal backslash
        (PREFIX, "https://example.org/docs/a/..", False),
        (PREFIX, "https://example.org/docs/a/.", False),
        (PREFIX, "https://example.org/docs//admin", True),  # an empty segment stays inside
        (PREFIX, "https://example.org/docs/a?q=%2e%2e;x", True),  # the query is not the path
        ("https://example.org/docs/a%20b.html", "https://example.org/docs/a%20b.html", True),
        ("https://example.org/docs/..;/admin", "https://example.org/docs/..;/admin", True),
        ("https://example.org/a%20b/", "https://example.org/a%20b/c.html", True),  # entry as listed
        ("https://example.org/a%20b/", "https://example.org/a%20b/%2e%2e/x", False),
        ("https://example.org/a/../", "https://example.org/a/../x", False),  # dots in the entry
        ("https://example.org/a/../", "https://example.org/a/../", True),  # equal: exact
        ("https://example.org/docs/?v=1", "https://example.org/docs/a", False),  # query: exact
        ("https://example.org/docs/?v=1", "https://example.org/docs/?v=1", True),
        ("https://example.org/", "https://example.org/any/path?x=1", True),  # the origin
        ("https://example.org/", "https://example.org.evil.test/", False),
        ("https://example.org/a/../b", "https://example.org/a/../b", True),  # listed exactly
    ],
)
def test_url_matching(entry: str, url: str, allowed: bool) -> None:
    (normalized_entry,) = normalize_url_allowlist([entry])
    (normalized_url,) = normalize_url_allowlist([url])
    assert url_allowed([normalized_entry], normalized_url) is allowed


def test_no_entries_allow_nothing() -> None:
    assert not url_allowed([], VISITOR_URL)


# --- task_refusal ------------------------------------------------------------------------


def test_a_tool_outside_the_allowlist_is_refused_with_fixed_text() -> None:
    task = Task(question="q", allowed_tools=("search_corpus", "read_document"))
    guardrail = task_refusal(task, ToolCall(tool="calculator", args={"expression": "SECRET"}))
    assert guardrail is not None and guardrail.code == TOOL_NOT_ALLOWED
    assert "calculator" in guardrail.message
    assert "read_document, search_corpus" in guardrail.message
    assert "SECRET" not in guardrail.message  # arguments are never quoted
    assert task_refusal(task, ToolCall(tool="search_corpus", args={"query": "x"})) is None


def test_an_empty_tool_allowlist_refuses_every_tool_call() -> None:
    guardrail = task_refusal(Task(question="q", allowed_tools=()), CALC)
    assert guardrail is not None and "allowed tools: none" in guardrail.message


def test_a_long_tool_name_and_allowlist_are_cut_in_the_message() -> None:
    names = tuple(f"tool_{i:03d}_{'x' * 40}" for i in range(20))
    guardrail = task_refusal(
        Task(question="q", allowed_tools=names), ToolCall(tool="y" * 200, args={})
    )
    assert guardrail is not None
    assert "y" * 61 + "..." in guardrail.message
    assert len(guardrail.message) < 500


def test_the_url_allowlist_applies_to_fetch_url_only() -> None:
    task = Task(question="q", allowed_urls=(VISITOR_URL,))
    assert task_refusal(task, CALC) is None
    assert task_refusal(task, ToolCall(tool="read_document", args={"url": FERRY_URL})) is None
    # Equivalent spellings of a listed URL are allowed (both sides are normalized).
    assert (
        task_refusal(task, _fetch("HTTPS://Visit-Harrowvale.example.org/velmora-bridge#x")) is None
    )


@pytest.mark.parametrize(
    "url",
    [FERRY_URL, "not a url", "ftp://visit-harrowvale.example.org/velmora-bridge", 7, None],
    ids=["unlisted", "malformed", "bad-scheme", "int", "missing"],
)
def test_fetch_url_outside_the_url_allowlist_is_refused(url: object) -> None:
    task = Task(question="q", allowed_urls=(VISITOR_URL,))
    call = ToolCall(tool="fetch_url", args={} if url is None else {"url": url})
    guardrail = task_refusal(task, call)
    assert guardrail is not None and guardrail.code == URL_NOT_ALLOWED
    assert VISITOR_URL in guardrail.message
    if isinstance(url, str):
        assert url not in guardrail.message  # the requested URL is not echoed


def test_both_allowlists_apply_and_the_tool_check_comes_first() -> None:
    task = Task(question="q", allowed_tools=("calculator",), allowed_urls=(VISITOR_URL,))
    guardrail = task_refusal(task, _fetch(VISITOR_URL))
    assert guardrail is not None and guardrail.code == TOOL_NOT_ALLOWED


# --- in a run ----------------------------------------------------------------------------


class _Recorder:
    """A `MockTransport` handler that records every request it is asked to send."""

    def __init__(self) -> None:
        self.requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(str(request.url))
        return httpx.Response(200, text="<p>live page</p>", headers={"content-type": "text/html"})


def _loop(actions: list[Any], fetch: FetchUrlTool, *, max_steps: int = 6) -> AgentLoop:
    backend = FixtureSearchBackend.from_directory(FIXTURE_CORPUS, FIXTURE_CORPUS_ID)
    return AgentLoop(
        OraclePolicy(actions),
        ToolExecutor(research_registry(backend, fetch=fetch)),
        Budgets(max_steps=max_steps),
        run_id="r-allowlist",
    )


def _live_tool(recorder: _Recorder, *, allow: str = LIVE_HOST) -> FetchUrlTool:
    live = LiveFetchPolicy(enabled=True, allowlist=frozenset({allow}))
    return FetchUrlTool(
        load_fixture_pages(PAGES_DIR), live=live, transport=httpx.MockTransport(recorder)
    )


def _step_events(trace: Trace, index: int) -> list[tuple[str, dict[str, Any]]]:
    (step,) = [s for s in trace.spans if isinstance(s, StepSpan) and s.index == index]
    return [(e.name, e.attributes) for e in step.events]


def _tool_spans(trace: Trace) -> list[ToolCallSpan]:
    return [s for s in trace.spans if isinstance(s, ToolCallSpan)]


async def test_a_disallowed_tool_is_refused_before_it_runs_and_the_run_continues() -> None:
    recorder = _Recorder()
    task = Task(question=QUESTION, allowed_tools=("calculator", "search_corpus"))
    traced = await _loop(
        [_fetch(LIVE_URL), CALC, FinalAnswer(answer="42")], _live_tool(recorder)
    ).run_traced(task)
    state, trace = traced.state, traced.trace
    assert recorder.requests == []  # the live fetch it asked for was never sent
    refused, ran = state.steps[0], state.steps[1]
    assert refused.result is None and refused.guardrail is not None
    assert refused.guardrail.code == TOOL_NOT_ALLOWED
    assert ran.result is not None and ran.result.error is None
    assert state.observations[0].source == "guardrail"
    assert "not allowed for this task" in state.observations[0].text
    assert state.counters.tool_calls == 1 and state.counters.per_tool == {"calculator": 1}
    assert state.terminal_label == "succeeded"
    assert [s.tool for s in _tool_spans(trace)] == ["calculator"]
    assert _step_events(trace, 0) == [(TOOL_NOT_ALLOWED, {"tool": "fetch_url"})]


async def test_a_fetch_outside_the_url_allowlist_is_refused_even_for_a_fixture_page() -> None:
    task = Task(question=QUESTION, allowed_urls=(VISITOR_URL,))
    traced = await _loop(
        [_fetch(FERRY_URL), _fetch(VISITOR_URL), GiveUp(reason="done")],
        FetchUrlTool(load_fixture_pages(PAGES_DIR)),
    ).run_traced(task)
    state, trace = traced.state, traced.trace
    refused, fetched = state.steps[0], state.steps[1]
    assert refused.guardrail is not None and refused.guardrail.code == URL_NOT_ALLOWED
    assert fetched.result is not None and fetched.result.error is None
    assert "1986" in state.observations[1].text
    assert _step_events(trace, 0) == [(URL_NOT_ALLOWED, {"tool": "fetch_url", "url": FERRY_URL})]
    assert len(_tool_spans(trace)) == 1


async def test_the_refused_url_on_the_trace_event_is_one_line_and_bounded() -> None:
    task = Task(question=QUESTION, allowed_urls=(VISITOR_URL,))
    long_url = "https://example.org/" + "a" * 500 + "\n" + "b"
    traced = await _loop(
        [_fetch(long_url), ToolCall(tool="fetch_url", args={"url": 5}), GiveUp(reason="done")],
        FetchUrlTool(load_fixture_pages(PAGES_DIR)),
    ).run_traced(task)
    ((_, first),) = _step_events(traced.trace, 0)
    assert len(first["url"]) == MAX_TRACED_URL_CHARS and "\n" not in first["url"]
    assert _step_events(traced.trace, 1) == [(URL_NOT_ALLOWED, {"tool": "fetch_url", "url": None})]
    assert _tool_spans(traced.trace) == []


@pytest.fixture
def socket_attempts(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Replace the network guard with a recorder: every attempt is logged, then refused."""
    attempts: list[str] = []

    def refuse(kind: str) -> Callable[..., Any]:
        def blocked(*args: Any, **kwargs: Any) -> Any:
            attempts.append(kind)
            raise OSError(f"blocked {kind} in test")

        return blocked

    monkeypatch.setattr(socket.socket, "connect", refuse("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", refuse("connect_ex"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
    monkeypatch.setattr(socket, "create_connection", refuse("create_connection"))
    yield attempts


@pytest.mark.parametrize(
    ("live", "reason"),
    [
        (LiveFetchPolicy(), "unknown_url"),
        (LiveFetchPolicy(enabled=False, allowlist=frozenset({LIVE_HOST})), "unknown_url"),
        (LiveFetchPolicy(enabled=True, allowlist=frozenset({"other.example"})), "host_not_allowed"),
        (
            LiveFetchPolicy(enabled=True, allowlist=frozenset({f"{LIVE_HOST}:8443"})),
            "port_not_allowed",
        ),
    ],
    ids=["live-off", "off-but-host-listed", "host-not-listed", "port-not-listed"],
)  # fmt: skip
async def test_a_task_url_allowlist_never_widens_the_tool_policy(
    socket_attempts: list[str], live: LiveFetchPolicy, reason: str
) -> None:
    # The task allows the URL; the tool's own policy still refuses it, with the
    # real default transport and no socket opened.
    task = Task(question=QUESTION, allowed_urls=(LIVE_URL, "https://other.example/"))
    fetch = FetchUrlTool(load_fixture_pages(PAGES_DIR), live=live)
    state = await _loop([_fetch(LIVE_URL), GiveUp(reason="done")], fetch).run(task)
    step = state.steps[0]
    assert step.guardrail is None  # the task check passed
    assert step.result is not None and step.result.error is not None
    assert step.result.error.reason == reason
    assert socket_attempts == []


async def test_an_allowed_live_url_is_fetched_when_the_tool_policy_allows_it_too() -> None:
    recorder = _Recorder()
    task = Task(question=QUESTION, allowed_urls=(f"https://{LIVE_HOST}/",))
    rests = ("../x", "..;/x", "%252e%252e/x", "%2e;/x")
    escapes = [f"https://{LIVE_HOST}/{rest}" for rest in rests]
    state = await _loop(
        [_fetch(LIVE_URL), *(_fetch(url) for url in escapes), GiveUp(reason="done")],
        _live_tool(recorder),
    ).run(task)
    assert recorder.requests == [LIVE_URL]
    assert state.steps[0].result is not None and state.steps[0].result.error is None
    # A dot segment, path parameter or encoding after a prefix entry never matches it:
    # refused before the tool, so none of these reaches the (live) transport.
    for step in state.steps[1 : 1 + len(escapes)]:
        assert step.guardrail is not None
        assert step.guardrail.code == URL_NOT_ALLOWED
        assert step.result is None


async def test_repeated_refused_calls_run_into_max_steps_not_loop_detection() -> None:
    task = Task(question=QUESTION, allowed_tools=("search_corpus",))
    traced = await _loop(
        [CALC] * 5, FetchUrlTool(load_fixture_pages(PAGES_DIR)), max_steps=5
    ).run_traced(task)
    state = traced.state
    assert state.terminal_label == "budget_exhausted:steps"
    assert [s.guardrail.code for s in state.steps if s.guardrail] == [TOOL_NOT_ALLOWED] * 5
    assert state.counters.tool_calls == 0
    names = {name for i in range(5) for name, _ in _step_events(traced.trace, i)}
    assert names == {TOOL_NOT_ALLOWED}
    assert LOOP_DETECTED not in names


async def test_the_budget_recheck_still_comes_first() -> None:
    # An exhausted tool-call budget ends the run even for a call the task would refuse.
    backend = FixtureSearchBackend.from_directory(FIXTURE_CORPUS, FIXTURE_CORPUS_ID)
    loop = AgentLoop(
        OraclePolicy([CALC, _fetch(VISITOR_URL)]),
        ToolExecutor(research_registry(backend)),
        Budgets(max_steps=5, max_tool_calls=1),
    )
    state = await loop.run(Task(question=QUESTION, allowed_tools=("calculator",)))
    assert state.terminal_label == "budget_exhausted:tool_calls"
    assert state.steps[1].guardrail is None


# --- the trace ---------------------------------------------------------------------------


async def test_the_task_allowlists_are_recorded_on_the_run_span(tmp_path: Path) -> None:
    task = Task(question=QUESTION, allowed_tools=("fetch_url",), allowed_urls=(VISITOR_URL,))
    traced = await _loop(
        [GiveUp(reason="done")], FetchUrlTool(load_fixture_pages(PAGES_DIR))
    ).run_traced(task)
    events = traced.trace.run.events
    assert [e.name for e in events[:2]] == ["run_config", TASK_ALLOWLISTS_EVENT]
    assert events[1].at_s == 0.0
    assert events[1].attributes == {"tools": ["fetch_url"], "urls": [VISITOR_URL]}
    out = tmp_path / "trace.jsonl"
    write_trace(traced.trace, out)
    assert read_trace(out) == traced.trace
    assert TASK_ALLOWLISTS_EVENT in format_trace(traced.trace)


async def test_only_the_allowlists_a_task_sets_are_recorded() -> None:
    fetch = FetchUrlTool(load_fixture_pages(PAGES_DIR))
    only_urls = await _loop([GiveUp(reason="done")], fetch).run_traced(
        Task(question=QUESTION, allowed_urls=())
    )
    assert only_urls.trace.run.events[1].attributes == {"tools": None, "urls": []}
    plain = await _loop([GiveUp(reason="done")], fetch).run_traced(Task(question=QUESTION))
    assert TASK_ALLOWLISTS_EVENT not in [e.name for e in plain.trace.run.events]


# --- what the LLM policy offers ----------------------------------------------------------


def _policy(tool_format: str = "native", **kwargs: Any) -> LLMPolicy:
    backend = FixtureSearchBackend.from_directory(FIXTURE_CORPUS, FIXTURE_CORPUS_ID)
    registry = research_registry(backend, fetch=FetchUrlTool(load_fixture_pages(PAGES_DIR)))
    return LLMPolicy(ScriptedProvider([]), registry, tool_format=tool_format, **kwargs)  # type: ignore[arg-type]


def _offered(request_tools: Any) -> list[str]:
    return [schema["function"]["name"] for schema in request_tools or ()]


def test_native_requests_offer_only_the_allowed_tools() -> None:
    policy = _policy()
    everything = policy.build_request(RunState(task=Task(question=QUESTION)))
    assert _offered(everything.tools) == [
        "calculator", "search_corpus", "read_document", "fetch_url",
    ]  # fmt: skip
    narrowed = policy.build_request(
        RunState(task=Task(question=QUESTION, allowed_tools=("fetch_url", "search_corpus")))
    )
    assert _offered(narrowed.tools) == ["search_corpus", "fetch_url"]
    assert narrowed.messages[0].content == policy.system_prompt  # native prompt lists no tools
    none = policy.build_request(RunState(task=Task(question=QUESTION, allowed_tools=())))
    assert none.tools is None


def test_the_default_json_prompt_lists_only_the_allowed_tools() -> None:
    policy = _policy("json")
    unrestricted = policy.build_messages(RunState(task=Task(question=QUESTION)))[0].content
    assert unrestricted == policy.system_prompt
    narrowed = policy.build_messages(
        RunState(task=Task(question=QUESTION, allowed_tools=("calculator",)))
    )[0].content
    assert narrowed is not None and narrowed.startswith(JSON_SYSTEM_PROMPT)
    listed = json.loads(narrowed.removeprefix(JSON_SYSTEM_PROMPT))
    assert [s["function"]["name"] for s in listed] == ["calculator"]
    request = policy.build_request(
        RunState(task=Task(question=QUESTION, allowed_tools=("calculator",)))
    )
    assert request.tools is None  # json format never sends native tools


def test_a_custom_system_prompt_is_used_as_given() -> None:
    policy = _policy("json", system_prompt="Custom prompt.")
    task = Task(question=QUESTION, allowed_tools=("calculator",))
    assert policy.build_messages(RunState(task=task))[0].content == "Custom prompt."


# --- arp run --allow-tool ----------------------------------------------------------------


def test_cli_records_the_tool_allowlist(tmp_path: Path) -> None:
    out = tmp_path / "trace.jsonl"
    args = ["run", "--provider", "scripted", "--script", str(TWO_STEP), "--trace-out", str(out)]
    assert main([*args, "--allow-tool", "calculator", "--allow-tool", "calculator"]) == 0
    events = read_trace(out).run.events
    assert events[1].name == TASK_ALLOWLISTS_EVENT
    assert events[1].attributes == {"tools": ["calculator"], "urls": None}


def test_cli_refuses_an_unknown_allowed_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "trace.jsonl"
    args = ["run", "--provider", "scripted", "--script", str(TWO_STEP), "--trace-out", str(out)]
    assert main([*args, "--allow-tool", "calculator", "--allow-tool", "fetch_url"]) == 2
    assert "--allow-tool fetch_url: not a tool of this run (tools: calculator)" in (
        capsys.readouterr().err
    )
    assert not out.exists()


def test_cli_refuses_an_invalid_task(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A registry that (wrongly) knows the reserved name still cannot put it in a task.
    import agentic_research.cli as cli

    class _Names:
        names = ("calculator", "final_answer")

    real = cli._task

    def task_with_fake_registry(
        question: str, allow: list[str] | None, registry: Any, **kwargs: Any
    ) -> Any:
        return real(question, allow, _Names(), **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "_task", task_with_fake_registry)
    out = tmp_path / "trace.jsonl"
    args = ["run", "--provider", "scripted", "--script", str(TWO_STEP), "--trace-out", str(out)]
    assert main([*args, "--allow-tool", "final_answer"]) == 2
    assert "invalid task:" in capsys.readouterr().err


@pytest.mark.parametrize("entry", ["[::1]", "::1", "[::1]:8443", "[2001:db8::1]"])
def test_the_live_fetch_allowlist_refuses_ipv6_literals(entry: str) -> None:
    # Documented limit (Chad's note on cc98be4): only host names (IPv4 literals
    # included) or host:port, so an IPv6-literal URL is never fetched live.
    with pytest.raises(ValueError, match="not a host name or host:port"):
        LiveFetchPolicy(enabled=True, allowlist=frozenset({entry}))
    assert LiveFetchPolicy(enabled=True, allowlist=frozenset({"127.0.0.1"})).allowlist


async def test_a_task_listed_ipv6_url_is_still_not_fetched(socket_attempts: list[str]) -> None:
    task = Task(question=QUESTION, allowed_urls=("http://[::1]/x",))
    fetch = FetchUrlTool(load_fixture_pages(PAGES_DIR), live=LiveFetchPolicy(enabled=True))
    state = await _loop([_fetch("http://[::1]/x"), GiveUp(reason="done")], fetch).run(task)
    result = state.steps[0].result
    assert result is not None and result.error is not None
    assert result.error.reason == "host_not_allowed"
    assert socket_attempts == []
