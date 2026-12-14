"""``arp run`` with ``fetch_url`` (``--pages DIR``, the live-fetch environment
and ``--allow-url``) and the run span's ``fetch_config`` event (ADR-0007).

No model calls and no network: pages come from the suite's ``tasks/v1/pages.json``, and
the live-fetch cases use the socket recorder to show that no socket is opened
for a host outside ``ARP_FETCH_ALLOWLIST``.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_research.agent.loop import fetch_config
from agentic_research.backends.base import StoredDocument, sha256_hex
from agentic_research.cli import main
from agentic_research.tools.builtin import default_registry, research_registry
from agentic_research.tools.calculator import CalculatorTool
from agentic_research.tools.fetch import (
    FETCH_URL,
    FetchUrlTool,
    LiveFetchPolicy,
    html_to_text,
    load_fixture_pages,
)
from agentic_research.tools.registry import ToolRegistry
from agentic_research.trace import (
    FETCH_CONFIG_EVENT,
    RUN_CONFIG_EVENT,
    TASK_ALLOWLISTS_EVENT,
    TOOL_REGISTRY_EVENT,
    FetchConfig,
    ToolCallSpan,
    Trace,
    read_trace,
)
from rag_index import FIXTURE_CORPUS, FIXTURE_CORPUS_ID, FIXTURE_PAGES, build_index

PAGES_DIR = FIXTURE_PAGES
VELMORA_URL = "https://visit-harrowvale.example.org/velmora-bridge"
TOLL_URL = "https://osk-river-trust.example.com/notices/2024-tolls"
FERRY_URL = "https://osk-river-trust.example.com/ferry/timetable"
QUESTION = "When did the Velmora Bridge visitor centre open?"


def _fetch(url: str, **args: Any) -> dict[str, Any]:
    return {"kind": "tool_call", "tool": FETCH_URL, "args": {"url": url, **args}}


ANSWER: dict[str, Any] = {"kind": "final_answer", "answer": "1986"}
GIVE_UP: dict[str, Any] = {"kind": "give_up", "reason": "no_answer"}


def _trajectory(tmp_path: Path, actions: list[dict[str, Any]]) -> Path:
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(actions), encoding="utf-8")
    return path


def _run(tmp_path: Path, actions: list[dict[str, Any]], *extra: str) -> tuple[int, Path]:
    out = tmp_path / "trace.jsonl"
    args = [
        "run",
        "--provider",
        "oracle",
        "--trajectory",
        str(_trajectory(tmp_path, actions)),
        "--question",
        QUESTION,
        "--trace-out",
        str(out),
        *extra,
    ]
    return main(args), out


def _tool_spans(trace: Trace) -> list[ToolCallSpan]:
    return [s for s in trace.spans if isinstance(s, ToolCallSpan)]


def _step_events(trace: Trace) -> list[tuple[str, dict[str, Any]]]:
    return [
        (e.name, dict(e.attributes)) for s in trace.spans if s is not trace.run for e in s.events
    ]


@pytest.fixture
def socket_attempts(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Replace the network guard with a recorder: every attempt is logged, then refused."""
    attempts: list[str] = []

    def refuse(kind: str) -> Callable[..., Any]:
        def blocked(*args: Any, **kwargs: Any) -> Any:
            attempts.append(kind)
            raise OSError(f"socket recorder: {kind} refused")

        return blocked

    monkeypatch.setattr(socket.socket, "connect", refuse("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", refuse("connect_ex"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
    monkeypatch.setattr(socket, "create_connection", refuse("create_connection"))
    yield attempts


# --- --pages DIR ------------------------------------------------------------------------


def test_pages_give_the_run_fetch_url_over_fixture_pages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(tmp_path, [_fetch(VELMORA_URL), ANSWER], "--pages", str(PAGES_DIR))
    assert code == 0
    stdout = capsys.readouterr().out
    assert "fetch_url: 3 fixture page(s), live fetch off" in stdout
    assert "answer: 1986" in stdout
    trace = read_trace(out)
    [span] = _tool_spans(trace)
    assert span.tool == FETCH_URL and span.error is None and span.output is not None
    assert span.output["origin"] == "fixture"
    assert span.output["url"] == VELMORA_URL
    page = html_to_text(
        (PAGES_DIR / "pages" / "velmora-visitor-centre.html").read_text(encoding="utf-8")
    )
    assert span.output["text"] == page.text and span.output["content_hash"] == page.content_hash


def test_the_trace_records_the_fetch_configuration(tmp_path: Path) -> None:
    code, out = _run(tmp_path, [_fetch(VELMORA_URL), ANSWER], "--pages", str(PAGES_DIR))
    assert code == 0
    events = read_trace(out).run.events
    assert [e.name for e in events] == [RUN_CONFIG_EVENT, TOOL_REGISTRY_EVENT, FETCH_CONFIG_EVENT]
    assert events[1].attributes == {"tools": ["calculator", FETCH_URL]}
    expected = FetchUrlTool(load_fixture_pages(PAGES_DIR)).pages_sha256
    assert events[2].at_s == 0.0
    assert events[2].attributes == {
        "fixture_pages": 3,
        "pages_sha256": expected,
        "page_documents": 0,
        "live": False,
        "live_allowlist": [],
    }
    FetchConfig.model_validate(events[2].attributes)


def test_without_pages_or_live_fetch_the_run_has_no_fetch_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(tmp_path, [_fetch(VELMORA_URL), GIVE_UP])
    assert code == 1
    assert "fetch_url:" not in capsys.readouterr().out
    trace = read_trace(out)
    assert [e.name for e in trace.run.events] == [
        RUN_CONFIG_EVENT,
        TOOL_REGISTRY_EVENT,
        "abstained",
    ]
    assert trace.run.events[1].attributes == {"tools": ["calculator"]}
    [span] = _tool_spans(trace)
    assert span.error is not None and span.error.reason == "unknown_tool"


def test_unknown_urls_are_refused_with_live_fetch_off(
    tmp_path: Path, socket_attempts: list[str]
) -> None:
    code, out = _run(tmp_path, [_fetch("https://example.org/"), GIVE_UP], "--pages", str(PAGES_DIR))
    assert code == 1
    [span] = _tool_spans(read_trace(out))
    assert span.error is not None and span.error.reason == "unknown_url"
    assert socket_attempts == []


def _write_pages(root: Path, index: object, files: dict[str, str] | None = None) -> Path:
    root.mkdir()
    (root / "pages.json").write_text(
        index if isinstance(index, str) else json.dumps(index), encoding="utf-8"
    )
    for name, text in (files or {}).items():
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("index", "files", "message"),
    [
        (None, None, "cannot read pages"),
        ("{not json", None, "invalid pages"),
        ({"pages": "x"}, None, "must hold a 'pages' list"),
        ({"pages": [{"url": "https://a.example/", "file": "../x.html"}]}, None, "not a file"),
        ({"pages": [{"url": "ftp://a.example/", "file": "a.html"}]}, {"a.html": "x"}, "http"),
        ({"pages": []}, None, "lists no pages"),
    ],
)
def test_bad_pages_exit_2_before_any_trace(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    index: object,
    files: dict[str, str] | None,
    message: str,
) -> None:
    pages = tmp_path / "pages"
    if index is not None:
        _write_pages(pages, index, files)
    code, out = _run(tmp_path, [GIVE_UP], "--pages", str(pages))
    assert code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_citing_a_page_under_a_made_up_doc_id_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # With a corpus the pages are bound to their indexed documents (citable,
    # see test_page_documents.py), but a citation must use the doc_id fetch_url
    # returned: an unknown doc_id is invalid_citation (ADR-0007 amendment).
    index = build_index(FIXTURE_CORPUS, tmp_path / "index", FIXTURE_CORPUS_ID)
    page = html_to_text(
        (PAGES_DIR / "pages" / "velmora-visitor-centre.html").read_text(encoding="utf-8")
    )
    quote = "It opened in 1986, on the bridge's 75th anniversary."
    start = page.text.index(quote)
    citation = {
        "doc_id": "0123456789abcdef",
        "start": start,
        "end": start + len(quote),
        "quote": quote,
        "content_hash": page.content_hash,
    }
    answer = {**ANSWER, "claims": [{"text": "It opened in 1986.", "citations": [citation]}]}
    code, out = _run(
        tmp_path,
        [_fetch(VELMORA_URL), answer, GIVE_UP],
        "--pages",
        str(PAGES_DIR),
        "--index",
        str(index),
        "--corpus-id",
        FIXTURE_CORPUS_ID,
    )
    assert code == 1
    stdout = capsys.readouterr().out
    assert "verifier: citations" in stdout and "fetch_url: 3 fixture page(s) (3 citable)" in stdout
    trace = read_trace(out)
    rejected = [a for name, a in _step_events(trace) if name == "answer_rejected"]
    assert len(rejected) == 1 and rejected[0]["reason"] == "invalid_citation"
    assert trace.run.status == "abstained"


# --- the live-fetch environment ----------------------------------------------------------


def test_live_fetch_from_the_environment_without_pages(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    socket_attempts: list[str],
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "true")
    monkeypatch.setenv("ARP_FETCH_ALLOWLIST", "Example.org, docs.example.org:8443")
    code, out = _run(tmp_path, [_fetch("https://other.example.net/"), GIVE_UP])
    assert code == 1
    assert (
        "fetch_url: 0 fixture page(s), live fetch on "
        "(allowlist: docs.example.org:8443, example.org)" in capsys.readouterr().out
    )
    trace = read_trace(out)
    [span] = _tool_spans(trace)
    assert span.error is not None and span.error.reason == "host_not_allowed"
    assert socket_attempts == []
    registry, config = trace.run.events[1:3]
    assert registry.attributes == {"tools": ["calculator", FETCH_URL]}
    assert config.name == FETCH_CONFIG_EVENT
    assert config.attributes["live"] is True
    assert config.attributes["fixture_pages"] == 0
    assert config.attributes["live_allowlist"] == ["docs.example.org:8443", "example.org"]


def test_an_allowlisted_live_host_is_really_attempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, socket_attempts: list[str]
) -> None:
    # Control for the test above: the CLI wiring does reach the network for
    # an allowlisted host (the recorder refuses it, so the call fails).
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "yes")
    monkeypatch.setenv("ARP_FETCH_ALLOWLIST", "example.org")
    code, out = _run(tmp_path, [_fetch("https://example.org/a"), GIVE_UP])
    assert code == 1
    assert socket_attempts
    spans = _tool_spans(read_trace(out))
    assert spans and all(s.error is not None for s in spans)


def test_fixture_pages_win_over_live_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, socket_attempts: list[str]
) -> None:
    monkeypatch.setenv("ARP_ALLOW_LIVE_FETCH", "true")
    monkeypatch.setenv("ARP_FETCH_ALLOWLIST", "visit-harrowvale.example.org")
    code, out = _run(tmp_path, [_fetch(VELMORA_URL), ANSWER], "--pages", str(PAGES_DIR))
    assert code == 0
    [span] = _tool_spans(read_trace(out))
    assert span.output is not None and span.output["origin"] == "fixture"
    assert socket_attempts == []


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ARP_ALLOW_LIVE_FETCH": "maybe"}, "ARP_ALLOW_LIVE_FETCH must be true or false"),
        (
            {"ARP_ALLOW_LIVE_FETCH": "true", "ARP_FETCH_ALLOWLIST": "*.example.org"},
            "ARP_FETCH_ALLOWLIST: allowlist entry",
        ),
    ],
)
def test_bad_live_fetch_settings_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    message: str,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    code, out = _run(tmp_path, [GIVE_UP])
    assert code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_the_live_fetch_env_is_cleared_for_tests() -> None:
    import os

    assert "ARP_ALLOW_LIVE_FETCH" not in os.environ
    assert "ARP_FETCH_ALLOWLIST" not in os.environ


# --- --allow-url ---------------------------------------------------------------------------


def test_allow_url_narrows_fetch_url_for_the_task(tmp_path: Path) -> None:
    actions = [_fetch(FERRY_URL), _fetch(TOLL_URL), GIVE_UP]
    code, out = _run(
        tmp_path,
        actions,
        "--pages",
        str(PAGES_DIR),
        "--allow-url",
        "https://osk-river-trust.example.com/notices/",
    )
    assert code == 1
    trace = read_trace(out)
    names = [e.name for e in trace.run.events]
    assert names == [
        RUN_CONFIG_EVENT,
        TASK_ALLOWLISTS_EVENT,
        TOOL_REGISTRY_EVENT,
        FETCH_CONFIG_EVENT,
        "abstained",
    ]
    assert trace.run.events[1].attributes == {
        "tools": None,
        "urls": ["https://osk-river-trust.example.com/notices/"],
    }
    refused = [a for name, a in _step_events(trace) if name == "url_not_allowed"]
    assert len(refused) == 1 and refused[0]["url"] == FERRY_URL
    [span] = _tool_spans(trace)  # only the allowed call ran
    assert span.output is not None and span.output["url"] == TOLL_URL


def test_allow_url_still_meets_the_tools_own_checks(
    tmp_path: Path, socket_attempts: list[str]
) -> None:
    # Listed for the task, but not a fixture page and live fetch is off.
    code, out = _run(
        tmp_path,
        [_fetch("https://example.org/x"), GIVE_UP],
        "--pages",
        str(PAGES_DIR),
        "--allow-url",
        "https://example.org/x",
    )
    assert code == 1
    [span] = _tool_spans(read_trace(out))
    assert span.error is not None and span.error.reason == "unknown_url"
    assert socket_attempts == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--allow-url", VELMORA_URL], "--allow-url needs fetch_url in the run"),
        (
            ["--pages", str(PAGES_DIR), "--allow-tool", "calculator", "--allow-url", VELMORA_URL],
            "--allow-url cannot apply: --allow-tool does not list fetch_url",
        ),
        (["--pages", str(PAGES_DIR), "--allow-url", "ftp://example.org/"], "invalid task:"),
    ],
)
def test_unusable_allow_url_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    code, out = _run(tmp_path, [GIVE_UP], *extra)
    assert code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_allow_tool_and_allow_url_together(tmp_path: Path) -> None:
    code, out = _run(
        tmp_path,
        [_fetch(VELMORA_URL), ANSWER],
        "--pages",
        str(PAGES_DIR),
        "--allow-tool",
        FETCH_URL,
        "--allow-url",
        VELMORA_URL,
    )
    assert code == 0
    assert read_trace(out).run.events[1].attributes == {
        "tools": [FETCH_URL],
        "urls": [VELMORA_URL],
    }


# --- fetch_config / pages_sha256 -----------------------------------------------------------


def _markup_only(html: str) -> str:
    """``html`` with markup changes only: attributes, a comment, a span, a style rule."""
    return (
        html.replace("<p>", '<p class="lead" data-x="1">')
        .replace("<h1>", "<!-- redesign --><h1 id='top'>")
        .replace("It opened in 1986", "<span>It opened</span> in 1986")
        .replace("font-family: serif;", "font-family: sans-serif; color: navy;")
        + "\n\n"
    )


def test_pages_digest_is_order_free_and_tracks_the_served_pages() -> None:
    pages = load_fixture_pages(PAGES_DIR)
    digest = FetchUrlTool(pages).pages_sha256
    assert FetchUrlTool(dict(reversed(list(pages.items())))).pages_sha256 == digest
    # Equivalent URL spellings normalize to the same key, so the same digest.
    respelled = {u.replace("https://", "HTTPS://"): h for u, h in pages.items()}
    assert FetchUrlTool(respelled).pages_sha256 == digest
    fewer = {u: h for u, h in pages.items() if u != TOLL_URL}
    assert FetchUrlTool(fewer).pages_sha256 != digest
    empty = FetchUrlTool().pages_sha256
    assert len(empty) == 64 and empty not in (digest, FetchUrlTool(fewer).pages_sha256)


def test_a_markup_only_html_edit_keeps_the_pages_digest() -> None:
    pages = load_fixture_pages(PAGES_DIR)
    restyled = _markup_only(pages[VELMORA_URL])
    assert restyled != pages[VELMORA_URL]
    assert html_to_text(restyled) == html_to_text(pages[VELMORA_URL])
    digest = FetchUrlTool(pages).pages_sha256
    assert FetchUrlTool({**pages, VELMORA_URL: restyled}).pages_sha256 == digest


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("It opened in 1986", "It opened in 1987"),  # served text
        ("<title>Velmora Bridge", "<title>Velmora Crossing"),  # title, text unchanged
        ("<template><p>", "<div><p>"),  # hidden text made visible
    ],
)
def test_a_title_or_text_edit_changes_the_pages_digest(old: str, new: str) -> None:
    pages = load_fixture_pages(PAGES_DIR)
    edited = pages[VELMORA_URL].replace(old, new)
    assert edited != pages[VELMORA_URL]
    digest = FetchUrlTool(pages).pages_sha256
    assert FetchUrlTool({**pages, VELMORA_URL: edited}).pages_sha256 != digest


def test_the_pages_digest_counts_a_bound_pages_doc_id_and_stored_text() -> None:
    html = load_fixture_pages(PAGES_DIR)[VELMORA_URL]
    text = html_to_text(html).text
    unbound = FetchUrlTool({VELMORA_URL: html}).pages_sha256

    def stored(doc_id: str, body: str) -> StoredDocument:
        return StoredDocument(
            doc_id=doc_id, source="pages/v.txt", content_hash=sha256_hex(body), text=body
        )

    def bound(document: StoredDocument) -> str:
        return FetchUrlTool({VELMORA_URL: html}, documents={VELMORA_URL: document}).pages_sha256

    same_text = bound(stored("0123456789abcdef", text))
    assert same_text != unbound  # the doc_id is part of what is served
    assert bound(stored("fedcba9876543210", text)) != same_text
    assert bound(stored("0123456789abcdef", text + " ")) != same_text


def test_fetch_config_reads_the_registrys_builtin_fetch_url() -> None:
    assert fetch_config(default_registry()) is None
    live = LiveFetchPolicy(enabled=True, allowlist=frozenset({"b.example", "a.example:8080"}))
    tool = FetchUrlTool({VELMORA_URL: "<p>x</p>"}, live=live)
    config = fetch_config(default_registry(fetch=tool))
    assert config == FetchConfig(
        fixture_pages=1,
        pages_sha256=tool.pages_sha256,
        live=True,
        live_allowlist=["a.example:8080", "b.example"],
    )


def test_a_custom_fetch_url_gets_no_fetch_config() -> None:
    class CustomFetch(CalculatorTool):
        name = FETCH_URL

    assert fetch_config(ToolRegistry([CustomFetch()])) is None


def test_research_and_default_registries_take_fetch() -> None:
    from agentic_research.backends import FixtureSearchBackend

    tool = FetchUrlTool()
    assert FETCH_URL in default_registry(fetch=tool)
    assert FETCH_URL not in default_registry()
    backend = FixtureSearchBackend.from_directory(FIXTURE_CORPUS, corpus_id=FIXTURE_CORPUS_ID)
    assert FETCH_URL in research_registry(backend, fetch=tool)


def test_the_readme_fetch_example_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trajectory = Path(__file__).parent / "fixtures" / "trajectories" / "visitor_centre_fetch.json"
    out = tmp_path / "trace.jsonl"
    args = ["run", "--provider", "oracle", "--trajectory", str(trajectory)]
    args += ["--question", QUESTION, "--pages", str(PAGES_DIR)]
    args += ["--allow-url", "https://visit-harrowvale.example.org/", "--trace-out", str(out)]
    assert main(args) == 0
    assert "answer: 1986" in capsys.readouterr().out
    [span] = _tool_spans(read_trace(out))
    assert span.output is not None and span.output["origin"] == "fixture"
