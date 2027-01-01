"""Command-line entry point (`arp`).

Implemented: ``arp tools schema``, ``arp doctor``, ``arp probe tool-calls``,
``arp run --provider scripted|oracle`` (optionally over a corpus with
``--index DIR --corpus-id ID``, with ``fetch_url`` over fixture pages from
``--pages DIR`` and/or live fetch from ``ARP_ALLOW_LIVE_FETCH``),
``arp pages build`` (fixture pages as corpus documents, ADR-0007) and
``arp trace show FILE`` and
``arp eval`` (oracle and heuristic modes).
Later milestones add the other eval modes and model-backed ``run`` providers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from agentic_research import __version__
from agentic_research.agent import AgentLoop, Budgets, Task
from agentic_research.agent.policy import Policy
from agentic_research.agent.state import RunStatus
from agentic_research.agent.verifier import AcceptAll, Verifier
from agentic_research.backends.base import BackendError
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.citations import CitationVerifier
from agentic_research.eval.report import NewFileError, write_new_file
from agentic_research.eval.runner import (
    EVAL_MODES,
    EVAL_SPLITS,
    EvalLaunchError,
    report_json,
    run_eval,
)
from agentic_research.policies import LLMPolicy
from agentic_research.policies.oracle import OraclePolicy
from agentic_research.preflight import run_doctor
from agentic_research.probe import run_probe_cli
from agentic_research.providers.scripted import SCRIPTED_MODEL, ScriptedProvider, load_script
from agentic_research.tools.builtin import catalog_schemas, default_registry, research_registry
from agentic_research.tools.executor import ToolExecutor
from agentic_research.tools.fetch import (
    ALLOWLIST_ENV,
    FETCH_URL,
    LIVE_FETCH_ENV,
    FetchUrlTool,
    FixturePage,
    LiveFetchPolicy,
    load_page_manifest,
)
from agentic_research.tools.pages import bind_page_documents, build_page_documents
from agentic_research.tools.registry import ToolRegistry
from agentic_research.trace import TraceError, TracePublishError, publish_trace, read_trace
from agentic_research.trace.schema import CorpusConfig, ToolFormat
from agentic_research.trace.show import format_trace

#: Where ``arp run`` writes traces when ``--trace-out`` is not given.
DEFAULT_TRACE_DIR = Path("traces")


@dataclass(frozen=True)
class _PolicySetup:
    policy: Policy
    question: str
    provider: str
    model: str | None
    tool_format: ToolFormat | None


def _tools_schema(args: argparse.Namespace) -> int:
    schemas = catalog_schemas()
    if args.tool is not None:
        names = [s["function"]["name"] for s in schemas]
        if args.tool not in names:
            known = ", ".join(names)
            print(f"arp: unknown tool {args.tool!r} (known: {known})", file=sys.stderr)
            return 2
        schemas = [s for s in schemas if s["function"]["name"] == args.tool]
    print(json.dumps(schemas, indent=2, ensure_ascii=False))
    return 0


def _doctor(_args: argparse.Namespace) -> int:
    report = run_doctor()
    print(report.format())
    return 0 if report.ok else 1


def _probe_tool_calls(_args: argparse.Namespace) -> int:
    return run_probe_cli()


def _fail(message: str) -> int:
    print(f"arp: {message}", file=sys.stderr)
    return 2


def _default_run_id() -> str:
    return datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")


def _load_policy(args: argparse.Namespace, registry: ToolRegistry) -> _PolicySetup | str:
    """The run's policy from ``--provider`` and its file, or an error message."""
    if args.provider == "oracle":
        if args.script is not None:
            return "--script is for --provider scripted; the oracle takes --trajectory FILE"
        if args.trajectory is None:
            return "--provider oracle needs --trajectory FILE"
        if not args.question:
            return "--provider oracle needs --question (a trajectory has none)"
        try:
            oracle = OraclePolicy.load(args.trajectory)
        except OSError as exc:
            return f"cannot read trajectory {args.trajectory}: {exc.strerror or exc}"
        except ValidationError as exc:
            first = exc.errors(include_url=False, include_input=False)[0]
            where = ".".join(str(part) for part in first["loc"]) or "trajectory"
            return f"invalid trajectory {args.trajectory}: {where}: {first['msg']}"
        except ValueError as exc:
            return f"invalid trajectory {args.trajectory}: {exc}"
        return _PolicySetup(oracle, args.question, provider="none", model=None, tool_format=None)
    if args.trajectory is not None:
        return "--trajectory is for --provider oracle; the scripted provider takes --script FILE"
    if args.script is None:
        return "--provider scripted needs --script FILE"
    try:
        script = load_script(args.script)
    except OSError as exc:
        return f"cannot read script {args.script}: {exc.strerror or exc}"
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "script"
        return f"invalid script {args.script}: {where}: {first['msg']}"
    question = args.question if args.question is not None else script.question
    if not question:
        return "no question: the script has none, so pass --question"
    provider = ScriptedProvider.from_script(script)
    policy = LLMPolicy(provider, registry, tool_format=args.tool_format, model=SCRIPTED_MODEL)
    return _PolicySetup(
        policy, question, provider=provider.name, model=SCRIPTED_MODEL, tool_format=args.tool_format
    )


def _load_corpus(args: argparse.Namespace) -> RagEngineBackend | str | None:
    """The ``--index`` backend (None without one), or an error message."""
    if args.index is None:
        if args.corpus_id is not None:
            return "--corpus-id needs --index DIR"
        if args.retrieval is not None:
            return "--retrieval needs --index DIR"
        return None
    if args.corpus_id is None:
        return "--index needs --corpus-id ID (the corpus id is never guessed from the folder)"
    try:
        return RagEngineBackend(
            args.index, corpus_id=args.corpus_id, mode=args.retrieval or "lexical"
        )
    except BackendError as exc:
        return f"cannot use index {args.index}: {exc}"


def _load_fetch(
    args: argparse.Namespace, backend: RagEngineBackend | None
) -> FetchUrlTool | str | None:
    """The run's ``fetch_url`` (None if it has none), or an error message.

    The live-fetch policy always comes from the environment
    (``ARP_ALLOW_LIVE_FETCH``, ``ARP_FETCH_ALLOWLIST``); a value that is not
    a clear yes/no or a malformed allowlist entry is an error, never a
    guess. The run gets ``fetch_url`` when ``--pages DIR`` is given or live
    fetch is on; otherwise it has no such tool. With a corpus, pages whose
    manifest entries name a ``doc`` are bound to their indexed documents
    (`bind_page_documents`); a missing or stale document is an error.
    """
    try:
        live = LiveFetchPolicy.from_env(os.environ)
    except ValueError as exc:
        return str(exc)
    if args.pages is None:
        return FetchUrlTool(live=live) if live.enabled else None
    manifest = _load_manifest(args.pages)
    if isinstance(manifest, str):
        return manifest
    documents = {}
    if backend is not None:
        try:
            documents = dict(bind_page_documents(manifest, backend))
        except (ValueError, BackendError) as exc:
            return f"cannot cite pages {args.pages}: {exc}"
    pages = {page.url: page.html for page in manifest}
    return FetchUrlTool(pages, live=live, documents=documents)


def _load_manifest(directory: Path) -> tuple[FixturePage, ...] | str:
    try:
        manifest = load_page_manifest(directory)
    except OSError as exc:
        return f"cannot read pages {directory}: {exc.strerror or exc}"
    except ValueError as exc:  # bad JSON, bad UTF-8, bad or duplicate entries
        return f"invalid pages {directory}: {exc}"
    if not manifest:
        return f"--pages {directory}: its pages.json lists no pages"
    return manifest


def _describe_fetch(fetch: FetchUrlTool) -> str:
    pages = len(fetch.fixture_urls)
    citable = f" ({fetch.page_documents} citable)" if fetch.page_documents else ""
    if not fetch.live.enabled:
        return f"fetch_url: {pages} fixture page(s){citable}, live fetch off"
    hosts = ", ".join(sorted(fetch.live.allowlist)) or "none"
    return f"fetch_url: {pages} fixture page(s){citable}, live fetch on (allowlist: {hosts})"


def _pages_build(args: argparse.Namespace) -> int:
    """``arp pages build``: write (or check) the page documents of a corpus.

    Exit 0 when every page document is up to date (after writing, unless
    ``--check``), 1 when the manifest is incomplete or, with ``--check``, a
    document is missing or out of date, 2 on bad input.
    """
    manifest = _load_manifest(args.pages)
    if isinstance(manifest, str):
        return _fail(manifest)
    if not args.corpus.is_dir():
        return _fail(f"--corpus {args.corpus} is not a directory")
    try:
        report = build_page_documents(manifest, args.corpus, check=args.check)
    except OSError as exc:
        return _fail(f"cannot write page documents under {args.corpus}: {exc.strerror or exc}")
    except UnicodeDecodeError as exc:  # an existing copy that is not UTF-8
        return _fail(f"cannot read page documents under {args.corpus}: {exc}")
    problems = [
        *(f"page without a 'doc' entry: {url}" for url in report.undocumented),
        *(f"page with no text: {url}" for url in report.empty),
        *(f"orphan page document (no page names it): {rel}" for rel in report.orphans),
        *(f"out of date: {rel} (run without --check)" for rel in report.outdated),
    ]
    for line in problems:
        print(f"arp: {line}", file=sys.stderr)
    for rel in report.written:
        print(f"wrote {rel}")
    if report.ok:
        print(
            f"{len(manifest)} page document(s) up to date in {args.corpus}"
            + ("; rebuild the index" if report.written else "")
        )
    return 0 if report.ok else 1


def _task(
    question: str,
    allow_tools: list[str] | None,
    registry: ToolRegistry,
    *,
    allow_urls: list[str] | None = None,
) -> Task | str:
    """The run's task, or why ``--allow-tool`` / ``--allow-url`` is unusable.

    Every ``--allow-tool`` name must be a tool this run has, so a typo is
    an error rather than a silently empty allowlist. ``--allow-url`` needs a
    run with ``fetch_url`` that may call it; otherwise the entries could
    never apply, which is almost certainly a mistake.
    """
    if allow_tools is not None:
        unknown = sorted(set(allow_tools) - set(registry.names))
        if unknown:
            known = ", ".join(sorted(registry.names))
            return f"--allow-tool {', '.join(unknown)}: not a tool of this run (tools: {known})"
    if allow_urls is not None:
        if FETCH_URL not in registry:
            return (
                f"--allow-url needs {FETCH_URL} in the run: pass --pages DIR "
                f"(or set {LIVE_FETCH_ENV}=true with {ALLOWLIST_ENV})"
            )
        if allow_tools is not None and FETCH_URL not in allow_tools:
            return f"--allow-url cannot apply: --allow-tool does not list {FETCH_URL}"
    try:
        return Task(
            question=question,
            allowed_tools=None if allow_tools is None else tuple(allow_tools),
            allowed_urls=None if allow_urls is None else tuple(allow_urls),
        )
    except ValidationError as exc:
        return f"invalid task: {exc.errors()[0]['msg']}"


def _run(args: argparse.Namespace) -> int:
    """``arp run``: one agent run; exit 0 if it answered, 1 if not, 2 on bad input."""
    backend = _load_corpus(args)
    if isinstance(backend, str):
        return _fail(backend)
    verifier_name = args.verifier or ("citations" if backend is not None else "accept-all")
    verifier: Verifier
    if verifier_name == "citations":
        if backend is None:
            return _fail("--verifier citations needs a corpus: pass --index DIR --corpus-id ID")
        verifier = CitationVerifier(backend)
    else:
        verifier = AcceptAll()
    fetch = _load_fetch(args, backend)
    if isinstance(fetch, str):
        return _fail(fetch)
    if backend is None:
        registry = default_registry(fetch=fetch)
    else:
        registry = research_registry(backend, fetch=fetch)
    setup = _load_policy(args, registry)
    if isinstance(setup, str):
        return _fail(setup)
    task = _task(setup.question, args.allow_tools, registry, allow_urls=args.allow_urls)
    if isinstance(task, str):
        return _fail(task)

    run_id = args.run_id if args.run_id is not None else _default_run_id()
    budgets = Budgets(
        max_steps=args.max_steps,
        max_tool_calls=args.max_tool_calls,
        max_tokens=args.max_tokens,
        deadline_s=args.deadline_s,
    )
    try:
        loop = AgentLoop(
            setup.policy,
            ToolExecutor(registry, seed=args.seed),
            budgets,
            verifier=verifier,
            run_id=run_id,
        )
    except ValueError as exc:
        return _fail(str(exc))
    trace_out: Path = args.trace_out or DEFAULT_TRACE_DIR / f"{run_id}.jsonl"
    if trace_out.exists():
        return _fail(f"{trace_out} already exists; pick another --trace-out or --run-id")

    corpus = None
    if backend is not None:
        corpus = CorpusConfig(
            corpus_id=backend.corpus_id,
            retrieval=backend.mode,
            index_fingerprint=backend.index_fingerprint,
            index_format_version=backend.index_format_version,
            index_fingerprint_scheme=backend.index_fingerprint_scheme,
            index_file_sha256=backend.index_file_sha256,
            engine_version=backend.engine_version,
            engine_commit=backend.engine_commit,
            engine_url=backend.engine_url,
            engine_unknown_reason=backend.engine_unknown_reason,
        )
    traced = asyncio.run(
        loop.run_traced(
            task,
            provider=setup.provider,
            model=setup.model,
            tool_format=setup.tool_format,
            corpus=corpus,
        )
    )
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    state = traced.state
    try:
        publish_trace(traced.trace, trace_out)
    except TracePublishError as exc:
        # Checked before the run, so another process created the file since (or
        # the directory has no hard links). Its file is left alone; ours is kept.
        return _fail(f"run {run_id} ended {state.terminal_label}, but {exc}")
    if backend is not None:
        print(f"corpus: {backend.corpus_id} ({backend.mode}), verifier: {verifier_name}")
    if fetch is not None:
        print(_describe_fetch(fetch))
    print(f"run {run_id}: {state.terminal_label}")
    if state.answer is not None:
        print(f"answer: {state.answer}")
    print(f"trace: {trace_out}")
    return 0 if state.status is RunStatus.SUCCEEDED else 1


def _eval(args: argparse.Namespace) -> int:
    """``arp eval``: run and grade a suite in oracle or heuristic mode.

    Exit 0 when every task was scored and completed, 1 when a task was
    flagged by a gate or not completed, 2 when the eval cannot start (no
    report is written then).
    """
    if args.out is not None and os.path.lexists(args.out):
        return _fail(f"{args.out} already exists; pick another --out")
    try:
        report = run_eval(
            args.suite,
            mode=args.mode,
            split=args.split,
            index=args.index,
            retrieval=args.retrieval or "lexical",
            pages_dir=args.pages,
            search_k=args.search_k,
        )
    except EvalLaunchError as exc:
        return _fail(str(exc))
    text = report_json(report)
    if args.out is None:
        sys.stdout.write(text)
    else:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            write_new_file(text, args.out)
        except NewFileError as exc:
            # Checked before the run, so a file appeared at --out during it (or the
            # directory has no hard links). That file is left alone; ours is kept.
            return _fail(f"cannot write report: {exc}")
        except OSError as exc:
            return _fail(f"cannot write report {args.out}: {exc.strerror or exc}")
    print(
        f"arp eval {report.suite} ({report.mode}, {report.split}): {report.n_tasks} task(s), "
        f"{report.n_scored} scored, {report.n_flagged} flagged, {report.n_completed} completed",
        file=sys.stderr,
    )
    for row in report.flagged:
        print(f"  flagged {row.task_id}: {row.gate_refusal}: {row.message}", file=sys.stderr)
    if report.retrieval_summary is not None:
        for short in report.retrieval_summary.underfilled:
            print(
                f"  underfilled {short.task_id}: n_retrieved {short.n_retrieved} < k {short.k}",
                file=sys.stderr,
            )
    return 0 if report.all_completed else 1


def _trace_show(args: argparse.Namespace) -> int:
    try:
        trace = read_trace(args.file)
    except OSError as exc:
        return _fail(f"cannot read trace {args.file}: {exc.strerror or exc}")
    except TraceError as exc:
        return _fail(str(exc))
    print(format_trace(trace, max_chars=args.max_chars))
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _search_k(text: str) -> int:
    value = _positive_int(text)
    if value > 50:
        raise argparse.ArgumentTypeError("must be <= 50")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arp", description="RabbitHole research agent (agentic-research-platform)"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    tools = commands.add_parser("tools", help="inspect the built-in tools")
    tools_commands = tools.add_subparsers(dest="tools_command", metavar="COMMAND")
    schema = tools_commands.add_parser(
        "schema", help="print tool definitions in the OpenAI chat-completions `tools` format"
    )
    schema.add_argument("--tool", metavar="NAME", help="print only this tool")
    schema.set_defaults(handler=_tools_schema)
    tools.set_defaults(help_parser=tools)

    doctor = commands.add_parser(
        "doctor",
        help="memory preflight and local-server check before live runs",
    )
    doctor.set_defaults(handler=_doctor)

    probe = commands.add_parser("probe", help="frozen evaluation probes")
    probe_commands = probe.add_subparsers(dest="probe_command", metavar="COMMAND")
    tool_calls = probe_commands.add_parser(
        "tool-calls",
        help="run the frozen native-vs-json tool-calling probe (local model; slow)",
    )
    tool_calls.set_defaults(handler=_probe_tool_calls)
    probe.set_defaults(help_parser=probe)

    run = commands.add_parser(
        "run",
        help="run the agent on one question and write its trace",
        description=(
            "Run the agent loop once and write a JSONL trace. No provider calls a "
            "model yet: 'scripted' replays a script file's canned replies through the "
            "LLM policy, 'oracle' follows a JSON list of actions. With --index DIR "
            "--corpus-id ID the run gets search_corpus and read_document over that "
            "CitationNeeded format-2 index, and final answers go through the citation "
            "verifier (--verifier citations, the default with a corpus). "
            "With --pages DIR (a fixture-page folder with pages.json) the run gets "
            f"fetch_url over those pages; live fetch is off unless {LIVE_FETCH_ENV}=true, "
            f"and then only for hosts in {ALLOWLIST_ENV}. Fetched pages are untrusted "
            "data; with --index, pages whose pages.json entry names a 'doc' are served "
            "from that indexed document and can be cited (see 'arp pages build'); live "
            "pages never can. "
            "Exit status: 0 answered, 1 any other end, 2 bad input."
        ),
    )
    run.add_argument("--provider", required=True, choices=["scripted", "oracle"])
    run.add_argument("--script", type=Path, metavar="FILE", help="script (--provider scripted)")
    run.add_argument(
        "--trajectory",
        type=Path,
        metavar="FILE",
        help="JSON list of actions, each tagged with kind (--provider oracle)",
    )
    run.add_argument("--index", type=Path, metavar="DIR", help="CitationNeeded format-2 index")
    run.add_argument("--corpus-id", metavar="ID", help="the index's corpus id (needs --index)")
    run.add_argument(
        "--retrieval",
        choices=["lexical", "hybrid"],
        help="search_corpus retrieval mode (default lexical; needs --index)",
    )
    run.add_argument(
        "--verifier",
        choices=["accept-all", "citations"],
        help="final-answer verifier (default: citations with --index, else accept-all)",
    )
    run.add_argument(
        "--pages",
        type=Path,
        metavar="DIR",
        help="fixture pages for fetch_url (DIR/pages.json maps each URL to an HTML file)",
    )
    run.add_argument("--question", help="the task (default: the script's question)")
    run.add_argument(
        "--allow-tool",
        action="append",
        dest="allow_tools",
        metavar="NAME",
        help=(
            "per-task tool allowlist (repeatable): calls to other tools are refused "
            "before they run (default: every tool of the run)"
        ),
    )
    run.add_argument(
        "--allow-url",
        action="append",
        dest="allow_urls",
        metavar="URL",
        help=(
            "per-task fetch_url allowlist (repeatable): an exact URL, or a URL whose "
            "path ends with '/' (no query) for that path prefix on the same origin; "
            "it narrows what fetch_url may fetch, never widens it (needs fetch_url)"
        ),
    )
    run.add_argument(
        "--tool-format",
        choices=["native", "json"],
        default="native",
        help="tool-call format of the scripted replies (default native; scripted only)",
    )
    run.add_argument("--max-steps", type=_positive_int, default=8, metavar="N")
    run.add_argument("--max-tool-calls", type=_positive_int, metavar="N")
    run.add_argument("--max-tokens", type=_positive_int, metavar="N")
    run.add_argument("--deadline-s", type=_positive_float, metavar="SECONDS")
    run.add_argument("--seed", type=int, default=0, help="retry-jitter seed (default 0)")
    run.add_argument("--run-id", help="trace run id (default: run-<UTC timestamp>)")
    run.add_argument(
        "--trace-out",
        type=Path,
        metavar="PATH",
        help=f"trace file to create (default: {DEFAULT_TRACE_DIR}/<run-id>.jsonl)",
    )
    run.set_defaults(handler=_run)

    pages = commands.add_parser("pages", help="fixture pages as corpus documents")
    pages_commands = pages.add_subparsers(dest="pages_command", metavar="COMMAND")
    build = pages_commands.add_parser(
        "build",
        help="write each fixture page's text into a corpus as pages/<slug>.txt",
        description=(
            "Write the html_to_text text of every page in DIR/pages.json to "
            "CORPUS/<doc> (the entry's 'doc', pages/<slug>.txt), so the pages are "
            "indexed with the corpus and fetch_url can serve them as citable "
            "documents. Fails when a page has no 'doc' or a pages/ file in the corpus "
            "is named by no page. Rebuild the index afterwards. "
            "Exit status: 0 up to date, 1 incomplete or (--check) out of date, 2 bad input."
        ),
    )
    build.add_argument("--pages", type=Path, required=True, metavar="DIR", help="page folder")
    build.add_argument("--corpus", type=Path, required=True, metavar="CORPUS", help="corpus root")
    build.add_argument(
        "--check", action="store_true", help="write nothing; fail if a document is out of date"
    )
    build.set_defaults(handler=_pages_build)
    pages.set_defaults(help_parser=pages)

    evaluate = commands.add_parser(
        "eval",
        help="run and grade a task suite (oracle or heuristic mode)",
        description=(
            "Run every task of a suite split through the agent loop and grade each run. "
            "--mode oracle derives its trajectory from each task's gold labels, so it "
            "checks the harness and graders. --mode heuristic runs HeuristicPolicy, a "
            "rule-based router and extractive answerer that sees only the question, the "
            "allowlists and the tool results. Both modes call no model. Fixture-only: "
            f"refuses to start when {LIVE_FETCH_ENV} is on. Every trace must pass the "
            "verifier gate and match the corpus pin of the index and pages loaded here; "
            "a refused trace is a flagged row and is never graded. Writes a JSON report "
            "of per-task rows, aggregates with bootstrap CIs (overall and per category), "
            "latency (load_ms apart from per-task p50/p95), provenance, and smoke_only / "
            "headline_eligible labels. --out never overwrites an existing file. "
            "Exit status: 0 every task scored and completed, 1 a task flagged or not "
            "completed, 2 cannot start."
        ),
    )
    evaluate.add_argument("--suite", type=Path, required=True, metavar="DIR", help="suite folder")
    evaluate.add_argument("--mode", required=True, choices=list(EVAL_MODES))
    evaluate.add_argument("--split", choices=list(EVAL_SPLITS), default="all")
    evaluate.add_argument(
        "--index", type=Path, required=True, metavar="DIR", help="CitationNeeded format-2 index"
    )
    evaluate.add_argument(
        "--retrieval", choices=["lexical", "hybrid"], help="search_corpus mode (default lexical)"
    )
    evaluate.add_argument(
        "--search-k",
        type=_search_k,
        default=5,
        metavar="K",
        help="passages per search and unique documents scored per task, in every mode "
        "(1-50, default 5)",
    )
    evaluate.add_argument(
        "--pages",
        type=Path,
        metavar="DIR",
        help="fixture pages for fetch_url (default: the suite folder if it has pages.json)",
    )
    evaluate.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        help="write the JSON report here, never overwriting (default: stdout)",
    )
    evaluate.set_defaults(handler=_eval)

    trace = commands.add_parser("trace", help="inspect run traces")
    trace_commands = trace.add_subparsers(dest="trace_command", metavar="COMMAND")
    show = trace_commands.add_parser("show", help="print a trace file as a span tree")
    show.add_argument("file", type=Path, metavar="FILE")
    show.add_argument(
        "--max-chars", type=_positive_int, default=200, help="shorten values longer than this"
    )
    show.set_defaults(handler=_trace_show)
    trace.set_defaults(help_parser=trace)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        getattr(args, "help_parser", parser).print_help()
        return 0
    result: int = handler(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
