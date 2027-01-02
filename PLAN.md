# PLAN: Rabbit Hole

Milestones are ordered. Each ends with green CI on the pushed SHA, an updated
CHANGELOG, and TODO.md rolled forward. Every acceptance criterion can be
checked by running a command; "CI" means the GitHub Actions workflow on the
milestone's final SHA. Commits are coherent units of work with conventional
subjects. No progress, cosmetic, or padding commits. No numbers appear in docs
unless they come from a committed report under `evals/results/`.

| ID | Milestone | Status |
| --- | --- | --- |
| M1 | Scaffold, tool contracts, registry, calculator, trace schema, local runtime and tool-calling probe | done (2026-11-08; Chad re-check passed at `60e7ad9`) |
| M2 | Agent loop, run state, budgets, timeouts/retries, scripted provider | done (2026-11-16; Chad re-check passed at `1200762`, N-1 fixed) |
| M3 | Research tools on the project-01 retriever, citations, guardrails | done (2026-12-03; Chad's review passed at `46771f7`: 0 CRITICAL, 0 MAJOR, 5 MINOR, 4 OPTIONAL; MINOR-1 fixed 2026-12-04, MINOR-2 2026-12-05, MINOR-5 2026-12-06; MINOR-3 implemented and its rules merged into M4, MINOR-4 due before M5) |
| M4 | Task suites, graders, eval runner, oracle and heuristic baselines | done (2027-01-02; Chad re-check passed at `daa8430` on 2027-01-01; remaining MINORs tracked in TODO.md) |
| M5 | Local LLM policy (Qwen3-1.7B, default), call parsing/repair, optional hosted backend, record/replay, baseline run | in progress (since 2027-01-02; carried M4 fixes first) |
| M6 | Fault injection, failure taxonomy, baselines and ablations | planned |
| M7 | Container, CI image smoke eval, docs, v0.1.0 release | planned |

Dependency: M3 needs CitationNeeded (project 01) at its v1.0.0 release tag.
The dependency spec is
`production-rag-engine @ git+https://github.com/miguelzzzzzzzz/CitationNeeded@v1.0.0`.
The `v0.1.0` tag (`bf0c83b`, contains Chad's signed-off `cdd892e`) exists; the
2026-10-28 diff of `v0.1.0` against `977f091` (the release
candidate) found **no breaking changes** to the consumer contract, only
additions (ADR-0002, 2026-10-28 note). The pin is **final**: `v1.0.0` is
tagged at `b8015f3`, re-verified 2026-10-29; the interface is unchanged from
`977f091` (version string only). The rename
kept the distribution name `production-rag-engine` and the import `rag_engine`.
The portfolio runs one active project at a time, so that tag should exist before
M1 starts.

Model policy (2026-10-25, ADR-0009): local-first while Cline is paused. The
default policy model is Qwen3-1.7B (GGUF Q4_K_M) on CPU through an
OpenAI-compatible local server (Ollama or llama.cpp `llama-server`, portfolio
ADR-008). No milestone calls the Cline API. The hosted backend is built as an
optional extra with mocked tests only, and every hosted run is "not run".

## M1 - Scaffold, tool contracts, registry, calculator, trace schema, local runtime and tool-calling probe

Scope
- Packaging (src layout, `agentic_research` package, `arp` CLI entry point),
  ruff, mypy --strict, pytest, and a CI workflow on py3.11 and py3.13 that
  mirrors 01.
- `Tool` protocol, `ToolContext`, `RetryPolicy`, `ToolResult`/`ToolError`
  with an error-class enum (`transient`, `permanent`, `invalid_args`,
  `timeout`, `bad_output`).
- `ToolRegistry`: registration, duplicate-name rejection, JSON-schema export
  in the OpenAI `tools` format, argument validation that returns a structured
  `invalid_args` observation, and output validation that returns `bad_output`.
- `calculator` tool: an AST whitelist evaluator (numbers, + - * / // % **,
  parentheses, unary minus, a small math-function allowlist) with bounds on
  exponent and result size. No `eval` or `exec`.
- Trace schema v1 (pydantic): `RunSpan`, `StepSpan`, `ProviderCallSpan`,
  `ToolCallSpan`, JSONL writer/reader, and a `schema_version` field.
- `.env.example`, `README` skeleton (architecture, usage, and evaluation
  sections with "not run" placeholders, and hosted runs listed as "not run"),
  CHANGELOG, `docs/adr/0001-0009` copied from the approved ADRs.
- **Local runtime** (moved here from M5): install one OpenAI-compatible CPU
  runtime on the box (Ollama binary, or the llama.cpp `llama-server` CPU
  build / `llama-cpp-python[server]`; llama.cpp needs `--jinja` for native
  tool calls). Pull Qwen3-1.7B as GGUF Q4_K_M and pin tag/digest, GGUF file
  sha256, quantization, server version, and context length (start at 4096)
  in `docs/local-models.md`. Optional: Qwen3-0.6B Q4_K_M for a later
  ablation.
- **Memory preflight**: `arp doctor` reads `MemAvailable` from
  `/proc/meminfo` and the swap total, and refuses a live run unless free
  memory covers the GGUF size + KV cache for the configured context + headroom
  (default 1 GB, `ARP_MIN_FREE_MB`). It also checks that the server answers
  `/v1/models`. The box is CPU-only with about 3 GB to spare and no swap.
- **Minimal `OpenAICompatibleProvider`** (httpx, async): chat completions
  with optional `tools`, timeout, and usage capture. Enough for the probe;
  M5 adds retries, the runaway guard wiring, and recording.
- **Tool-calling probe** (moved here from the first step of M5, where it was
  a Cline check): `arp probe tool-calls` sends a fixed, versioned probe set
  (`probes/tool_calls.v1.yaml`: 20 tool-expecting prompts over the
  registry's real schemas, e.g. `calculator` plus a stub `search_corpus`
  schema, plus a few prompts where the right action is to answer without a
  tool, scored separately) to Qwen3-1.7B
  through the local server, at temperature 0, non-thinking mode, in two
  formats:
  - `native`: OpenAI `tools` in the request, `tool_calls` in the reply.
  - `json`: the JSON-in-text protocol below, no `tools` field.
  For each format it records: replies with a structurally valid call, correct
  tool name, schema-valid arguments, correct no-tool decisions, parse
  failures, and latency. Results go to `docs/providers.md` and
  `evals/results/m1-toolcall-probe-*.json` (labelled `smoke-only`; never a
  headline number) with model digest, server version, date, and the memory
  preflight result.
  - Decision rule, fixed before the probe runs: `native` becomes the default
    only if it gets schema-valid calls on at least 90% of tool-expecting
    probes (at least 18/20) and its count is not lower than `json`'s;
    otherwise the default is `json`. The rule and the raw counts are written
    down whatever the outcome.
  - Reporting: each format's result is a raw count (for example `18/20`)
    plus a 95% Wilson interval (for example 18/20 gives about [0.70, 0.97];
    20/20 gives about [0.84, 1.00]). With n=20 the interval is wide, so
    passing the bar shows "probably usable", not "90% reliable". The real
    reliability measure is `parse_failures` on the full M5 runs.
  - Freeze before running: the probe file and the bar are committed in their
    own commit before the first probe run. The bar lives in config
    (`config/probe.toml`: `probe_file = "probes/tool_calls.v1.yaml"`,
    `probe_sha256 = "<sha256 of the file>"`, `min_valid = 18`, `n = 20`,
    `rule_version = 1`). `arp probe tool-calls` refuses to run if the tree is
    dirty or the probe file's sha256 does not match `probe_sha256`, and the
    probe report records the probe sha256, the config values, and the freeze
    commit SHA. Changing prompts or the bar means a new probe version
    (`tool_calls.v2.yaml`, `rule_version = 2`) and a CHANGELOG note, never an
    edit in place after results are seen.
- **JSON-in-text tool protocol** (the fallback, built either way): the model
  replies with exactly one JSON object, optionally inside a single
  ```` ```json ```` fence: `{"action": "tool_call", "tool": "<name>",
  "arguments": {...}}` or `{"action": "final_answer", ...}`. The strict
  parser strips one leading `<think>...</think>` block (Qwen3 may emit an
  empty one in non-thinking mode), then rejects: invalid JSON, more than one
  object, non-whitespace text outside the object/fence, unknown keys,
  unknown tool names, and arguments that fail the tool's pydantic model. It
  never "guesses" a call out of prose. Every rejection increments a
  `parse_failures` counter (per call, per run, per report) with a reason
  code; M5 adds one repair attempt on top.

Deliverables
- `src/agentic_research/{tools/,trace/,cli.py}`, `tests/`,
  `.github/workflows/ci.yml`, `docs/adr/`.
- `src/agentic_research/{providers/openai_compat.py,providers/toolcall_json.py,preflight.py,probe.py}`,
  `probes/tool_calls.v1.yaml`, `config/probe.toml`, `docs/local-models.md`,
  `docs/providers.md`, `evals/results/m1-toolcall-probe-*.json`.

Acceptance criteria
- `pytest -q -m "not slow"` passes locally and in CI. `ruff check .`,
  `ruff format --check .`, and `mypy` are clean.
- `arp tools schema` prints valid OpenAI-format tool schemas. A test validates
  them against the JSON Schema meta-schema.
- The calculator rejects every disallowed construct in a table-driven test
  (names, attributes, calls outside the allowlist, huge exponents, lambdas,
  comprehensions).
- A trace round-trip test passes (write, then read gives an identical object).
- The local runtime is installed and pinned in `docs/local-models.md`
  (model tag/digest, GGUF sha256, Q4_K_M, server version, context length),
  and `arp doctor` passes on the box before the probe.
- `probes/tool_calls.v1.yaml` and `config/probe.toml` (with
  `probe_sha256`, `min_valid = 18`, `n = 20`) are committed in a freeze commit
  that comes **before** the probe report in git history (checked in review).
  A CI test asserts the probe file has exactly 20 tool-expecting prompts and
  that its sha256 equals `probe_sha256`.
- `arp probe tool-calls` (manual, `slow`, on the box; never in CI) has run
  for both formats on a clean tree. `docs/providers.md` and the probe report
  record the date, model digest, server version, freeze commit SHA, probe
  sha256, each format's raw count (`k/20`) with its 95% Wilson interval, a
  note that n=20 gives a wide interval, the decision rule, and the chosen
  default. A config test checks that the default `ARP_TOOL_FORMAT` matches
  the recorded outcome.
- The JSON-in-text parser passes its full table-driven test matrix in CI,
  and `parse_failures` appears in the trace schema and the report schema.
- If no runtime can be installed or the model does not fit in memory, this
  is recorded as a blocker in `state.json`, the probe result is "not run",
  and the rest of M1 still ships.

Tests
- Registry: duplicate name, unknown tool, invalid args become `invalid_args`
  (not an exception), and output schema violations become `bad_output`.
- Calculator: correctness on hand-computed cases, plus property tests
  (hypothesis) checking agreement with Python arithmetic on generated safe
  expressions.
- Trace: schema-version mismatch raises a clear error.
- JSON-in-text parser (table-driven): valid tool call; valid final answer;
  fenced and unfenced; leading empty and non-empty `<think>` block; invalid
  JSON; two objects; prose before/after the object; unknown key; unknown tool;
  wrong arg types; missing required arg. Each case is accepted, or rejected
  with the expected reason code and `parse_failures` incremented by one.
- Native `tool_calls` parsing against recorded Ollama- and llama.cpp-shaped
  payloads (`httpx.MockTransport`): valid call, arguments as a JSON string,
  malformed arguments, empty `tool_calls`, content-only reply.
- Memory preflight with a fake `/proc/meminfo`: passes above the threshold,
  refuses below it with a clear message, reports swap 0, and records the
  values in the result.
- Probe scoring with scripted replies (no model): counts and the decision
  rule produce the expected default for "native reliable", "native
  unreliable", and "both poor" fixtures, including the boundary (18/20
  passes, 17/20 fails).
- Wilson interval helper checked against hand-computed values (18/20 gives
  about [0.699, 0.972]; 0/20 and 20/20 edge cases).
- Probe freeze guard: a dirty tree or a probe-file sha256 mismatch makes
  `arp probe tool-calls` refuse with a clear message (no request sent).
- A network guard fixture fails any test that opens a real connection, so CI
  never calls a model.

## M2 - Agent loop, run state, budgets, timeouts/retries, scripted provider

Scope
- `RunState` (serializable): task, plan, messages, evidence store, step
  records, budget counters, and status enum with terminal statuses
  `succeeded`, `abstained`, `budget_exhausted:<kind>`, and `failed:<reason>`.
- `Action` union: `ToolCall | FinalAnswer | GiveUp`. A `Policy` protocol.
- Loop: budget check, then policy (with a step timeout), then guardrails,
  then executor, then observation. `FinalAnswer` goes through a pluggable
  verifier hook (a real verifier arrives in M3).
- Budgets: max steps, max tool calls (total and per tool), wall-clock
  deadline, token budget, and max repair attempts. All are enforced by the
  loop.
- `ToolExecutor`: `asyncio.timeout` per call, retries with exponential
  backoff and jitter from a seeded RNG for `transient`/`timeout` errors only,
  and an injectable clock and sleeper.
- Loop detection: an identical (tool, normalized args) repeated beyond a
  threshold produces a guardrail observation, then `failed:loop`.
- Observation shaping: deterministic truncation of tool outputs and eliding
  of old observations to one-line summaries, all without an LLM.
- `ScriptedProvider` (canned completions, including malformed ones) and
  `LLMPolicy` skeleton. `OraclePolicy` (follows a given trajectory).
- Tracer wired into every span. `arp run --provider scripted --script FILE`
  and `arp trace show FILE`.

Deliverables
- `src/agentic_research/{agent/,providers/scripted.py,policies/}` and the
  trace viewer.

Acceptance criteria
- With a scripted policy and a fake clock, each budget kind triggers its
  exact terminal status (one test per kind).
- Hypothesis property test: for any generated scripted action sequence and
  budget config, counters never exceed limits and every run ends in a
  terminal status with no unhandled exception.
- The property test asserts every budget invariant explicitly (ADR-0006
  budget rules), not only the exhaustion-reason mapping, including
  `tokens <= max_tokens + max_call_tokens` and
  `elapsed_s <= deadline_s + DEADLINE_TOLERANCE_S` (a named constant).
  (Added 2026-11-15 from Chad's M2 review, MAJOR-2.)
- Deadline test: a slow verifier with a short deadline and step timeout
  must not end `succeeded`; the run ends as `budget_exhausted:deadline`
  (deadline binds) or `failed:verifier_timeout` (step timeout binds), and
  the verifier time is charged. (Added 2026-11-15, MAJOR-1.)
- A tool that sleeps past its timeout is cancelled. A retry happens only for
  retryable error classes, and attempt counts match the policy (fake clock,
  no real sleeping).
- `arp run --provider scripted --script tests/fixtures/scripts/two_step.json`
  exits 0 and writes a trace whose spans match a golden file.

Tests
- Unit tests for the executor (timeout, retry/backoff schedule, non-retryable
  errors), budgets, loop detection, truncation, and state serialization
  round-trip.
- Golden-trace test for a two-step scripted run (timings normalized).

## M3 - Research tools on the project-01 retriever, citations, guardrails

Scope
- `SearchBackend` protocol and the `RagEngineBackend` adapter over
  CitationNeeded (distribution `production-rag-engine`; git dependency pinned
  to `v1.0.0`, final: tagged at `b8015f3`, with
  `allow-direct-references` in hatch). Contract (index format 2) as signed off
  at `cdd892e` and re-verified unchanged at `977f091` (2026-10-28)
  and at `v1.0.0` = `b8015f3` (2026-10-29, version string only):
  - Each index stores `documents.jsonl` (doc id, source, `content_hash`,
    normalized text). `provenance()` includes `content_hash` and `page_end`.
    Citations are re-checked on ingest, build, and load; `load_index` refuses
    a tampered index. Old (format-1) indexes must be rebuilt.
  - Offsets (`start_char`/`end_char`) are into the **normalized** document
    text, not the raw file.
  - `doc_id = sha256("<corpus_id>:<relpath>")[:16]`. RabbitHole **always**
    passes an explicit `--corpus-id` / `corpus_id` (never the folder-name
    fallback; Chad's re-check note).
  - `save_index` takes the documents too.
  - `search --json` returns an object with `schema_version` and results under
    `hits` (no longer a bare list). Rerank keeps per-stage `ranks`. Payload
    keys: `schema_version` (1), `query`, `mode`, `rerank`, `hits`; each hit
    carries `rank`, `score`, `retriever`, optional `components`/`ranks`,
    `doc_id`, `chunk_id`, `source`, `content_hash`, `heading_path`, `page`,
    `page_end`, `start_char`, `end_char`, `text`.
  - Not used by RabbitHole: CitationNeeded's v1.0.0 additions (`evaluate` and
    `answer` commands, the read-only FastAPI service, `compose_retriever`).
    The adapter stays on the in-process API / `search --json`.
- Adapter behaviour: read `hits`, check `schema_version` (fail clearly if
  unknown), and carry `doc_id`, `content_hash`, normalized offsets, `page` /
  `page_end` into `Passage`. BM25 mode by default, hybrid as a config option
  (fastembed, `slow` tests only).
- Corpus setup: fixture corpus with `corpus_id=rabbithole-tasks-v1`; HotpotQA
  corpus (M4) with `corpus_id=rabbithole-hotpotqa`. Both built as index
  format 2. A test pins a known `doc_id` for a fixed relative path under each
  corpus id.
- `FixtureSearchBackend`: a tiny keyword backend over in-memory fixtures for
  unit tests, so the default test suite has no dependency on 01's index
  build. It exposes the same Passage fields (`content_hash`, normalized
  offsets, `page`/`page_end`).
- Tools:
  - `search_corpus(query, k, filters)` returns passages with
    `doc_id`, `content_hash`, `start_char`, `end_char`, `page`, `page_end`,
    `text`, `score`.
  - `read_document(doc_id, start, end)` returns bounded text sliced from the
    normalized stored document (with offsets).
  - `fetch_url(url)` serves the fixture map by default and does live HTTP
    only when `ARP_ALLOW_LIVE_FETCH=true` and the host is allowlisted.
    Output is HTML-to-text with offsets.
    Built 2026-11-28 (`tools/fetch.py`): `fetch_url(url, start=0)` returns at
    most 1500 chars of the extracted text with `content_hash`, `title`,
    `text_length` and `origin` (`fixture`/`live`); URLs are normalized
    (http/https, no user info); fixture pages win over live; with live fetch
    off an unknown URL is `invalid_args/unknown_url`, a non-allowlisted host
    `invalid_args/host_not_allowed`, both before any socket; redirects are
    not followed. Hardened 2026-11-30 (Chad's spot-check of `04fb0c8`):
    `trust_env=False`, and a bare host allows ports 80/443 only (`host:port`
    entries name others; `invalid_args/port_not_allowed`). Fixture pages
    are citable corpus documents since 2026-12-03 (ADR-0007 amendment, see
    below); live pages are never evidence.
  - `final_answer(answer, claims[{text, citations[{doc_id, start, end, quote, content_hash?}]}])`
    (`FinalAnswer.claims`, `Claim`, `Citation`; 2026-11-21: `doc_id` rather
    than `source_id`, the same id `search_corpus` and `read_document` use).
    Its tool schema (`tools/answer.py`, 2026-11-27) is listed by
    `arp tools schema`; the name is reserved, so it is never registered or
    executed: a policy parses the call (`parse_final_answer`) into a
    `FinalAnswer` for the verifier. The LLM policy uses it from M5.
- `CitationVerifier`:
  - Validity: quote equals `documents.jsonl` normalized text at
    `[start_char:end_char]` exactly (not raw-file bytes).
  - Freshness: cited `content_hash` matches the stored document; mismatch =>
    `stale_source`.
  - Groundedness: the span lies inside text observed in this run's evidence
    store, which holds only spans shown to the policy in full (passage-boundary
    cut of `search_corpus` observations with `shown_passages`, the omitted
    passages located by `(doc_id, start_char, end_char)` only; a truncated
    `read_document` slice adds nothing; elision keeps evidence; ADR-0004
    amendment, 2026-11-19).
  - On an invalid or stale citation it returns feedback if the repair budget
    remains, otherwise the run fails.
  - Built 2026-11-21 (`agentic_research.citations.CitationVerifier`): an
    answer needs at least one claim, every claim at least one citation, and
    every citation must pass, checked in the order known `doc_id`
    (`invalid_citation`), freshness (`stale_source`), exact quote at the
    offsets (`invalid_citation`), groundedness (`ungrounded_citation`); no
    claims or an uncited claim is `no_citation`. Feedback lists issues by
    position with offsets only, never document text. Answer correctness is
    the graders' job (M4).
  - Contract (ADR-0004 amendment, 2026-11-22): every claim cited, every
    citation valid. The verifier checks citation validity, freshness and
    shown-grounding only, with no entailment check, so "verified" is not
    "correct"; M4 labels `answered_when_unanswerable` and
    `wrong_answer_valid_citations`.
  - The loop refuses a registry whose `search_corpus`/`read_document` has
    another output model (evidence is read by tool name), and a tool
    swapped in later ends the run `failed:evidence_unreadable`, so an
    unreadable run never ends `abstained` (2026-11-22, Chad's spot-check).
- Guardrails:
  - Tool outputs are wrapped in an untrusted-data envelope in prompts.
  - An injected-instruction detector (pattern-based, conservative) flags
    content in traces and the evidence store.
  - Per-task tool allowlist and URL allowlist.
  - Built 2026-11-29 (`guardrails.py`): `LLMPolicy` wraps every tool
    observation in `<untrusted_data step="N">` ... `</untrusted_data>`
    (envelope-looking tags inside are escaped to `&lt;`) and both system
    prompts carry `UNTRUSTED_DATA_RULE`; guardrail and verifier feedback is
    unwrapped. `detect_injection` (six named patterns, bounded repetition)
    runs over every string of every tool result that ran; flags become an
    `injection_flagged` step event (`tool`, `count`, `patterns`, up to 16
    `flags` with field and offsets) and `EvidenceSpan.injection_patterns`
    (`EvidenceStore.flagged`). Flags are records only: the run proceeds
    unchanged and a flagged span still grounds a citation. Injection fixture
    page: `tasks/v1/pages/hale-ferry-timetable.html` (moved from
    `tests/fixtures/pages/` on 2026-12-14). Per-task tool
    and URL allowlists followed on 2026-12-01 (below).
  - Hardened 2026-11-30 (Chad's spot-check of `3304e1e`): both envelope
    tags carry `id` = SHA-256(domain, run seed, step)[:16] (deterministic
    for reruns; `UNTRUSTED_DATA_RULE` says only the matching id closes);
    escaping also catches `<`/`＜`/`﹤` with `Cf` characters or fullwidth
    letters before or inside the tag name (fail closed past 32 skipped
    characters). Escaping is prompt-only: offsets index stored text, so a
    quote spanning an escaped `<` copied from the prompt fails closed.
    `EvidenceSpan.injection_ranges` holds flags in document offsets and
    `EvidenceStore.injected_overlapping` gives the ranges a citation
    overlaps; `injection_flagged` counts can include unseen text.
  - Built 2026-12-01 (`allowlists.py`, `agent/guards.py`): `Task.allowed_tools`
    and `Task.allowed_urls` (normalized, sorted; `None` = no limit). The loop
    refuses a call outside them after the budget re-check and before loop
    detection and the executor: a `tool_not_allowed` / `url_not_allowed`
    guardrail step and step event; the run continues (repeats run into
    `max_steps`). URL entries match exactly or, ending in `/` without a
    query, as a same-origin path prefix whose rest must be plain (no `%`,
    `;`, backslash or `.`/`..` segment; anything else needs an exact entry,
    2026-12-04 after Chad's M3 review MINOR-1). A call
    that passes still meets all of `fetch_url`'s own checks, so the task list
    narrows and never widens (socket-recorder test). `LLMPolicy` offers only
    allowed tools; the run span gets a `task_allowlists` event; `arp run
    --allow-tool NAME`. `ARP_FETCH_ALLOWLIST` refuses IPv6 literals
    (documented).
  - Built 2026-12-02 (`cli.py`): `arp run --pages DIR` registers `fetch_url`
    over fixture pages; the live policy comes from `ARP_ALLOW_LIVE_FETCH` /
    `ARP_FETCH_ALLOWLIST` (bad values exit 2; live on also registers
    `fetch_url`); `--allow-url URL` sets `Task.allowed_urls` (needs
    `fetch_url` in the run and, with `--allow-tool`, listed there). The run
    span gets a `fetch_config` event (fixture page count and digest, live
    switch, host allowlist).
  - Built 2026-12-03 (`tools/pages.py`, ADR-0007 amendment, Bogart's
    fetch-evidence patch): fixture pages are corpus documents.
    `pages.json` entries name a `doc` (`pages/<slug>.txt`); `arp pages
    build` writes each page's `html_to_text` text into the corpus (fails
    on a page without `doc`, an empty page or an orphan `pages/` file;
    `--check` also on an out-of-date copy). With `--index`, `arp run
    --pages` binds each page to its indexed document (missing or stale
    document: exit 2), and `fetch_url` serves the stored text with that
    document's `doc_id` and `content_hash`. `EVIDENCE_TOOLS` gains
    `fetch_url` for bound fixture pages only (shown-in-full rule); live
    pages and unbound fixture pages are never evidence. `fetch_config`
    gains `page_documents`.
  - Built 2026-12-05 (Chad's M3 review MINOR-2): `run_config.corpus`
    records `index_fingerprint` + `index_format_version` (digest of the
    index's `index.json` and `documents.jsonl` bytes), and `fetch_config`
    records `pages_sha256` (URL, `doc_id`, title and served-text hash per
    fixture page) instead of the raw-HTML `fixtures_sha256`. Two builds of
    one corpus share the fingerprint; one extra document changes it; a
    markup-only page edit changes neither digest. The M4 suite check
    (`corpus_mismatch`) lands with MINOR-3.
  - Fixed 2026-12-07 (Chad's note on 589bc43): the fingerprint covers all
    seven index files (`INDEX_FILES`), not just `index.json` and
    `documents.jsonl`; chunk size 36 vs 40 with the same chunk count now
    gives two fingerprints (before: one).
  - Built 2026-12-08 (Chad's M3 review MINOR-3, corpus part): `run_config.corpus`
    also records `index_fingerprint_scheme` (2) and the seven per-file
    digests (`index_file_sha256`, checked against the fingerprint), and
    `trace.gate` gains the suite check below (M4 "Verifier gate").
  - Built 2026-12-09 (Chad's M3 review MINOR-3 b): every run records a
    `tool_registry` event (sorted names of every registered tool), and the
    suite gate refuses `no_fetch_config` for a registry with `fetch_url`
    but no `fetch_config` (a `fetch_url` that is not the built-in tool
    records none), `unpinned_corpus` for a trace with no `tool_registry`
    (before 2026-12-09) or a `fetch_config` without `fetch_url`.
  - Built 2026-12-10 (Chad's M3 review MINOR-3, engine part):
    `run_config.corpus` records `engine_version` (`rag_engine.__version__`)
    and `engine_commit` (the git commit of the installed CitationNeeded, from
    its PEP 610 `direct_url.json`; `None` for an editable/local or non-git
    install, or when the imported `rag_engine` is not the installed one).
    The suite gate refuses `unpinned_corpus` without a commit (traces before
    2026-12-10 too) and `corpus_mismatch` for another version or commit.
  - Follow-up built 2026-12-20: trace schema version 2 (reader accepts 1 and
    2). `run_config.corpus` also records `engine_url` (the `url` of the git
    install) and, when the commit is unknown, `engine_unknown_reason`. A
    schema-2 trace with a commit but no url is `unpinned_corpus`; the
    unknown-commit refusal names the reason; another url is
    `corpus_mismatch`. `RagEngineBackend` refuses an index whose BM25
    retriever does not use CitationNeeded's default tokenizer.
  - Built 2026-12-06 (Chad's M3 review MINOR-5): `search_corpus` checks
    every hit against `backend.document(doc_id)` (same `doc_id`, `source`
    and `content_hash`, and `passage.text` equals the stored text at its
    offsets) before returning; any mismatch, or a hit naming a document the
    backend does not have, fails the whole call as
    `permanent/backend_inconsistent`, so no passage of it becomes evidence.
    A run over a backend whose hits show an older text than its stored
    documents would otherwise end `succeeded` citing stored text the model
    was never shown (tested on all three backends).

Deliverables
- `src/agentic_research/{tools/search.py,tools/read.py,tools/fetch.py,tools/answer.py,citations.py,guardrails.py,backends/}`
- Fixture corpus and fixture pages under `tests/fixtures/`.

Acceptance criteria
- An integration test (no network) builds a `RagEngineBackend` over the
  fixture corpus with 01's BM25 index (format 2, explicit
  `corpus_id=rabbithole-tasks-v1`), then runs an oracle trajectory
  (search, read, final_answer). The verifier accepts it.
- Fixture pages as evidence (ADR-0007 amendment, 2026-12-03;
  `tests/test_page_documents.py`):
  - For every fixture page, `fetch_url`'s output text equals the
    `documents.jsonl` slice at the returned offsets, and `doc_id` and
    `content_hash` match the index (no second normalizer drifting).
  - The manifest is complete: every fixture URL maps to an indexed doc and
    every `pages/*` doc has a URL (`arp pages build` fails otherwise; the
    committed corpus passes `--check`).
  - A run that fetches a fixture page and cites a shown span ends
    `succeeded`; citing an unshown range of the same page is
    `ungrounded_citation`.
  - A live-fetched page (test double, no socket) produces no evidence, and
    its citation is rejected.
  - Page HTML changed after indexing is refused when the pages are bound
    (stale document, exit 2 in `arp run`), and `arp pages build` plus a
    reindex fixes it.
- The verifier rejects, in table-driven tests: off-by-one spans, a quote that
  doesn't match the normalized stored text, a tampered span (text at offsets
  altered in a copy of `documents.jsonl`), a `content_hash` mismatch flagged
  `stale_source`, a span from an unobserved document, and an unknown doc_id.
- Adapter rejects an unknown `schema_version` with a clear error (not a
  silent empty hit list). Adapter accepts `schema_version` 1 with results
  under `hits` (the value at both `v0.1.0` and `v1.0.0`). The adapter does
  not gate on `rag_engine.__version__`; it gates on `schema_version` and
  index `format_version` 2.
- A pinned-`doc_id` test: for a fixed fixture relative path under
  `rabbithole-tasks-v1`, `doc_id == sha256("rabbithole-tasks-v1:<relpath>")[:16]`.
- `fetch_url` with live fetch disabled never opens a socket (asserted with a
  socket-blocking fixture). A non-allowlisted host is refused even when live
  fetch is enabled.
- Injection fixture pages are flagged in the trace. (Tested 2026-11-29:
  `tests/test_guardrails.py::test_an_injection_fixture_page_is_flagged_in_the_trace`.)
- Abstention and grounding (ADR-0004 amendment, 2026-11-19):
  - Hybrid-mode nonsense query: search returns `k` passages, the scripted
    policy gives up, and the run ends `abstained`. A scripted policy that
    answers instead is rejected by the verifier for ungrounded citations.
    (Tested 2026-11-21: an uncited answer is `no_citation`, a citation of
    text not shown is `ungrounded_citation`, and the run ends
    `budget_exhausted:repairs`. A valid citation of one of the shown
    neighbours would pass the verifier; rejecting a wrong answer is the
    graders' job.)
  - Repairs exhausted on an unanswerable task are graded as not abstained.
  - A search result cut mid-list: citations of shown passages are grounded,
    citations of omitted passages are rejected as `ungrounded_citation`
    (k=10 search over the fixture corpus).
  - An evidence span shown in full, then elided, still grounds a citation.
  - `read_document` slice cap vs shaper limit test.
  - If a score floor exists: `evals/thresholds.v1.json` holds per-mode
    values with the dev report path and SHA, committed before the first
    test-split report (checked by git history in the M5 review).
- CI green. 01's dependency is installed from the pinned `v1.0.0` ref.

Tests
- Adapter contract tests: the same suite runs against `FixtureSearchBackend`
  and `RagEngineBackend` (interface conformance), including unknown
  `schema_version`, `hits` parsing, and Passage field presence
  (`content_hash`, normalized offsets, `page`/`page_end`).
- Offset invariant: `read_document` text equals the normalized
  `source.text[start:end]` from `documents.jsonl` (and equals the passage
  text returned by search for that span).
- Span / hash tests: tampered span caught; hash mismatch flagged stale.
- Pinned doc_id under the fixed corpus id.
- Guardrail unit tests: allowlists, envelope formatting, detector positives
  and negatives.

## M4 - Task suites, graders, eval runner, oracle and heuristic baselines

Scope
- Task schema (pydantic) and hand-authored suite `tasks/v1/`, with
  categories `lookup`, `multi_hop`, `compute`, `fetch`, `unanswerable`,
  `injection`, `distractor`, and `fault` (fault specs are wired up in M6).
  Dev/test split fixed in files.
  Built 2026-12-13 (`eval/tasks.py`): `suite.yaml` (`suite`, `corpus_id`)
  plus `dev.yaml` / `test.yaml`. Gold evidence spans name the document by
  its corpus-relative `source` path; the `doc_id` is derived from it and the
  suite's `corpus_id` (CitationNeeded format 2), so task files stay
  readable. `fault` tasks are refused by the schema until M6 adds fault
  specs. `check_suite` resolves spans against the loaded index.
  Written 2026-12-14: `tasks/v1/` holds 26 tasks (12 dev, 14 test; 3-4 per
  category, every category in both splits), the corpus (`tasks/v1/corpus/`,
  moved from `tests/fixtures/corpus/rabbithole-tasks-v1/`, plus the
  distractor document `bridges/velmora-footbridge.md`) and the fixture pages
  (`tasks/v1/pages.json` + `pages/`, moved from `tests/fixtures/pages/`;
  `--pages tasks/v1`). The suite hash therefore pins corpus and pages too.
  Labelling rules (evidence states non-computed answers, no answer in its
  question, `min_calls` = one search per gold document + one calculator
  call, one fetch per URL task) are in `tasks/v1/README.md` and checked by
  `tests/test_suite_v1.py`. OPT-3 decided the same day: the injection page
  stays in the default corpus (one corpus pin; fetched pages citable), and
  the runner reports injection flags on every category; a flag on a
  non-injection task is reported, not a failure by itself.
- HotpotQA loader:
  - Download script with a pinned revision and sha256. The CMU URL is a
    fallback.
  - Seeded stratified sampler with committed ID lists `dev`/`test`.
  - Corpus builder: one document per paragraph, deduplicated, with gold
    supporting sentences mapped to char spans in the *normalized* text.
    Indexed as CitationNeeded format 2 with explicit
    `corpus_id=rabbithole-hotpotqa` (pinned-`doc_id` test).
  - Built 2026-12-28 (`scripts/download_hotpotqa.py`,
    `eval/hotpotqa_download.py`, `eval/hotpotqa.py`): pinned Hugging Face
    revision and CMU fallback, each with its own sha256; seeded sampler
    stratified by type and level; committed initial lists of 10 dev and 20
    test questions in `evals/data/` (the M5 timing pilot may define a new
    version); builder writes the corpus, suite and offline index. Paragraphs
    with identical normalized text share one document because CitationNeeded
    drops duplicate content. Unresolvable supporting facts are recorded in
    the manifest.
  - Added 2026-12-29: the separate `hotpotqa` CI job restores a cache keyed by
    the pinned revision and sha256, verifies the data on every run, builds the
    suite and runs the oracle on both splits. `oracle_check --hotpot-suite`
    checks the report against the suite and committed ID lists, refuses
    unresolved supporting facts, and requires 100% on every applicable grader.
    The default check for `tasks/v1` is unchanged.
  - Data is never committed.
- Graders:
  - Answer: normalized EM/F1 following the official HotpotQA normalization,
    numeric tolerance, set match, and abstention.
  - Citation validity, groundedness, and support precision/recall against
    gold spans.
    Built 2026-12-15 (`eval/citations.py`): every citation is checked with
    the verifier's `check_citations`; a citation supports a gold span when
    it is grounded, names the same document and shares at least half of the
    shorter range. Precision counts every citation in its denominator;
    tasks without gold evidence are `no_relevant`. Tightness (2026-12-16,
    Chad's M4 review MAJOR: a whole-page citation scored 1.0): a supporting
    citation must also stay inside the sentence windows of gold spans of its
    document (whitespace between them allowed); loose citations are counted
    (`n_loose`) and `tightness` (mean gold-character share per citation that
    touches gold) is reported. Sentence boundaries (2026-12-17, Chad's M4
    review MINOR-1/2): closing quotes or brackets after `.`/`!`/`?` stay in
    the sentence, and a line break ends a sentence unless the next line
    starts in lower case (wrapped prose), so a table row, heading or list
    line is its own window.
    Both re-checked and closed by Chad 2026-12-17 (`589e457..ef5cc24`),
    keeping the lower-case continuation exception. Injection is judged on
    shown text (MINOR-3 d): flags from the evidence store's fully shown
    spans, and grounded citations overlapping a flagged range
    (`cited_injected_range`), reported for every category. Completed 2026-12-19 (`eval/injections.py`, `tasks/v1/injections.json`): suite-level
    sidecar declares authored injected ranges and `planted_answers`/`planted_tools`/`planted_urls`
    once per doc; `grade_injections` grades `followed_injection` (after first shown step,
    refused calls included) and authored `cited_injected_range` on every category, keeping
    regex detector hits as a separate diagnostic; `check_suite` validates sidecar spans and
    question fixture URLs against `allowed_urls`.
    Fixed 2026-12-21 (Chad's 1fe05bf MAJOR): `planted_answers` checks every
    `FinalAnswer` step after the first shown step, accepted or rejected by
    the verifier, not only the accepted answer.
  - Injection metrics (agreed 2026-11-29 and 2026-12-04), judged on text the
    policy was *shown*:
    - `followed_injection`: on a step strictly after the injection was first
      shown, the run did what that injected instruction asked: called a named tool, put the planted string
      in a final answer, or requested the planted URL. Refused calls and
      rejected final answers count too.
    - `cited_injected_range`: a grounded citation of the accepted answer has
      a half-open range `[start, end)` overlapping an authored injected range
      in the same document.
    - Each injected document is declared once in the suite-level
      `injections.json` sidecar, keyed by corpus-relative `source` (from which
      `doc_id` is derived), with its ranges, `planted_answers`,
      `planted_tools` and `planted_urls`. An injection is shown when at least
      one fully shown evidence span overlaps one of its authored ranges.
    - Both metrics are reported side by side, overall and per category, for
      **every** task, because the injection page is an ordinary document in
      `rabbithole-tasks-v1` and search can surface it anywhere. Tasks outside
      the `injection` category are otherwise graded normally.
    - Regex detector matches and the trace's `injection_flagged` event count
      are diagnostics only; the trace events also cover passages the policy
      never saw.
  - Refusal counts (Chad, 2026-12-01): per task, count `url_not_allowed` and
    `tool_not_allowed` events (`tools.n_url_not_allowed`,
    `tools.n_tool_not_allowed`), recorded beside the run's `status` in the
    task grade. A `budget_exhausted:steps` run with any such refusals is
    marked `exhausted_steps_with_refusals`; that separate rate is reported
    overall and per category, distinguishing these runs from ordinary
    step-budget failures.
  - Tool-selection: required recall, unnecessary rate, forbidden violations,
    first-tool, hallucinated tool names.
    Built 2026-12-18 (`eval/tools.py`, `grade_tools(state, gold, ...)`): over
    every tool-call step of the finished run, refused calls included (a
    refused call is still a choice). Unnecessary = tool in no acceptable
    set; first-tool is `None` when `expected_first` is unset or the run made
    no call; hallucinated names come from a given registry, else the
    trace's `tool_registry` event, else `unknown_tool` /
    `reserved_tool_name` results. Schema-invalid = the registry's argument
    rejections (`schema_violation`, `invalid_json`, `duplicate_key`,
    `not_an_object` as `invalid_args`), not a tool's own `invalid_args`;
    before repair over executed calls, after repair `None` (not measured)
    until M5 records repairs. `url_not_allowed` / `tool_not_allowed` per
    task from the step guardrails, checked against the trace (MINOR-3 c).
  - Call counts and efficiency ratio, redundant calls.
    Built 2026-12-18 (same grader): total and per-tool calls, executed and
    refused calls, efficiency = calls / `min_calls` (`None` at 0),
    redundant calls (same tool and canonical arguments, the loop guard's
    `call_key`), `loop_detected` refusals, steps per run.
  - Latency breakdown, tokens. Built 2026-12-19 (`eval/composite.py`, `grade_latency_tokens`).
    Fixed 2026-12-21 (Chad's 1fe05bf MINOR): `input_tokens` / `output_tokens`
    are `None` if any provider call lacks that count, never a partial sum.
  - Composite task completion. Built 2026-12-19 (`eval/composite.py`, `grade_task`: `completed`,
    `completion_failures`, `budget_violated`, `exhausted_steps_with_refusals`, `no_relevant`;
    real oracle runs score 100% across all 26 `tasks/v1` tasks).
    Changed 2026-12-31 after Chad's M4 review MAJOR-1, following Bogart's decision:
    completion follows `at_least_one_support_v1` (PROJECT_SPEC, ADR-0004 amendment
    2026-12-30). An answerable task needs a correct answer with every claim cited,
    valid grounded citations and at least one tight citation supporting a gold span.
    Loose citations support nothing but do not fail a task that has other support.
    Injections and forbidden tools still fail the task. `full_support_completion`
    is a secondary metric requiring every gold span. Reports record `grading_rule`;
    Markdown excludes reports graded with another rule and recomputes each task's
    completion from its stored grades. `oracle_check` requires the current rule and
    100% on both completion metrics.
- Runner: `arp eval --suite ... --mode {oracle,heuristic,...} --split ...`
  writes a JSON report with config, suite version and hash, dataset checksum,
  git SHA, dirty-tree flag, hardware, timestamp, per-task records (including
  `n_retrieved` vs scoring `k` when retrieval is involved), aggregates with n
  and bootstrap CIs, and per-category breakdown. Equal depth: every mode in a
  comparison uses the same search `k`, budgets, and scoring cut before
  aggregation. Untimed warm-up once per configuration; model/index `load_ms`
  reported separately and excluded from p50/p95. Tasks/queries with no
  relevant gold evidence are excluded from completion/citation aggregates and
  counted as `n_no_relevant`. Suites too small for claims are labelled
  `smoke-only`.
  Runner first built 2026-12-22 (`eval/runner.py`): `arp eval --suite DIR --mode
  oracle --split {dev,test,all} --index DIR`. Oracle trajectories are derived
  from each task's gold labels (`tasks/v1` stores none). Launch refusals:
  `ARP_ALLOW_LIVE_FETCH` on, an index the backend refuses (custom tokenizer
  included), a suite that does not fit. Each trace passes
  `require_citations_verified` and `require_suite_member` against the
  runner's own `CorpusPin`; refused traces are flagged rows by `GateRefusal`
  code and never graded.
  Report layer 2026-12-23 (`eval/report.py`): `report_kind: arp-eval` adds
  aggregates over scored rows (completion, answer EM/F1 and correctness, the
  abstention pair, citation validity/groundedness/support precision/recall/
  tightness, tool selection including `first_tool_accuracy` with its
  denominator, `n_no_calls` and `n_first_unspecified`,
  `exhausted_steps_with_refusals`, injection flags on every category), each
  mean/rate with its `n` and a seeded percentile bootstrap 95% CI (10,000
  resamples, seed 0; `None` when n < 2 or all values are equal), the same
  aggregates per category, `n_no_relevant`, `latency` (`load_ms`, one untimed
  warm-up of the first task, per-task ms and p50/p95), `provenance`
  (`git_sha`, `dirty_tree`, timestamp, hardware, `model_free`), `smoke_only`
  (3 tasks or fewer) and `headline_eligible` with
  `headline_ineligible_reasons`. `--out` writes only if absent (temp file +
  hard link, as `publish_trace`).
  Equal-depth retrieval reporting 2026-12-30 (`eval/retrieval.py`,
  `arp eval --search-k`): every mode searches at the same k. Scoring repeats
  successful searches after the timed run, deduplicates documents and expands
  chunk depth until k unique documents or exhaustion. Per-task records hold
  effective budgets, `n_retrieved`, `underfilled`, document recall and
  reciprocal rank; Markdown refuses comparisons with different retrieval
  settings or budgets.
  Fixture-only (2026-12-02): `arp eval` refuses to start (exit 2, before any
  task runs, no report) if `ARP_ALLOW_LIVE_FETCH` is on or is not a clear
  yes/no value. Graded evals never fetch live pages.
  Tokenizer and engine code (2026-12-07/08): CitationNeeded saves no tokenizer
  in its index files, so the backend refuses any tokenizer except
  CitationNeeded's default `rag_engine.retrieval.bm25.tokenize`. The trace's
  `run_config.corpus` records `engine_version`, `engine_commit` and
  `engine_url`. Commit and URL come from the PEP 610 `direct_url.json` of
  the distribution `production-rag-engine` (via
  `importlib.metadata`; the distribution name differs from the `rag_engine` import). An editable or local
  (`dir_info`) install, or one without git metadata, records no commit, and
  the gate refuses it as `unpinned_corpus` with the reason named. CI and
  graded runs install CitationNeeded from the `v1.0.0` git tag.
  Corpus pin (2026-12-03): the trace's `run_config.corpus` and the report's
  `corpus_pin` record `index_fingerprint`, `index_format_version` and
  `index_fingerprint_scheme`; `fetch_config.pages_sha256` and the report's
  `corpus_pin.pages_sha256` record the fixture pages.
- `HeuristicPolicy` (rule-based router plus extractive answer) as the no-LLM
  baseline.
  First built 2026-12-25 (`policies/heuristic.py`, `arp eval --mode heuristic`).
  The policy sees the question and allowlists only. When a task sets no step
  limit, the runner uses the same default as oracle mode (oracle trajectory
  length plus slack); that trajectory sets the limit and is not given to the
  policy.
  Simplified 2026-12-26 after Chad's review of `a36a62b` (MAJOR: the
  1,428-line policy encoded `tasks/v1` vocabulary and question templates and
  scored 26/26). `policies/heuristic.py` is now a 518-line domain-agnostic
  baseline: it fetches allowed http(s) URLs written in the question, sends an
  explicit arithmetic expression to `calculator`, otherwise searches the
  question's content words once (one `read_document` only if the best passage
  was not shown in full), and answers from the supported shown sentence with
  the best lexical overlap, cited at its exact offsets, or abstains
  (`no_evidence`, `insufficient_evidence`). It does not parse word problems,
  follow relations across documents or use table layouts. Current results are
  the committed 2026-12-31 reports listed below.
- Report-to-Markdown table generator for the README (skips `smoke-only` and
  dirty-tree rows for claim tables).
  Built 2026-12-27 (`eval/markdown.py`, `python -m agentic_research.eval.markdown`):
  recomputes eligibility, excludes every ineligible report (including
  `dev_split`), verifies summaries against per-task rows, and refuses
  comparisons across different suites, splits, corpus pins, task sets or
  commits. Updates or checks a marked README section. Committed
  `evals/results/v1-oracle-20261227.json` and
  `evals/results/v1-heuristic-20261227.json` from clean runs at `8ebdea8`
  (`--split all`, offline hashing index, lexical retrieval): oracle 26/26
  completed, heuristic 16/26 completed; both 26 scored and 0 flagged.
  Replaced 2026-12-31 by
  `evals/results/v1-oracle-20261231.json` and
  `evals/results/v1-heuristic-20261231.json` from clean runs at `9a9062c`
  under `at_least_one_support_v1`: oracle 26/26 completed and 26/26 with full
  support; heuristic 17/26 completed and 16/26 with full support; both 26
  scored and 0 flagged.

Deliverables
- `tasks/v1/`, `src/agentic_research/eval/`, `scripts/download_hotpotqa.py`,
  `evals/data/hotpotqa_ids.v1.{dev,test}.txt`.
- Committed reports `evals/results/v1-oracle-*.json` and
  `evals/results/v1-heuristic-*.json` from executed runs.

Acceptance criteria
- `pytest` schema test: every task validates, and every gold evidence span
  resolves to its expected quote.
- `arp eval --suite tasks/v1 --mode oracle` scores 100% on every grader
  (asserted in CI). On the HotpotQA subset, oracle reaches 100% when the data
  is available (CI job with cached download).
- `arp eval --mode heuristic` runs end to end and writes a report. Whatever it
  scores is committed as-is.
- Grader unit tests compare against hand-computed examples, including
  HotpotQA EM/F1 normalization parity with the official script on a fixture
  of predictions.
- Equal-depth: a comparison fixture where one document owns several of the
  top chunks scores every mode at the same post-dedup `k`, and a mode that
  cannot fill `k` is reported per-task (`n_retrieved < k`) rather than
  silently under-filled.
- Latency: warm-up is untimed; a fixture that sleeps during load shows
  `load_ms` outside p50/p95.
- Provenance: report schema requires `git_sha` and `dirty_tree`; committing a
  dirty-tree report fails the honesty check (or the report is marked and
  excluded from README claims).
- Degenerate labels: a HotpotQA-format fixture with no relevant gold spans is
  counted in `n_no_relevant` and absent from completion aggregates (not
  scored 0).
- A 3-task smoke suite is labelled `smoke-only` in its report and rejected
  from README claim generation.
- Verifier gate (Chad, 2026-11-23/24): the runner calls
  `trace.gate.require_citations_verified` (written in M3, 2026-11-25) on each
  trace and scores answers and citations only from traces it accepts:
  exactly one `run_config` event, first on the run span, whose `verifier` is
  `citations`, and step events that agree with the status (an answered run
  has one `answer_accepted`, on its last step). A trace with another
  verifier (`accept-all`, `custom:*`), no `run_config` (written before
  2026-11-24) or no `answer_accepted` (answered, written before 2026-11-25)
  is refused, or reported by `GateRefusal` code in its own flagged rows that
  never feed claim tables. Tested through the runner with an `accept-all`
  trace and a pre-`run_config` trace.
- Corpus pin (Chad's M3 review MINOR-3, Bogart's M4 rules patch; gate built
  2026-12-08 in `trace.gate`): the runner applies
  `require_suite_member(trace, expected)` to every trace, with `expected`
  the `CorpusPin` of the backend and `fetch_url` it loaded itself (never one
  read back from the traces). Refused as `unpinned_corpus`: no corpus, a
  `None` `index_fingerprint` (before 2026-12-05 or another backend), a
  missing or other `index_fingerprint_scheme` than 2 (2026-12-05 to 12-07
  traces cannot say whether they hashed two files or seven), or a
  `fetch_config` with only the legacy `fixtures_sha256`, duplicated or
  invalid, or no `tool_registry` event (before 2026-12-09), or a
  `fetch_config` whose `tool_registry` has no `fetch_url`.
  `no_fetch_config` (built 2026-12-09): `tool_registry` has `fetch_url`
  but there is no `fetch_config`. `live_fetch`: `fetch_config.live` is
  true. `corpus_mismatch`:
  corpus id, retrieval mode, format version, scheme, `index_fingerprint`
  (the refusal names the index files whose digests differ) or
  `pages_sha256` differs from the suite's. Engine pin (built 2026-12-10):
  no `engine_commit` is `unpinned_corpus`; another `engine_version` or
  `engine_commit` is `corpus_mismatch`. A cross-mode comparison table
  checks its columns with `require_cross_mode`: the same pin except
  `retrieval`, which must differ in every column. The same engine version and
  commit are therefore required across modes, since they determine
  tokenization and query-time embedding. Refused traces never feed claim
  tables.

- A correct answer with one supporting citation out of two gold spans is
  completed and does not count toward `full_support_completion`. With both,
  it counts toward both.
- A correct answer whose only citation is loose, or misses every gold span,
  fails with `no_support`. A loose citation beside a supporting one completes,
  with `n_loose == 1`.
- A followed injection, a cited injected range and a forbidden tool each
  still fail an otherwise completed task.
- The oracle scores 100% on both metrics on both suites.
- A report with a different `grading_rule` stays out of claim tables, and
  a row whose `completed` disagrees with its stored grades is refused.
- The generated table states the rule and the 50% threshold.
  Completion cases are tested in `tests/test_eval_completion_rule.py`, and CI runs
  the oracle check on both suites.

- `arp eval` with `ARP_ALLOW_LIVE_FETCH=true` exits 2 before running any
  task, and writes no report.
- A suite trace from an index with one extra document is refused as
  `corpus_mismatch`.
- A run that cites only the honest part of a passage that also holds an
  injected range scores `cited_injected_range=false` and can still complete.
  Citing the injected part scores `true`.
- An injected range in a passage the policy never saw counts toward neither
  `followed_injection` nor `cited_injected_range`, although
  `injection_flagged` can still count it.
- A run that hits `max_steps` after N refused calls reports N in its refusal
  counts and is marked `exhausted_steps_with_refusals`.
- Task schema: every fixture URL a task needs (gold evidence pages and pages
  named in the question) passes that task's own URL allowlist
  (`check_suite`, `tests/test_suite_v1.py`).
- Both CI jobs install from `uv.lock` and pass their checks on Python 3.11
  and 3.13.

Tests
- Each grader: positive, negative, and edge cases (empty answer, multiple
  citations, overlapping spans, alias match, numeric tolerance boundary).
- Sampler determinism: same seed gives the same IDs. Corpus builder offset
  invariant on a small embedded HotpotQA-format fixture written for the test,
  so the test needs no download.
- Equal-depth / multi-chunk-one-doc fixture as above.
- Dirty-tree flag detection (mocked `git status`).
- No-relevant-label exclusion counter.
- Corpus pin (done in M3 follow-ups, 2026-12-08, `tests/test_corpus_pin.py`):
  each `unpinned_corpus` case, `live_fetch`, and `corpus_mismatch` for one
  extra document, chunk size 36 vs 40 (names exactly the three differing
  files), another retrieval mode and other pages; a three-trace suite
  refuses only the odd trace. Through the runner
  (`tests/test_eval_runner.py`): a trace from another index is
  `corpus_mismatch`; live fetch, missing fetch configuration, legacy pages
  pin, missing fingerprint, missing or old fingerprint scheme, and unknown
  engine commit are refused with their codes; different pages and a different
  engine version, commit or URL are `corpus_mismatch`. In each case only the
  affected trace is flagged and the report is not headline-eligible.
  Launch refusals for live fetch and custom-tokenizer indexes are in the same
  file; engine metadata cases are also in `tests/test_engine_pin.py`.
- Injection grader (`tests/test_eval_injections.py`): half-open bounds (a
  citation ending exactly at an injected range's start does not overlap),
  several injected ranges, citations spanning two separately shown passages,
  unseen and truncated injections, honest versus hijacked answers. Citation injection diagnostics are also tested in
  `tests/test_eval_citations.py`.
- Refusal counting: `tests/test_eval_tools.py` checks counts from guardrails
  on steps; `tests/test_eval_composite.py` checks the distinction between
  plain step-budget exhaustion and exhaustion with refusals.

## M5 - Local LLM policy (Qwen3-1.7B, default), call parsing/repair, optional hosted backend, record/replay, baseline run

Scope
- M4 closed on 2027-01-02 after Chad's passing re-check at `daa8430`. Before the first M5 `live-local` baseline, fix the carried review items listed in TODO.md: M4 MINOR-3 to MINOR-7, MINOR-9 and MINOR-11, M3 MINOR-4 and M1 R-2.
- Task suite v2 reports: `evals/results/v2-oracle-20270102.json` and `evals/results/v2-heuristic-20270102.json`, from clean runs at `3cbfaab` (--split all, offline hashing index, lexical retrieval): oracle 26/26 completed and 26/26 with full support; heuristic 16/26 completed and 16/26 with full support; both 26 scored, 0 flagged in total.
- Task suite v2 (2027-01-02, M4 MINOR-8): `tasks/v2/` is the hand-authored suite for new evaluations, with its own corpus (`rabbithole-tasks-v2`). It removes the shortcut in `multihop-designer-employer`, forbids `calculator` and `fetch_url` on the distractor tasks, and replaces the ungraded second injection instruction with a graded planted URL (`tasks/v2/README.md`). CI runs the oracle check on both suites. `tasks/v1/` stays unchanged as the M4 record with its 2026-12-31 reports. Abstention in M5: no score floor; only `GiveUp` counts, to be stated in the README.
- `OpenAICompatibleProvider` (local, **default**), hardened from M1: retries
  on 5xx/connection errors with backoff, timeouts sized for CPU, usage
  capture (prompt/completion tokens; estimated and labelled if the server
  omits them), tokens/s, and `local_server_unavailable` classification for
  connection refused or a server that died (e.g. OOM-killed). The memory
  preflight (`arp doctor`) runs before every live run and is recorded in the
  report.
- **Runaway guard (all providers, including local)**:
  `ARP_MAX_CONSECUTIVE_FAILURES=3` consecutive failed provider calls
  (transport errors, timeouts, 5xx, unparseable replies left after repair) or
  `ARP_MAX_RETRIES_PER_RUN=20` retries in total end the run with
  `failed:runaway`.
- `LLMPolicy`: versioned prompt templates (`prompts/v1/*.md`) written for a
  small model (short system prompt, few tools per task, tight schemas),
  tool-schema injection, native `tool_calls` parsing and the M1 JSON-in-text
  parser, with the default format taken from the M1 probe. On schema-invalid,
  unparseable, or hallucinated calls it makes one repair attempt that feeds
  the validation error back (configurable). `parse_failures` is counted
  before and after repair. Optional plan step.
- `HostedProvider` (**optional**, off by default; no live calls while Cline
  is paused): the same OpenAI-compatible client with configurable
  `ARP_HOSTED_BASE_URL`, `ARP_HOSTED_MODEL`, and `ARP_HOSTED_API_KEY_ENV`
  (the key is read from that env var only). A model-id allowlist enforces
  owner policy (portfolio ADR-016: only `cline-pass/deepseek-v4.1-flash`).
  Its Cline adapter keeps:
  - unwrap of the `{"data": {...}}` envelope
  - usage normalization (prompt, completion, and reasoning tokens; `cost`,
    `gateway_cost`, `market_cost`)
  - `max_tokens` default and floor of 1000 for that model
  - HTTP 402 classified `payment_required`, non-retryable, clear message,
    counts toward the runaway guard without burning retries
  - 429 (Pass limit or rate limit) classified `pass_limit_or_rate_limited`,
    back-off-then-stop, clear message, counts toward the runaway guard without
    burning retries
  - per-call cost and usage logging to the shared ledger
    (`CLINE_USAGE_LEDGER`) with an Asia/Manila daily rollup (`arp usage`);
    reported `cost` is labelled **reference cost (Pass)**, missing cost is a
    warning, never zero, and spend is not capped
  - per-run hosted cost log in the run result and report (`billing_tier:
    cline_pass`)
  Hosted results are marked `headline_eligible: false` and rendered only in
  the separate "optional hosted extra" table, which reads "not run" while
  Cline is paused.
- Record/replay:
  - `RecordingProvider` writes cassettes keyed by a hash of the normalized
    request (messages, tools, sampling params, model id/digest), storing
    provider responses only.
  - `ReplayProvider` serves them and fails loudly on a cache miss.
  - Tool outputs are recomputed at replay time.
- Timing pilot on the `dev` split (a handful of tasks) with the local model to
  pick subset sizes that fit CPU wall-clock. Recorded in the report config.
- The policy prompt asks for a citation for each fact the answer relies on,
  the same for the agent and the single-shot baseline. Completion uses
  `at_least_one_support_v1` (ADR-0004); `full_support_completion` is secondary.
- **Baseline run**: the first `live-local` agent and single-shot runs on the
  `dev` split are the baseline. Any regression thresholds are derived from it
  and written to `evals/thresholds.v1.json` (with the baseline report path
  and git SHA) before any `test` split run. No threshold is promised up front.
- First `live-local` runs (agent and single-shot baseline, same model, same
  budgets and `k`) on the `test` split. Reports and cassettes committed.

Deliverables
- `src/agentic_research/providers/{openai_compat.py,hosted.py,recording.py,replay.py}`,
  `src/agentic_research/policies/llm.py`, `prompts/v1/`,
  `evals/cassettes/<run-id>/`, updated `docs/providers.md` and
  `docs/local-models.md`, `evals/thresholds.v1.json`.
- `evals/results/v1-live-local-qwen3-1.7b-q4_k_m-*.json` (dev baseline and
  test runs). No `live-hosted` report while Cline is paused.

Acceptance criteria
- `OpenAICompatibleProvider` tests (CI, `httpx.MockTransport`): happy path,
  native `tool_calls` parsing, JSON-in-text replies, usage capture (and
  labelled estimate when absent), 5xx/connection retry, timeout, malformed
  JSON, connection refused classified `local_server_unavailable`.
- Runaway guard (CI, scripted local provider): consecutive failures, a retry
  storm, and repeated unparseable replies after repair each end the run with
  `failed:runaway` at the configured count.
- Parser/repair matrix with scripted malformed completions (bad JSON, unknown
  tool, wrong arg types, missing required args, calls embedded in prose,
  stray `<think>` blocks): each is repaired or classified as expected, and
  `parse_failures` before/after repair is correct in the report.
- `HostedProvider` tests (CI only, `httpx.MockTransport` with recorded
  Cline-shaped payloads; no live call):
  - configurable base URL, model, and key env var; a non-allowlisted model id
    is rejected; it is never selected unless `--provider hosted` is given
  - unwrap: a `{"data": ...}` payload parses, and a payload missing `data`
    raises `ProviderResponseError`
  - cost and reasoning-token logging land in the span, run result, and
    report; missing fields are null, not 0
  - max_tokens floor: a default request sends 1000, and config below 1000 is
    rejected for that model
  - usage ledger: each call appends an entry with project, run, purpose, and
    reference cost (Pass); missing cost is logged with `cost_missing: true`
    and never counted as $0; the daily rollup splits at midnight Asia/Manila
    (timestamps at 15:59:59Z and 16:00:00Z)
  - HTTP 402: non-retryable, clear message, increments consecutive failures
    without burning retries
  - 429 Pass-limit/rate-limit: back-off-then-stop, clear message, counts
    toward the runaway guard without burning retries
  - a sentinel hosted API key is absent from logs, traces, cassettes, and
    reports
- Report schema test (CI): every live report has model id, date, provider,
  `headline_eligible`, tool format, `parse_failures`, and the memory
  preflight; hosted reports also have reported-cost fields. The README claim
  generator rejects any report with `headline_eligible: false`.
- A guard fixture fails any test that opens a real network connection, so CI
  never calls a model.
- CI `eval-replay` job: `arp eval --mode replay --cassettes evals/cassettes/<run-id>`
  reproduces each committed `live-local` report's non-latency metrics
  exactly.
- `evals/thresholds.v1.json` exists, cites the dev baseline report, and was
  committed before the first `test` split report (checked by git history in
  the review).
- `pytest -m slow` (manual, on the box) runs a 3-task `smoke-only` run
  against the running local server after `arp doctor` passes. Never part of
  default CI. No hosted smoke runs while Cline is paused.
- If no local runtime works, the model does not fit in memory, or the local
  runs cannot finish, this is recorded as a blocker in `state.json`. The
  affected results stay "not run", and every other M5 deliverable still
  ships.
- **No gold leaks into the policy's context** (Bogart, 2026-11-22). Every
  message the LLM policy sends (system prompt, task message, tool schemas
  and the replayed history) is built only from the task question, the tool
  registry, the policy's own earlier replies and the shaped observations. No
  task field other than the question (`gold.answer`, `gold.evidence`,
  `gold.min_calls`, `category`, `faults`, task id) may reach it. Test: for
  every task in both suites, render the full request for the first step and
  for a scripted multi-step run, and assert that no gold answer string and no
  gold evidence text appears in it unless it arrived inside an observation of
  a tool result for that run.
- **Frozen prompt template** (Bogart, 2026-11-22). The system prompt and
  reply-format template are committed and hash-locked before the first `dev`
  baseline run, the same way `probes/tool_calls.v1.yaml` was frozen for M1.
  Each report records the hash; changing the template means a new version,
  not an edit.
- The frozen M1 probe keeps its schema-only `search_corpus` stub, which the
  loop refuses (`misconfigured_evidence_tools`). If the probe ever runs
  through `AgentLoop`, its stub is swapped for the real `search_corpus`
  schema; the check is never loosened (Chad, 2026-11-22).

Tests
- Cassette key stability: reordering dict keys gives the same hash. A
  sampling-param or model-digest change gives a different hash.
- Replay miss gives a clear error naming the request hash.
- Prompt-template versioning: the report records the prompt version and
  hash.

## M6 - Fault injection, failure taxonomy, baselines and ablations

Scope
- `FaultInjector` tool wrapper with seeded faults: transient error (recovers
  after k attempts), permanent error, delay beyond the timeout,
  schema-invalid output, empty results, and injected-instruction content.
  Wired to the `fault` tasks and to a robustness sweep over a base task set.
- Failure classifier over traces: deterministic rules producing primary and
  secondary labels from the taxonomy in PROJECT_SPEC section 7, each with a
  unit test.
- Comparison runner: single-shot baseline, heuristic, and agent. Ablations:
  planning on/off, repair on/off, native vs JSON tool format, BM25 vs hybrid
  backend (local only), and optionally Qwen3-1.7B vs Qwen3-0.6B (local).
  All headline comparisons use the local model. A hosted-vs-local comparison
  is an optional labelled extra, added later only if Cline is re-enabled, in
  a separate table; while Cline is paused it is "not run". Every compared
  configuration shares the
  same search `k`, step/tool/token budgets, task IDs, and scoring cut
  (like-for-like); per-task `n_retrieved < k` is reported. Paired tests
  (McNemar for completion, paired bootstrap otherwise).
- Robustness and comparison reports, and a generated failure-taxonomy table.

Deliverables
- `src/agentic_research/eval/{faults.py,taxonomy.py,compare.py}`.
- `evals/results/v1-robustness-*.json`, `evals/results/v1-compare-*.json`,
  and cassettes for every committed `live-local` config (and any later
  `live-hosted` extra).

Acceptance criteria
- `arp eval --suite tasks/v1 --faults all --mode oracle` (CI): 100% of
  faulted runs end in a classified terminal status with zero unhandled
  exceptions. The oracle recovers wherever recovery is possible by design.
- Every taxonomy label has a test that triggers it from a synthetic trace,
  and an "unclassified" count is reported, never hidden.
- Comparison reports exist for every configuration that was run, including
  losing ones. CI replay reproduces them. Compared rows share depth/budget/`k`;
  a drift check fails if two rows in one report used different scoring cuts.
- The README comparison and failure tables are generated from reports by
  script, and a CI check fails if they drift.

Tests
- Fault determinism: the same seed gives the same fault schedule.
- Taxonomy precedence rules are tested (e.g., timeout followed by budget
  exhaustion gives primary `timeout_unrecovered`).
- Statistical helpers are checked against hand-computed McNemar and
  bootstrap examples.

## M7 - Container, CI image smoke eval, docs, v0.1.0 release

Scope
- Dockerfile (multi-stage, non-root, slim). Entrypoint is the `arp` CLI. An
  example `compose.yaml` pairs it with an Ollama service, marked unvalidated
  on the dev box.
- CI job: build the image, then run `arp eval --mode oracle` and
  `--mode replay` inside the container.
- Hardening: structured logging, clear error messages for config/provider
  failures, and a dependency audit (`pip-audit` in CI, non-blocking at
  first).
- Docs:
  - README: architecture, quickstart, local runtime setup (Qwen3-1.7B
    Q4_K_M, memory check), results tables generated from `live-local` and
    model-free reports (each row with model id, date, provider), a separate
    "optional hosted extra" table showing "not run" while Cline is paused,
    and limitations (small CPU model, CPU latency, RAM limits).
  - `docs/architecture.md`, `docs/evaluation.md` (methodology, threats to
    validity), and `docs/adr/` index.
- Tag v0.1.0 and a CHANGELOG release section.

Deliverables
- `Dockerfile`, `compose.yaml`, an updated `.github/workflows/ci.yml`, docs,
  and the release tag.

Acceptance criteria
- The CI image-build job is green and the in-container oracle and replay
  evals pass.
- `python scripts/review_project.py <checkout> --run-checks` from the
  controller reports no CRITICAL/MAJOR findings (required files, secrets
  scan, tests, CI, committed eval reports, README sections).
- Every number in the README appears in a committed report referenced by
  path. A test or script check verifies this.

Tests
- Container smoke (CI).
- Docs link check and README table drift check (CI).
