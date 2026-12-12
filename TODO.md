# TODO

Short-horizon task list. Milestones and acceptance criteria live in `PLAN.md`.

## Upstream (CitationNeeded)

- [x] CitationNeeded `v0.1.0` tag exists (`bf0c83b`, contains `cdd892e`).
- [x] Diff the `v1.0.0` interface against `v0.1.0` (2026-10-28, against
      `977f091`): no breaking changes; pin bumped to
      `git+https://github.com/miguelzzzzzzzz/CitationNeeded@v1.0.0`;
      ADR-0002 note added.
- [x] `v1.0.0` tagged at `b8015f3` (not `977f091`); re-verified 2026-10-29:
      interface unchanged from `977f091` (version string only). Pin final.
- [x] When M3 starts: wire `RagEngineBackend` to index format 2
      (`documents.jsonl`, explicit `corpus_id`, `search --json` `hits` +
      `schema_version`; 2026-11-17). The citation check on normalized text +
      `content_hash` is the M3 `CitationVerifier` item below.

## Model policy (2026-10-25, ADR-0009: local-first while Cline is paused)
- [ ] Do not call the Cline API until the owner re-enables it
- [ ] Default model: Qwen3-1.7B GGUF Q4_K_M on CPU via Ollama or llama.cpp `llama-server`
- [ ] Hosted backend optional only; hosted rows "not run" in reports and README
- [ ] If Cline returns: add hosted runs as a separately labelled extra (revisit ADR-0009)

## M1 - Scaffold, tool contracts, registry, calculator, trace schema, local runtime and tool-calling probe (done 2026-11-08)
- [x] Packaging (src layout, `agentic_research`, `arp` entry point), ruff, mypy --strict (src and tests), pytest, 96% branch-coverage floor, autouse network guard (2026-10-30)
- [x] CI workflow (py3.11 + py3.13; lint, format check, mypy, `pytest -m "not slow"` with coverage) (2026-10-30)
- [x] `Tool` protocol, `ToolContext`, `RetryPolicy`, `ToolResult`/`ToolError` + error-class enum (2026-10-30)
- [x] `ToolRegistry` with JSON-schema export (OpenAI `tools` format, checked against the JSON Schema meta-schema), arg/output validation to structured errors (2026-10-30)
- [x] `calculator` AST whitelist evaluator with bounds, table-driven rejection tests, and hypothesis agreement tests; `ToolFailure` for classified tool failures (2026-10-31)
- [x] Trace schema v1 (`agentic_research.trace`: header + run/step/provider_call/tool_call spans, `parse_failures`), JSONL `write_trace`/`TraceWriter`/`read_trace`, round-trip and schema-version mismatch tests (2026-11-01)
- [x] `arp tools schema` command (`--tool NAME`; built-in set from `tools.builtin.default_registry()`; output checked against the JSON Schema meta-schema) (2026-11-01)
- [x] `.env.example` (checked against the `ARP_*` names in the docs; secrets empty), README skeleton (architecture / usage / evaluation "not run"), CHANGELOG (2026-11-02)
- [x] Copy approved project ADRs (0001-0009) into `docs/adr/` with index (2026-10-30)
- [x] Install a local runtime: llama.cpp `llama-server` b12032 CPU build + Qwen3-1.7B Q4_K_M (`unsloth/Qwen3-1.7B-GGUF` @ `d7f544e`), sha256s, server version, ctx 4096, flags and reported memory buffers pinned in `docs/local-models.md`; `scripts/local_runtime.sh install|verify|serve` (2026-11-02)
- [x] `arp doctor` memory preflight (`MemAvailable` vs model + KV + compute buffers + headroom; repacked weights make this about 1.8 GiB, not GGUF + KV, see `docs/local-models.md`; swap reported but never counted) + pinned serve-flag check (`-c 4096`, `--cache-ram 0`) + `/v1/models` check + tests with fake `/proc/meminfo` (2026-11-03)
- [x] Minimal `OpenAICompatibleProvider` (chat + `tools`, timeout, usage, native `tool_calls` parsing) + MockTransport tests + one slow live Qwen test (2026-11-04)
- [x] JSON-in-text tool protocol: strict parser, `<think>` strip, reason codes, `parse_failures` counter + table-driven tests (2026-11-05)
- [x] Freeze commit: `probes/tool_calls.v1.yaml` (20 tool-expecting prompts) + `config/probe.toml` (`probe_sha256`, `min_valid = 18`, `n = 20`) before any probe run (2026-11-06)
- [x] `arp probe tool-calls` implemented (native vs json; refuses dirty tree / hash mismatch; Wilson CI; decision rule; smoke-only report) (2026-11-06)
- [x] Live `arp probe tool-calls` on the box (2026-11-06): native 20/20, json 10/20, chosen default `native`; report + docs/providers.md + ARP_TOOL_FORMAT=native committed
- [x] Chad's M1 re-check at `60e7ad9`: PASS (0 CRITICAL, 0 MAJOR); M1 may close and M2 start with the MINORs below tracked (2026-11-07)
- [x] Chad M1 FAIL remediation: observe doctor flags, `--reasoning-format none` + `reasoning_content`, MINOR-1..8 (OPT-2 deferred)
- [ ] OPT-2 (deferred, accepted by Chad): typed pydantic `ProbeReport` schema (owner: Kim)

## M1 follow-ups from Chad's re-check (non-blocking MINORs; R-8 withdrawn)
- [x] R-3 (priority, early M2; owner: Kim; done 2026-11-08): tests for a non-empty `<think>` in content in both scorers (native must fail even with valid `tool_calls`); return `think_block_unclosed` from the shared think check and test it on the native path
- [ ] R-1 (owner: Kim): `/props` only fills gaps; either compare `n_ctx`/`total_slots` against the cmdline and refuse on mismatch, or say "fills from `/props`" in docs/CHANGELOG; delete the dead `reasoning_format` branch
- [ ] R-2 (owner: Kim): doctor refuses when the observed GGUF sha256 or `llama-server --version` differs from the pins, or when hashing failed; tests for both
- [ ] R-4 (owner: Kim): one test composing `observe_runtime(proc_root=fake)` (fake `net/tcp`, `fd/` symlinks, `cmdline`) through `run_doctor` and `runtime_metadata`, asserting `observed` provenance
- [ ] R-5 (owner: Kim): render box-local paths in reports/docs as `$ARP_RUNTIME_DIR/...` or basename + sha256; keep raw cmdline only if labelled box-local
- [ ] R-6 (owner: Kim): produce the live smoke artifact from code (real timestamp, observed metadata) or relabel it as a hand-scrubbed transcription
- [ ] R-7 (owner: Kim): document the capture configuration and scrubbing of `llama_server_chat_completion_tool_reasoning.json`, or label it synthetic
- [x] R-9 (owner: Kim; done 2026-11-09): one sentence in `docs/providers.md`: JSON moved 10 to 6 between runs with different `--reasoning-format` settings; no causal claim from two runs
- [ ] OPT-1 (optional; owner: Kim): replace the always-skipping `test_live_probe_marker_exists_for_manual_runs`
- [x] Chad's M2 spot-check nit (done 2026-11-17): a plain `pytest` with no `-m` filter passes without a local server (`test_live_server_serves_the_pinned_model` skips when unreachable); the live Qwen test accepts the empty `<think></think>` Qwen3 emits under `--reasoning-format none` via the shared think check

## M2 - Agent loop, run state, budgets, timeouts/retries, scripted provider (done 2026-11-16)
- [x] R-3 first (see above; 2026-11-08)
- [x] `RunState` + `Action` union (`ToolCall | FinalAnswer | GiveUp`) + `Policy` protocol + `Budgets` (`agentic_research.agent`; terminal statuses, JSON round-trip; 2026-11-09)
- [x] `ToolExecutor`: per-call timeout, seeded backoff retries for `transient`/`timeout` only, injectable clock/sleeper, optional deadline (`agentic_research.tools.executor`; 2026-11-10)
- [x] Chad M2 check 1: `idempotent` tool flag; registry refuses `timeout` in `retry_on` without it (2026-11-11)
- [x] Loop with budgets (steps, tool calls total/per tool, deadline, tokens, repair attempts), step timeout, verifier hook (`agentic_research.agent.loop.AgentLoop`; 2026-11-11)
- [x] Chad M2 check 2: run deadline passed into `ToolExecutor.execute`; attempts and backoff sleeps charged to `elapsed_s` + `tool_attempts`/`backoff_s`, with tests (2026-11-11)
- [x] Loop detection: identical (tool, normalized args) beyond a threshold gives a guardrail observation, then `failed:loop` (`agentic_research.agent.guards.LoopGuard`; 2026-11-12)
- [x] Observation shaping: deterministic truncation of tool outputs, eliding old observations to one-line summaries (no LLM) (`agentic_research.agent.observations`, `RunState.observations`; 2026-11-12)
- [x] `ScriptedProvider` (canned turns incl. malformed arguments/bodies and provider errors, JSON script files), `OraclePolicy`, `LLMPolicy` skeleton (native + json parsing, `parse_failures`, token charging), `PolicyFailure` -> `failed:<reason>` (2026-11-13)
- [x] Tracer on every span (run/step/provider_call/tool_call, incl. `parse_failure` on provider calls and per-attempt tool spans); `arp run --provider scripted --script FILE` and `arp trace show FILE`; golden two-step trace test (`tests/fixtures/scripts/two_step.json` -> `tests/fixtures/traces/two_step.golden.jsonl`, timings normalized) (`agentic_research.agent.tracing`, `trace.show`; 2026-11-14)
- [x] Request Chad's M2 review: done, reviewed at `f36a6c4` on 2026-11-14 (0 CRITICAL, 2 MAJOR, 7 MINOR, 7 OPTIONAL)
- [x] M2 review MAJOR-1: verifier bounded by step timeout and run deadline; `failed:verifier_timeout`; late acceptance not honoured (2026-11-15)
- [x] M2 review MAJOR-2: virtual-time budget property test asserts deadline (`DEADLINE_TOLERANCE_S`), tokens and repairs bounds; ADR-0006/SPEC/PLAN budget rules (Bogart's patch, reconciled) (2026-11-15)
- [x] M2 review MINOR-4: tokens of unparseable replies charged (`PolicyFailure.tokens`) (2026-11-15)
- [x] Chad's M2 re-check at `1200762`: PASS (0 CRITICAL, 0 MAJOR); M2 closes once new MINOR N-1 has an owner (2026-11-15)
- [x] Re-check N-1 (owner: Kim; done 2026-11-16, before M3's real verifier): `scope.expired()` checked after every timed policy, verifier and tool call, so an outcome after a fired limit (returned after swallowing the cancellation, or raised something else) is a timeout, not `succeeded`/`*_error`; `late_result_ignored` step event; README/CHANGELOG trace-overwrite wording made accurate
- [x] M2 review MINOR-1 (2026-12-11): `arp run` publishes the trace with `trace.publish_trace` (fsynced temp file in the same directory, `os.link` to the target, temp name removed), so a file created at `--trace-out` during the run is never replaced; the run exits 2 and names the temp file that keeps its trace (also when the link fails for another reason, e.g. no hard links); mid-run test through the real CLI; README/CHANGELOG updated
- [ ] M2 review MINOR-2 (before M5/M6; owner: Kim): provider-call span (and tokens, if known) for a policy call cancelled by timeout
- [ ] M2 review MINOR-3 (before M4/M5 latency; owner: Kim): `started_at`/`ended_at` on `ProviderCallInfo`
- [ ] M2 review MINOR-5 (owner: Kim): ~~`run_config` (seed, all limits, step timeout)~~ (done 2026-11-24, with verifier and corpus) and `budget_counters` events in the trace; `backoff_s` on failed attempt spans
- [ ] M2 review MINOR-6 (owner: Kim): schedule R-2 (and R-1) as M5 prerequisites in PLAN.md
- [ ] M2 review MINOR-7 (owner: Kim): `.env.example` budget sentence vs CLI flags
- [ ] M2 review OPT-1..OPT-7 (optional; see Chad's review)
- [x] Known limits raised with Chad (he classified them as MINOR-3, MINOR-2, MINOR-1): provider-call spans share the policy call's interval (one call per step in M2); a policy that times out reports no provider-call span; `arp run` checks for an existing trace file before the run, then replaces atomically (not an exclusive create)

## M3 - Research tools on the project-01 retriever, citations, guardrails (done 2026-12-03)
- [x] Chad's hybrid nonsense-query note: `test_query_without_a_matching_term` already asserts hybrid returns k weak neighbours while lexical returns none, so abstention cannot rely on "no hits" (2026-11-17)
- [x] Search backends (2026-11-17): `Passage`/`StoredDocument`/`SearchBackend` contract, `parse_search_payload` (`schema_version` gate, `hits`), `RagEngineBackend` (format 2 only, explicit `corpus_id`, tamper refusal via `load_index`, lexical default + hybrid), `FixtureSearchBackend`; CitationNeeded `v1.0.0` git dependency (locked `b8015f3`); fictional fixture corpus `rabbithole-tasks-v1`; shared contract suite on both backends, pinned doc id, `search --json` CLI equivalence
- [x] Tools (2026-11-18): `search_corpus` (same arguments as the probe stub; the probe keeps its frozen v1 stub schema, pinned by sha256) and `read_document(doc_id, start, end)` (at most 1500 chars, end clamped), both over `SearchBackend` in a worker thread; `research_registry(backend)`; `EvidenceStore` built from the run's recorded steps (only accepted results count), keyed by `(doc_id, content_hash)`, `covers()` over merged spans
- [x] Truncated observations (2026-11-19, ADR-0004 amendment from Bogart's patch, agreed by Chad): `search_corpus` observations cut at passage boundaries with `...[N passages omitted]` + `Observation.shown_passages`; `EvidenceStore.from_steps(steps, observations)` / `from_state` adds only fully shown spans (truncated `read_document` slice adds nothing; elision keeps evidence; `dropped` per step); k=10 test that nothing past the cut counts (fixture, lexical, hybrid); hybrid nonsense query ends `abstained` only via `GiveUp`; read cap vs shaper limit test
- [x] Chad's spot-check of `d670ed4` (2026-11-20): the omission marker lists omitted passages' `(doc_id, start_char, end_char)` (no text, not evidence), counted against `max_chars` with `+M more`; recovery test (0 shown, read back via the locators, only the reads ground); a default-size CitationNeeded chunk (256-token chunking, fixture-density prose) plus envelope and marker fits 2000; a result without an observation counts nothing (search and read)
- [x] Verifier slice (2026-11-21): M2 `RunState.evidence` / `Evidence` / `FinalAnswer.evidence_ids` placeholder removed (replaced by `FinalAnswer.claims`); `evidence_dropped_truncated` step event (`tool`, `shown`, `dropped`) on every tool step that dropped spans, including a result with no observation (Chad's spot-check item 3: counted in `dropped` and now surfaced in the trace); evidence store moved to `agentic_research.agent.evidence` (`step_evidence` per-step rule)
- [x] Verifier slice, ADR-0004 abstention checks (2026-11-21): answering the hybrid nonsense query is rejected (`no_citation`, then `ungrounded_citation`) and ends `budget_exhausted:repairs`; citations of omitted passages from a cut k=10 search are `ungrounded_citation` (fixture, lexical, hybrid); an elided-but-shown span grounds
- [x] Chad's spot-check of `4444938` (2026-11-22): (a) ADR-0004 amendment "every claim cited, every citation valid" with Bogart's wording (validity, freshness and shown-grounding only, no entailment check; "verified" is not "correct"; M4 labels `answered_when_unanswerable` / `wrong_answer_valid_citations`), mirrored in PLAN, README and the `citations` docstring; (b) `reason` (`truncated` / `no_observation`) on `evidence_dropped_truncated`; (c) `AgentLoop` refuses a registry whose `search_corpus`/`read_document` has another output model (`misconfigured_evidence_tools`), and a tool swapped in after construction ends the run `failed:evidence_unreadable` at its first result instead of letting a `GiveUp` end it `abstained`
- [x] M3 review: Chad checks ADR-0004 (both amendments) against the code (2026-12-03, matches)
- [x] M4 grader: `budget_exhausted:repairs` on an unanswerable task is graded as not abstained (2026-12-12, `eval.answers.grade_answer`: only `abstained` earns abstention credit; tested for `budget_exhausted` and `failed`)
- [ ] M5 no-gold-leak check (Bogart's exact wording, 2026-11-22; in PLAN M5 acceptance): every message the LLM policy sends (system prompt, task message, tool schemas, replayed history) is built only from the task question, the tool registry, the policy's own earlier replies and the shaped observations; no other task field (`gold.answer`, `gold.evidence`, `gold.min_calls`, `category`, `faults`, task id) may reach it. Test: for every task in both suites, render the full request for the first step and for a scripted multi-step run, and assert no gold answer string and no gold evidence text appears unless it arrived inside an observation of a tool result for that run
- [ ] M5 frozen prompt template (Bogart, 2026-11-22): system prompt and reply-format template committed and hash-locked before the first `dev` baseline run (like `probes/tool_calls.v1.yaml`); each report records the hash; a change is a new version, not an edit
- [ ] M5 rule (Chad, 2026-11-22): if the probe ever runs through `AgentLoop`, swap its schema-only stub for the real `search_corpus` schema; never loosen `misconfigured_evidence_tools`
- [ ] M5: `final_answer` with `claims` in the LLM policy's reply format (native tool schema + JSON-in-text) and in the history it renders back to the model; today `LLMPolicy` emits `FinalAnswer(answer=...)` without claims, which the `CitationVerifier` rejects as `no_citation`
- [x] `arp run` over a corpus (2026-11-23): `--index DIR --corpus-id ID [--retrieval lexical|hybrid]` runs with `research_registry` over a `RagEngineBackend`; `--verifier accept-all|citations` (default `citations` with a corpus, `accept-all` without; `citations` without a corpus is refused); `--provider oracle --trajectory FILE --question Q` (the PLAN M3 oracle search-read-answer trajectory runs from the CLI, `tests/fixtures/trajectories/velmora_designer.json`); `arp tools schema` lists `calculator`, `search_corpus`, `read_document` (research tools bound to `NoCorpusBackend` for export only). Scripted answers still carry no claims, so with the citation verifier they are `no_citation` until M5
- [x] `arp run` trace records the corpus id, retrieval mode and verifier (Chad's 2026-11-23 spot-check; 2026-11-24): `run_config` event on the run span (`RunConfig`: `verifier` label from the verifier's class, `corpus`, `seed`, `step_timeout_s`, all budgets), validated by `Trace`, shown by `arp trace show` as `config:`; `Trace.run_config` is `None` for older traces
- [x] `answer_accepted` step event with `claims`/`citations` counts when the verifier accepts (Chad's 2026-11-24 spot-check of 990c8a7; 2026-11-25); `Trace` requires a `run_config` to be the run span's first event at 0 s
- [x] Verifier gate as a library check (Chad, 2026-11-23/24; 2026-11-25): `trace.gate.require_citations_verified` refuses zero, two, non-first or invalid `run_config`, any verifier but `citations`, an answered run without exactly one `answer_accepted` on its last step, and acceptance that disagrees with the status (`GateRefusal` codes)
- [x] Reserved verifier labels (Chad's 2026-11-25 spot-check of d8ef865; 2026-11-26): `verifier_label` gives `citations`/`accept-all` only when `type(v) is CitationVerifier`/`AcceptAll`; subclasses, unrelated classes declaring either label and `__class__` spoofs record `custom:<module>.<qualname>` and are refused by the gate (`not_citations_verified`); `tests/test_trace_gate.py` passes only real `CitationVerifier` runs
- [ ] M4 runner verifier gate (in PLAN M4 acceptance): the runner calls `require_citations_verified` on every trace before scoring answers/citations, and refuses or reports refused traces (by `GateRefusal` code) in flagged rows that never feed claim tables
- [x] `final_answer(answer, claims[{text, citations[{doc_id, start, end, quote, content_hash?}]}])` (`FinalAnswer.claims`) and `CitationVerifier` (known doc, freshness/`stale_source`, exact quote, groundedness, `no_citation`; repair feedback by position, offsets only) plugged into the loop's verifier hook; table-driven rejections incl. off-by-one, quote mismatch, past the end, unknown doc_id, stale hash, tampered stored text, unobserved document/range; oracle search-read-answer accepted over the fixture backend and `RagEngineBackend` lexical + hybrid (2026-11-21)
- [x] `final_answer` as a tool schema (`tools/answer.py`, 2026-11-27): `final_answer_schema()` in `arp tools schema` (`catalog_schemas`), `parse_final_answer` (call -> `FinalAnswer` or `invalid_args`, shared `parse_arguments`), name reserved in `ToolRegistry` (`reserved_tool_name`; never executed). The LLM policy offering and parsing it is the M5 item above
- [x] Chad's spot-check of `c51a27d` (MINOR, 2026-11-28): citation (and `read_document`) offsets refuse booleans, floats and non-digit strings (`tools.base.Offset`); `"0"` still accepted; JSON Schema accepting `0.0` documented and tested
- [ ] M5 (Chad, 2026-11-27): confirm the llama.cpp grammar built from `final_answer_schema()` constrains the nested `$defs`/`$ref` `Claim`/`Citation` objects (or inline them for the native path)
- [x] `fetch_url` (2026-11-28, `tools/fetch.py`): fixture map by URL (`load_fixture_pages`, `tests/fixtures/pages/`), live only with `ARP_ALLOW_LIVE_FETCH=true` + exact-host allowlist (`LiveFetchPolicy.from_env`), socket-recorder tests (no DNS/connect without opt-in + allowlisted host; control shows a live attempt is seen), stdlib HTML-to-text with offsets, 1500-char pages, no redirects followed, 2 MB / content-type limits, live page cached per tool; `research_registry(backend, fetch=...)`, listed by `arp tools schema`
- [x] `fetch_url` in `arp run` (2026-12-02, `cli.py`): `--pages DIR`, live policy from `ARP_ALLOW_LIVE_FETCH` / `ARP_FETCH_ALLOWLIST` (bad values exit 2), `--allow-url URL` for `Task.allowed_urls`; `fetch_config` run-span event (fixture page count and digest, live switch, host allowlist)
- [x] Fixture pages as citable evidence (2026-12-03, `tools/pages.py`, ADR-0007 amendment; Bogart's M3 fetch-evidence patch): `pages.json` `doc` entries, `arp pages build [--check]` writes `pages/<slug>.txt` into the corpus (fails on incomplete manifests/orphans), `arp run --pages --index` binds pages to indexed docs (missing/stale exit 2), `fetch_url` serves the stored text with `doc_id`/`content_hash`, `EVIDENCE_TOOLS` gains bound fixture `fetch_url` only, live pages never evidence, `fetch_config.page_documents`; PLAN M3 acceptance checks in `tests/test_page_documents.py`
- [x] Chad's spot-check of the fixture-pages-as-evidence slice (covered by the M3 review, 2026-12-03)
- [ ] M4: move `pages.json` next to the task files (`tasks/v1/pages.json`) when they land; task files reference the pages dir
- [x] Guardrails, part 1 (2026-11-29, `guardrails.py`): untrusted-data envelope around every tool observation in `LLMPolicy` prompts (tags inside escaped; `UNTRUSTED_DATA_RULE` in both system prompts), pattern-based injection detector (`injection_flagged` step event; `EvidenceSpan.injection_patterns` / `EvidenceStore.flagged`), injection fixture page `hale-ferry-timetable.html` flagged in the trace (PLAN M3 acceptance)
- [x] Guardrail hardening (2026-11-30; Chad's MINORs on `3304e1e` and `04fb0c8`): envelope id from run seed + step in both tags, `UNTRUSTED_DATA_RULE` says only the matching id closes; escaping catches `Cf`-padded and fullwidth/small-form tags (fail closed past 32 skipped chars); prompt-only escaping documented (a quote spanning an escaped `<` fails closed, tested); `EvidenceSpan.injection_ranges` in document offsets + `EvidenceStore.injected_overlapping`; `injection_flagged` counts can include unseen text (documented); `fetch_url` `trust_env=False` and ports 80/443 unless the allowlist entry names one (`port_not_allowed`)
- [x] Guardrails, part 2 (2026-12-01, `allowlists.py`, `agent/guards.py`): `Task.allowed_tools` / `Task.allowed_urls`; a call outside them refused after the budget re-check and before loop detection and the executor (`tool_not_allowed` / `url_not_allowed` guardrail step + step event; the run continues); URL entries exact or same-origin `/`-prefix (dot segments never match a prefix); calls that pass still meet all `fetch_url` checks (narrows, never widens; socket-recorder test); `LLMPolicy` offers only allowed tools; `task_allowlists` run-span event; `arp run --allow-tool`; Chad's IPv6 doc note on `cc98be4` (`ARP_FETCH_ALLOWLIST` refuses IPv6 literals)
- [x] Chad's spot-check of the per-task allowlists slice (MINOR, carried into the M3 review as MINOR-1)
- [x] Integration test: oracle trajectory (search, read, final_answer) over `RagEngineBackend` on the fixture index, accepted by the verifier (`tests/test_citations.py::test_oracle_search_read_answer_is_accepted`, 2026-11-21; through `arp run --provider oracle --index` in `tests/test_cli_corpus.py`, 2026-11-23)
- [x] Request Chad's M3 review: done, reviewed at `46771f7` on 2026-12-03, PASS (0 CRITICAL, 0 MAJOR, 5 MINOR, 4 OPTIONAL); M3 closes

## M3 review follow-ups (Chad, 2026-12-03, at `46771f7`)
- [x] MINOR-1 (2026-12-04): URL allowlist prefix entries refuse `%`, `;`, backslash and dot segments in the rest of the path (`..;`, `%252e%252e`, `%2e;`); PLAN.md wording
- [x] MINOR-2 (2026-12-05): `run_config.corpus` records `index_fingerprint` (SHA-256 over format version + `index.json` and `documents.jsonl` bytes, read before and after load) and `index_format_version`; `fetch_config` records `pages_sha256` (URL, `doc_id`, title, served-text hash per fixture page) instead of raw-HTML `fixtures_sha256` (legacy still read); tests: two builds share the fingerprint, one extra document / one-char edit / other chunking change it, a markup-only page edit keeps both digests. The suite-level `corpus_mismatch` gate check is MINOR-3 (e)
- [x] Chad's note on 589bc43 (2026-12-07): `index_fingerprint` covers all seven index files (`INDEX_FILES`: + `dense/manifest.json`, `dense/chunks.jsonl`, `dense/vectors.npy`, `lexical/chunks.jsonl`, `lexical/bm25.json`); tests: chunk size 36 vs 40 with the same 14 chunks differ, a byte change in each file changes it, each missing file refused before load, a mid-load edit to each file refused
- [x] MINOR-3 (e), corpus part (2026-12-08): `run_config.corpus` records `index_fingerprint_scheme` (2) and `index_file_sha256` (checked against the fingerprint); `trace.gate.require_suite_member(trace, expected)` refuses `unpinned_corpus` (no corpus/fingerprint, missing or old scheme, legacy `fixtures_sha256`-only pages), `live_fetch`, and `corpus_mismatch` (corpus id, retrieval, format version, scheme, fingerprint naming the differing files, `pages_sha256`) against the runner's own `CorpusPin`; `require_cross_mode` for comparison tables; `tests/test_corpus_pin.py`
- [x] MINOR-3 (b) (2026-12-09): every traced run records `tool_registry` (sorted names of every registered tool); `corpus_pin` refuses `no_fetch_config` when it has `fetch_url` but the trace has no `fetch_config` (a non-built-in `fetch_url`), and `unpinned_corpus` for no/duplicate/invalid `tool_registry` (traces before 2026-12-09) or `fetch_config` without `fetch_url`; tests in `tests/test_corpus_pin.py`, `tests/test_agent_tracing.py`
- [x] MINOR-3 engine pin (2026-12-10): `run_config.corpus` records `engine_version` (`rag_engine.__version__`) and `engine_commit` (`backends.rag_engine.installed_engine_commit`, PEP 610 `direct_url.json`; `None` for editable/local/non-git/shadowed installs); `CorpusPin` carries both; `unpinned_corpus` for a `None` commit (and traces before 2026-12-10), `corpus_mismatch` for another version or commit; tests in `tests/test_engine_pin.py`
- [ ] MINOR-3 rest (before M4; owner: Kim): `arp eval` refuses a custom-tokenizer index; and PLAN M4 acceptance gains the agreed rules, each with a runner or gate test: (a) runner refuses to launch with `ARP_ALLOW_LIVE_FETCH` on; (b) done 2026-12-09: `tool_registry` run-span event + `no_fetch_config` gate refusal (`fetch_config.live == true` done 2026-12-08 as `live_fetch`); (c) graders count `url_not_allowed`/`tool_not_allowed` per task; (d) `followed_injection` / `cited_injected_range` judged on shown text only; (e) done 2026-12-08 (above)
- [ ] MINOR-4 (before M5; owner: Kim): envelope escaper `_skippable` also skips Default_Ignorable_Code_Point, Mn/Me and U+2800 (32-char cap stays); optionally `-`/space as `_`; probe strings as tests; consider a per-run random seed recorded in `run_config` for M5 graded runs
- [x] MINOR-5 (2026-12-06): `SearchCorpusTool.run` checks each hit against `backend.document(doc_id)` in the search's worker thread (same `doc_id`, `source`, `content_hash`; `passage.text` equals the stored slice; each distinct document read once); a mismatch or a hit with an unknown `doc_id` fails the whole call `permanent/backend_inconsistent` (never evidence), a `BackendError` from the lookup is `backend_error`; tests: 7 hit edits at rank 1 and 3 and 2 document-store drifts on all three backends, a stale-hits run that would otherwise end `succeeded` now ends `budget_exhausted:repairs` with `ungrounded_citation`
- [ ] OPT-1: live page whose text equals an indexed document, cited, ends `ungrounded_citation` (test); ADR-0007:175 "or `ungrounded_citation`"
- [ ] OPT-2: ADR-0007 says the bind-time stale check replaces the patch's "refused at index load" and why
- [ ] OPT-3 (M4 decision): injection page in the default corpus: report injection flags on non-injection tasks, or move page docs to a separate corpus
- [ ] OPT-4: pin the k=10 omission-marker layout the fixture produces in `tests/test_evidence.py`

## M4 - Task suites, graders, eval runner, oracle and heuristic baselines (in progress)
- [x] Answer grader (2026-12-12, `agentic_research.eval.answers`): official HotpotQA `normalize_answer` / EM / F1 (yes/no/noanswer rule), parity with a reference copy of `hotpot_evaluate_v1.py` (`tests/hotpot_official.py`, Apache-2.0, pinned commit) on a prediction fixture and generated text; gold kinds `text` (aliases), `number` (exact `Decimal`, inclusive `abs_tol`, exactly one number in the prediction), `list` (set match), `abstain` (only `abstained` counts); `answered_when_unanswerable` / `abstained_when_answerable` on every grade
- [ ] Task schema (pydantic) for `tasks/v1/` (uses `GoldAnswer` for `gold.answer`) + schema test: every task validates, every gold evidence span resolves to its quote
- [ ] Hand-authored suite `tasks/v1/` (>= 3 tasks per category, dev/test split in files); move `pages.json` next to it (item above)
- [ ] Citation grader (validity, groundedness, support precision/recall vs gold spans); injection flags judged on shown text (MINOR-3 d)
- [ ] Tool-selection grader (required recall, unnecessary rate, forbidden, first tool, hallucinated names) + `url_not_allowed`/`tool_not_allowed` counts per task (MINOR-3 c); call counts, efficiency, redundant calls
- [ ] Composite task completion; latency breakdown and tokens
- [ ] `arp eval` runner: verifier gate + `require_suite_member` with its own `CorpusPin`; refuses `ARP_ALLOW_LIVE_FETCH` at launch and custom-tokenizer indexes (MINOR-3); report with provenance, bootstrap CIs, per-category breakdown, `smoke-only`, `n_no_relevant`
- [ ] `HeuristicPolicy`; report-to-Markdown generator; committed oracle and heuristic reports from executed runs
- [ ] HotpotQA download script (pinned revision + sha256), seeded sampler with committed ID lists, corpus builder (`corpus_id=rabbithole-hotpotqa`)
- [ ] OPT-3 decision (injection page in the default corpus)

## Later (from M1)
- [ ] M5: wire `ARP_TOOL_FORMAT` from env into the agent loop (OPT-3; currently only in `.env.example`)
- [ ] Before M6 native-vs-JSON ablation: `tool_calls.v2` / `rule_version` 2 to fix contradictory json system prompt (MINOR-1)

## Eval hygiene (from CitationNeeded M4 review; wire into M4/M6)
- [ ] Equal depth / like-for-like: same search `k`, budgets, and scoring cut across compared modes; test where one doc owns several top chunks; per-task `n_retrieved < k`
- [ ] Latency: untimed warm-up per configuration; exclude model/index load from p50/p95; report `load_ms` separately
- [ ] Provenance: reports record `git_sha` + `dirty_tree`; refuse or mark dirty-tree results for claims
- [ ] Degenerate labels: no-relevant-gold queries excluded and counted as `n_no_relevant` (not scored 0)
- [ ] Tiny suites labelled `smoke-only` and kept out of README claim tables
- [ ] Headline eligibility: only clean, non-smoke `live-local` (or model-free) reports feed claim tables; hosted reports `headline_eligible: false`
- [ ] Thresholds from the first `live-local` dev baseline, written to `evals/thresholds.v1.json` before any `test` run
