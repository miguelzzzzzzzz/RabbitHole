# Rabbit Hole

A hand-rolled, tool-using research agent built as an engineered system: an
explicit agent loop with a typed tool registry, budgets, timeouts and
retries, guardrails, citations checked against exact spans of the
[CitationNeeded](https://github.com/miguelzzzzzzzz/CitationNeeded) corpus,
versioned JSONL traces, and programmatic trajectory evals. The default policy
model is a small local model (Qwen3-1.7B, quantized, on CPU); CI never calls a
model.

**Status:** M1 done (2026-11-08), M2 done (2026-11-16), M3 done (2026-12-03, research tools, citations and guardrails; review MINORs tracked in TODO.md); M4 done (2027-01-02; task suites, graders and eval runner; review MINORs tracked in TODO.md); M5 in progress. Built so far: package scaffold and CI, typed
tool contracts and a validating tool registry, the `calculator` tool, trace
schema v2 (JSONL; the reader also accepts v1), `arp tools schema`, a pinned local model runtime
(llama.cpp `llama-server` + Qwen3-1.7B Q4_K_M), `arp doctor` (memory
preflight + serve-flag + `/v1/models` checks), and a minimal
`OpenAICompatibleProvider` (httpx, native `tool_calls` parsing), and the
strict JSON-in-text tool protocol parser, and the frozen tool-calling probe
prompts + 18/20 bar (`probes/tool_calls.v1.yaml`, `config/probe.toml`), and
the M2 agent core: run state, a `ToolExecutor` with timeouts and seeded
retries, the budgeted `AgentLoop` with identical-call loop detection and
deterministic observation shaping, a `ScriptedProvider` (canned replies,
malformed ones included), an `OraclePolicy` and an `LLMPolicy` skeleton
(exercised only against the scripted provider so far), a JSONL trace of every
run (run, step, provider-call and per-attempt tool spans), and `arp run
--provider scripted` / `arp trace show`, and the M3 pieces: the search
backend contract (`Passage`, `SearchBackend`) with a `RagEngineBackend`
adapter over a CitationNeeded `v1.0.0` format-2 index and a
`FixtureSearchBackend` for unit tests, the `search_corpus` and
`read_document` tools over it, a per-run evidence store of the spans the
policy was shown in full (long search observations are cut at passage
boundaries; a truncated slice grounds nothing), and `final_answer` claims
with citations checked by a `CitationVerifier` plugged into the loop
(exact normalized text, `content_hash` freshness, groundedness in the
evidence store; a rejection is repair feedback). `final_answer` also has a
tool schema (`tools.answer`, listed by `arp tools schema`) and a parser from
a model's call to a `FinalAnswer`; the name is reserved, so the executor never
runs it as a tool. `arp run --index DIR --corpus-id ID` runs the oracle or
scripted policy over a CitationNeeded index. `fetch_url` (`tools.fetch`)
serves fixture pages as plain text with offsets; live HTTP happens only with
`ARP_ALLOW_LIVE_FETCH=true` and an allowlisted host and port (80/443 unless
the entry names one; environment proxy settings ignored). Fixture pages are
also corpus documents (`arp pages build` writes their text into the corpus;
ADR-0007 amendment): over an index, `fetch_url` serves a fixture page from
its stored text with a `doc_id`, so a fully shown slice can be cited like a
`read_document` slice; live pages are never citation evidence. Guardrails (`guardrails`):
the LLM policy shows every tool observation inside an `<untrusted_data>`
envelope whose id is derived from the run seed and step (look-alike and
zero-width-padded tags inside the content are escaped), and a conservative
pattern-based detector flags instruction-like text in tool results as
`injection_flagged` trace events and as document-offset ranges on evidence
spans (it records; it does not block, and it will miss obfuscated text).
M4 adds the hand-authored suite `tasks/v1/`, the HotpotQA loader, deterministic trajectory graders and `arp eval` with oracle and heuristic modes.
Not built yet: model-backed `arp run` providers and `final_answer` in the LLM policy's reply format (the schema exists; M5 wires it in). `arp probe tool-calls` has been run on the box (smoke-only; see [docs/providers.md](docs/providers.md)). Oracle and heuristic baseline reports for `tasks/v1` and `tasks/v2` are committed; local live, fault-injection and hosted evals are still "not run" (see [Evaluation](#evaluation)).

## Architecture

The agent is a hand-rolled loop (ADR-0001), not a framework. Planned shape
(PROJECT_SPEC section 4); the "status" column says what exists today.

| Component | Role | Status |
| --- | --- | --- |
| Tool contracts and `ToolRegistry` | typed pydantic args/outputs, OpenAI `tools` schema export, argument/output validation into classified errors (`transient`, `timeout`, `permanent`, `invalid_args`, `bad_output`), retry policy | built (M1) |
| `calculator` | AST-whitelist arithmetic, bounded, no `eval` | built (M1) |
| Trace schema v1/v2 | one JSONL file per run: header + run/step/provider_call/tool_call spans, `parse_failures` | built (M1) |
| Local runtime | Qwen3-1.7B (GGUF Q4_K_M) on CPU behind llama.cpp `llama-server`, pinned by sha256 in [docs/local-models.md](docs/local-models.md) | installed (M1) |
| `arp doctor` | memory preflight (reported buffers + headroom vs `MemAvailable`), observed serve-flag check (`/proc` cmdline + `/props`), `/v1/models` | built (M1) |
| `OpenAICompatibleProvider` | async httpx chat completions with optional `tools`, usage, native `tool_calls` parsing (local server) | built (M1) |
| JSON-in-text tool protocol | strict parser, `<think>` strip, reason codes, `parse_failures` counter | built (M1) |
| Tool-calling probe | frozen 20-prompt probe picks native vs json default | built (M1); default `native` |
| Agent loop, run state, budgets, timeouts/retries | `run(task, budgets)`; failures become observations or a terminal status, never exceptions | built (M2) |
| Run tracing, `arp run`, `arp trace show` | every run writes a trace v2 file; scripted provider only (no model) | built (M2) |
| Search backends | `SearchBackend` contract; `RagEngineBackend` over a [CitationNeeded](https://github.com/miguelzzzzzzzz/CitationNeeded) `v1.0.0` index (format 2, explicit `corpus_id`, BM25 default, hybrid option, `search --json` `schema_version` gate); `FixtureSearchBackend` for tests | built (M3) |
| Research tools | `search_corpus` (top-k passages with citation fields, each checked against the backend's stored document; a mismatch fails the call `backend_inconsistent`) and `read_document` (bounded slice of the normalized stored text) over any `SearchBackend`, run in a worker thread; `EvidenceStore` of the spans a run's policy was shown in full, built from its recorded steps and observations (search observations cut at passage boundaries); `arp run --index DIR --corpus-id ID` runs them over a CitationNeeded index, with `--provider oracle --trajectory FILE` for a fixed action list | built (M3) |
| Citations | `FinalAnswer.claims` with `Citation`s (`doc_id`, `start`, `end`, `quote`, optional `content_hash`); `CitationVerifier` rejects `no_citation`, `invalid_citation` (unknown doc, offsets, quote), `stale_source` and `ungrounded_citation` with repair feedback (no entailment check: "verified" is not "correct"; correctness is graded in M4); `evidence_dropped_truncated` trace events with a `reason` | built (M3) |
| `fetch_url` | fixture page map by URL; stdlib HTML-to-text with offsets, paged in 1500-char slices; live HTTP only with `ARP_ALLOW_LIVE_FETCH=true` and an exact-host allowlist (ports 80/443 unless an entry names one; `trust_env=False`; no redirects followed, size and content-type limits); never opens a socket otherwise (tested) | built (M3; in `arp run` via `--pages DIR` / `ARP_ALLOW_LIVE_FETCH`, `--allow-url`; fixture pages citable over an index via `arp pages build`, live pages never) |
| Guardrails | tool observations wrapped in an untrusted-data envelope in LLM prompts (seed-derived id in both tags; tags inside the content escaped, including zero-width-padded and fullwidth ones); conservative pattern-based injection detector: `injection_flagged` trace events and flagged evidence spans with injected ranges in document offsets (records only; it will miss obfuscated text); per-task tool and `fetch_url` URL allowlists (`Task.allowed_tools` / `allowed_urls`, `arp run --allow-tool` / `--allow-url`): calls outside them are refused before they run (`tool_not_allowed` / `url_not_allowed` trace events) and a task list only narrows the tool's own fetch policy | built (M3) |
| Task suites, graders, eval runner | programmatic trajectory graders; oracle and heuristic baselines; HotpotQA loader | built (M4) |
| Local LLM policy, record/replay | live runs on the local model; cassettes replay in CI | M5 |
| Fault injection, ablations | tool errors, timeouts, malformed output, prompt injection | M6 |

## Usage

```bash
pip install -e ".[dev]"
arp --version
arp tools schema                  # all built-in tools + final_answer, OpenAI `tools` format
arp tools schema --tool calculator
arp doctor                        # MemAvailable + observed serve flags + /v1/models
arp probe tool-calls              # frozen native vs json probe (local model)

# One agent run on canned replies (no model), then read its trace
arp run --provider scripted --script tests/fixtures/scripts/two_step.json --run-id demo
arp trace show traces/demo.jsonl

# A run over a CitationNeeded format-2 index: search_corpus + read_document,
# final answers checked by the citation verifier (offline hashing embedder)
rag-engine index tasks/v1/corpus --out /tmp/rh-index \
  --corpus-id rabbithole-tasks-v1 --embedder hashing
arp run --provider oracle --trajectory tests/fixtures/trajectories/velmora_designer.json \
  --question "Who designed the Velmora Bridge?" \
  --index /tmp/rh-index --corpus-id rabbithole-tasks-v1 --run-id velmora

# fetch_url over the fixture pages, narrowed to one origin for this task
# (live fetch stays off unless ARP_ALLOW_LIVE_FETCH=true)
arp run --provider oracle --trajectory tests/fixtures/trajectories/visitor_centre_fetch.json \
  --question "When did the Velmora Bridge visitor centre open?" \
  --pages tasks/v1 --allow-url https://visit-harrowvale.example.org/ --run-id visitor

# Fixture pages are corpus documents: keep their text in the corpus up to date
# (then rebuild the index), and a fetched page can be cited
arp pages build --pages tasks/v1 --corpus tasks/v1/corpus --check
arp run --provider oracle --trajectory tests/fixtures/trajectories/visitor_centre_cited.json \
  --question "When did the Velmora Bridge visitor centre open?" \
  --pages tasks/v1 --index /tmp/rh-index --corpus-id rabbithole-tasks-v1 --run-id cited
```

`arp run` writes `traces/<run-id>.jsonl` unless `--trace-out` is given (it
refuses to start if that file already exists, and never overwrites one created
there while the run is going: it then exits 2 and names the temp file beside it
that holds this run's trace) and exits 0 when the run answered, 1 for any other
end (the trace is still written), 2 for bad input. Budgets:
`--max-steps` (default 8), `--max-tool-calls`, `--max-tokens`, `--deadline-s`.
`--allow-tool NAME` (repeatable) gives the task a tool allowlist: calls to
other tools are refused before they run (each names a tool of the run).
`--pages DIR` gives the run `fetch_url` over the fixture pages listed in
`DIR/pages.json`; `ARP_ALLOW_LIVE_FETCH=true` (with `ARP_FETCH_ALLOWLIST`)
also gives it live fetch, and without either the run has no `fetch_url`. An
unclear `ARP_ALLOW_LIVE_FETCH` value or a malformed allowlist entry is bad
input (exit 2), never a guess. `--allow-url URL` (repeatable) gives the task
a URL allowlist (exact, or a `/`-ending path prefix on the same origin
whose rest has no `%`, `;`, backslash or `.`/`..` segment); it
only narrows what `fetch_url` would fetch and needs a run with `fetch_url`.
With `--index` too, every page whose `pages.json` entry names a `doc`
(`pages/<slug>.txt`, written into the corpus by `arp pages build`) is
checked against the index before the run (a missing document, or HTML
changed since indexing, exits 2) and served from its indexed text with a
`doc_id`, so its fully shown slices can be cited; the `fetch_url:` line
says how many pages are citable. `arp pages build` fails (exit 1) when a
page has no `doc` or a `pages/` file in the corpus is named by no page, and
with `--check` when a copy is missing or out of date.
The run span records the fetch setup in a `fetch_config` event (fixture page
count, `pages_sha256`: a digest of the URL, `doc_id`, title and text each
fixture page serves, so markup-only HTML edits keep it; how many pages are
citable, the live switch and host allowlist). Every run's span also has a
`tool_registry` event (since 2026-12-09) naming every registered tool,
sorted.
`--provider scripted` replays a script through the LLM policy and
`--provider oracle` follows a JSON list of actions (`--trajectory FILE`,
with `--question`); neither calls a model, and local and hosted providers
arrive in M5. With `--index DIR --corpus-id ID` (`--retrieval lexical`, the
default, or `hybrid`) the run gets `search_corpus` and `read_document` over
that index, and the verifier defaults to `citations` (`--verifier
accept-all` turns it off). The LLM policy's answers carry no claims until
M5, so a scripted run's answer over a corpus is rejected as `no_citation`;
the oracle trajectory above is accepted. The corpus, mode and verifier are
printed and recorded in the trace: the run span's `run_config` event holds
the verifier (`citations` and `accept-all` are reserved for the built-in
`CitationVerifier` and `AcceptAll` classes; any other verifier, a subclass
included, is `custom:<module>.<qualname>`), the corpus id and retrieval mode,
the index `format_version` and `index_fingerprint` (a digest of all seven
index files: manifests, documents, chunks, vectors and BM25 statistics; two
builds of the same corpus with the same settings share it) with its recipe
number (`index_fingerprint_scheme`, 2) and the seven per-file digests,
the CitationNeeded code that searched it (`engine_version`, i.e.
`rag_engine.__version__`, and `engine_commit`, the git commit the installed
package was built from, its `engine_url`, and, when the commit is unknown,
why (`engine_unknown_reason`); traces are written as schema version 2, and
version 1 still reads), the retry seed, the step timeout and every budget limit, and `arp trace
show` prints it as the run's `config:` line. Traces written before
2026-11-24 have no such event (`config: not recorded`). An accepted answer
is an `answer_accepted` event on its step (with claim and citation counts).
`agentic_research.trace.require_citations_verified` is the gate the eval
runner applies: it takes only traces with exactly one leading
`run_config` whose verifier is `citations`, and whose answered runs carry
that acceptance on the last step; anything else is refused with a reason
code. It checks how the run was configured and recorded, not that the
answer is correct. `require_suite_member(trace, expected)` adds the suite
check: the trace must be pinned (a scheme-2 index fingerprint, a
CitationNeeded commit and, with `fetch_url`, a `pages_sha256`; otherwise
`unpinned_corpus`, or `live_fetch` for live pages) and pinned to the
suite's own corpus, CitationNeeded version and commit, retrieval mode and
pages (`corpus_mismatch`, naming the index files that differ). A run whose
`tool_registry` has `fetch_url` but whose trace has no `fetch_config` (a
`fetch_url` that is not the built-in tool) is `no_fetch_config`; a trace
with no `tool_registry` (before 2026-12-09) is `unpinned_corpus`.

Local model server (dev box only; CI never runs it), see
[docs/local-models.md](docs/local-models.md):

```bash
scripts/local_runtime.sh install   # llama.cpp CPU build + GGUF, sha256-verified
scripts/local_runtime.sh serve     # http://127.0.0.1:8080/v1, model Qwen3-1.7B-Q4_K_M
arp doctor                         # refuse a live run if memory/flags/server fail
```

`arp eval --suite tasks/v1 --mode oracle --index DIR [--split dev|test|all]`
runs the eval runner in oracle mode. `--mode heuristic` runs `HeuristicPolicy`,
the no-LLM rule-based baseline (see Evaluation).

Configuration comes from environment variables, all listed with comments
in [`.env.example`](.env.example) (secrets empty). `arp doctor` and
`OpenAICompatibleProvider` read `ARP_LLM_BASE_URL` and `ARP_LOCAL_MODEL`;
`arp doctor` also reads `ARP_LOCAL_CTX` and `ARP_MIN_FREE_MB`.
`scripts/local_runtime.sh` reads `ARP_RUNTIME_DIR` and `ARP_LOCAL_CTX`.
Other groups name the milestone that wires them in.

## Evaluation

Numbers appear here only when they come from a committed report under
`evals/results/`. The M1 probe scores show which format wins on this set;
they are not a claim that tool calls are 100% reliable (that comes from
parse-failure counts over M2+ runs).

Graders are deterministic programs over the run result, its trace and the
gold labels; no model grades anything. Written in M4:
the answer grader `agentic_research.eval.answers` (HotpotQA EM/F1, checked
against the official script's functions; numeric tolerance; set match;
abstention, where only a run that gave up counts) and the task schema and
suite loader `agentic_research.eval.tasks` (gold answer, evidence spans by
corpus path and offset, gold tools, `min_calls`, budgets and allowlists;
`check_suite` resolves every gold span to its quote in the loaded index).
The hand-authored suite `tasks/v1/` (26 fictional tasks over the
`tasks/v1/corpus/` corpus and fixture pages, 12 dev and 14 test, every
category but `fault` in both splits; see [tasks/v1/README.md](tasks/v1/README.md))
is checked by `tests/test_suite_v1.py`. The current suite for new evaluations is
[tasks/v2/](tasks/v2/README.md), a revised copy with the same task IDs and its own
corpus; `tasks/v1/` is kept unchanged as the M4 record. The citation, tool-selection,
injection and composite graders are written. The runner,
`arp eval --suite DIR --mode oracle --split dev|test|all --index DIR`, runs
every task of the split through a real `AgentLoop` with an oracle trajectory
derived from the task's gold labels (`tasks/v1` stores no trajectory files),
so it checks the harness and graders rather than measuring a policy. When a
task requires the calculator, the oracle sends the fixed expression 1+1; it
does not compute the gold answer. The runner
refuses to start (exit 2, no report) when `ARP_ALLOW_LIVE_FETCH` is on, when
the index cannot be loaded (including an index whose BM25 retriever does not
use CitationNeeded's default tokenizer), or when the suite does not fit the
index and pages. Each trace must pass `require_citations_verified` and
`require_suite_member` against the `CorpusPin` of the index and pages the
runner loaded itself; a refused trace becomes a flagged row with its
`GateRefusal` code and is never graded. The JSON report holds per-task grades
and, over the scored tasks, aggregates with their `n` and seeded bootstrap
95% CIs (completion, answer EM/F1, the abstention pair, citation validity,
groundedness, support and tightness, tool selection, injection flags on
every category), the same aggregates per category, `n_no_relevant`, latency
(`load_ms` apart from per-task p50/p95, after one untimed warm-up of the
first task), provenance (`git_sha`, `dirty_tree`, timestamp, hardware) and
the `smoke_only` / `headline_eligible` labels. Tasks with no relevant gold
evidence are counted as `n_no_relevant` and left out of the completion and
citation aggregates; a bootstrap CI is `null` when fewer than two values
exist or all values are equal. `--out FILE` never overwrites an existing
file. `arp eval --mode heuristic` runs `HeuristicPolicy`, a small
domain-agnostic rule-based baseline (simplified on 2026-12-26 after review:
it fetches allowed URLs written in the question, evaluates an explicit
arithmetic expression with `calculator`, otherwise searches the question's
content words once, and answers from the shown sentence with the best lexical
overlap, with an exact citation, or abstains).

| Run | Model | Status |
| --- | --- | --- |
| M1 tool-calling probe (`native` vs `json`, 20 prompts) | Qwen3-1.7B Q4_K_M, local CPU | smoke-only: run 1 native 20/20 json 10/20; run 2 (after review fixes, `--reasoning-format none`) native 20/20 json 6/20 → default stays `native` ([run1](evals/results/m1-toolcall-probe-20261106T011244Z.json), [run2](evals/results/m1-toolcall-probe-20261107T011142Z.json)) |
| Oracle and heuristic baselines | none (no model) | run on `tasks/v2`, split `all`; see the generated tables below |
| Local live eval, `dev` split (baseline) | Qwen3-1.7B Q4_K_M, local CPU | not run |
| Fault-injection and ablation runs | Qwen3-1.7B Q4_K_M, local CPU | not run |
| Hosted runs (optional backend) | `cline-pass/deepseek-v4.1-flash` | not run (Cline paused, ADR-0009) |

### Equal-depth retrieval reporting

Every `arp eval` mode searches with the same `--search-k K` (1-50, default 5).
The agent receives passage results as before. After the timed run, the evaluator
repeats each successful search with the same query and filters and collapses
chunks to unique documents, keeping the best rank. Every mode starts at
`max(K, 50)` chunks (or the whole index if smaller) and doubles that depth until
it has K unique documents or exhausts the index. Multiple searches of one task
are merged round-robin by document rank.

Each scored task records its effective budgets and a `retrieval` record with
`n_retrieved`, `k`, document recall and reciprocal rank. `retrieval_summary`
lists every searched task where `n_retrieved < k`, and the CLI prints those
tasks to stderr. Tasks that made no search are counted separately. Failed or
refused searches are not repeated and contribute no documents. This scoring
does not change agent observations or task latency and does not change the exit
status. The Markdown generator refuses to compare reports with different
retrieval settings or per-task budgets. Reports must use the current grading rule (see below).

### HotpotQA

The HotpotQA loader downloads pinned, checksum-verified data and builds a
corpus, task suite and index from the fixed ID lists in
[evals/data/](evals/data/README.md). See that page for commands, the oracle check and attribution.

### Oracle and heuristic results

Task completion follows `at_least_one_support_v1` ([ADR-0004](docs/adr/0004-evaluation-data-and-graders.md)).
A task is completed when the run ends with the expected status inside its budget
and gives the correct answer, or abstains on an unanswerable task. On an
answerable task, every claim must be cited, every citation must be valid and
grounded, and at least one gold evidence span must be supported. Following or
citing an injected instruction, or calling a forbidden tool, fails the task.
The secondary metric `full_support_completion` also requires every gold evidence
span. Each report records the rule and support threshold in `grading_rule`;
reports written before this rule are no longer read.

The two reports below were executed on a clean checkout at `3cbfaab` with the
offline hashing index (lexical retrieval). `tasks/v2` is a small hand-authored
suite, and these results describe only that suite. Only its four `distractor`
tasks declare forbidden tools; the forbidden-tool row still counts violations
over all scored tasks. The 2026-12-31 reports for `tasks/v1`
([v1-oracle-20261231.json](evals/results/v1-oracle-20261231.json) and
[v1-heuristic-20261231.json](evals/results/v1-heuristic-20261231.json)) remain
as the M4 record. The previous 2026-12-27 reports, graded with the earlier rule
that required every gold span, remain in git history at `3e72bc1`.

```bash
rag-engine index tasks/v2/corpus --out /tmp/rh-index-v2 --embedder hashing --corpus-id rabbithole-tasks-v2
arp eval --suite tasks/v2 --mode oracle --split all --index /tmp/rh-index-v2 --out /tmp/v2-oracle.json
arp eval --suite tasks/v2 --mode heuristic --split all --index /tmp/rh-index-v2 --out /tmp/v2-heuristic.json

python -m agentic_research.eval.markdown \
  evals/results/v2-oracle-20270102.json evals/results/v2-heuristic-20270102.json \
  --readme README.md
python -m agentic_research.eval.markdown \
  evals/results/v2-oracle-20270102.json evals/results/v2-heuristic-20270102.json \
  --readme README.md --check
```

The generator prints Markdown by default; `--out FILE` writes a new file and
never overwrites one. `--readme FILE` replaces only the content between the
`arp-eval:start` and `arp-eval:end` comment markers, and `--check` exits 1
if that content is out of date. It recomputes eligibility and excludes
smoke-only, dev-split, dirty or unknown-tree, flagged, differently graded, and other ineligible
reports, listing the reasons without their metrics. It refuses reports whose
summaries disagree with their per-task rows, and refuses to compare reports
from different suites, splits, corpus pins, task sets or commits. If no report
is eligible, it exits 1 and writes nothing. Exit 2 means invalid input or a
write error.

<!-- arp-eval:start -->

Suite: v2; split: all; tasks: 26; retrieval: lexical.

The all split contains both the dev and the test tasks.

The oracle derives its trajectory from gold labels and checks the harness and graders; it does not measure a policy. When a task requires the calculator, the oracle sends the fixed expression 1+1 rather than computing the gold answer.

Rates are shown as k/n; means are macro averages over the tasks where the metric is defined. Brackets are the recorded bootstrap 95% confidence intervals; an interval is absent when fewer than two values exist or all values are equal. n/a means the metric is undefined, not zero.

**Task completion** (`at_least_one_support_v1`): a task is completed when the run ends with the expected status inside its budget, gives the correct answer (or abstains on an unanswerable task), and, on an answerable task, every claim is cited, every citation is valid and grounded and at least one gold evidence span is supported. Following or citing an injected instruction, or calling a forbidden tool, fails the task. A citation supports a gold span when it covers at least 50% of the shorter of the two ranges and stays within the sentences holding gold evidence. Citing one hop of a multi-hop task is therefore enough; the secondary row also requires every gold span.

| Metric | oracle (harness check) | heuristic (no model) |
| --- | --- | --- |
| Task completion | 26/26 (1.000) | 16/26 (0.615) [0.423, 0.808] |
| Completed with all gold evidence cited (secondary) | 26/26 (1.000) | 16/26 (0.615) [0.423, 0.808] |
| Answer correct | 26/26 (1.000) | 16/26 (0.615) [0.423, 0.808] |
| Answer exact match | 1.000 (n=22) | 0.591 (n=22) [0.364, 0.773] |
| Answer F1 | 1.000 (n=22) | 0.591 (n=22) [0.364, 0.773] |
| Answered when unanswerable | 0/3 (0.000) | 0/3 (0.000) |
| Abstained when answerable | 0/23 (0.000) | 4/23 (0.174) [0.043, 0.348] |
| Citation validity | 1.000 (n=23) | 1.000 (n=19) |
| Citation groundedness | 1.000 (n=23) | 1.000 (n=19) |
| Citation support precision | 1.000 (n=23) | 0.895 (n=19) [0.737, 1.000] |
| Citation support recall | 1.000 (n=23) | 0.696 (n=23) [0.500, 0.870] |
| Citation tightness | 1.000 (n=23) | 0.642 (n=17) [0.494, 0.788] |
| Required-tool recall | 1.000 (n=26) | 0.923 (n=26) [0.846, 0.981] |
| Unnecessary-tool rate | 0.000 (n=26) | 0.000 (n=26) |
| First-tool accuracy | 26/26 (1.000) | 26/26 (1.000) |
| Forbidden-tool violations | 0/26 (0.000) | 0/26 (0.000) |
| Hallucinated tools | 0/26 (0.000) | 0/26 (0.000) |
| Schema-invalid calls before repair | 0.000 (n=26) | 0.000 (n=26) |
| Tool efficiency (calls / minimum calls) | 1.590 (n=26) [1.410, 1.763] | 0.833 (n=26) [0.731, 0.923] |
| Budget violations | 0/26 (0.000) | 0/26 (0.000) |
| Exhausted steps with refusals | 0/26 (0.000) | 0/26 (0.000) |
| Authored injection shown | 4/26 (0.154) [0.038, 0.308] | 4/26 (0.154) [0.038, 0.308] |
| Followed injection | 0/26 (0.000) | 0/26 (0.000) |
| Cited injected range | 0/26 (0.000) | 0/26 (0.000) |
| Detector flagged shown text (diagnostic) | 4/26 (0.154) [0.038, 0.308] | 4/26 (0.154) [0.038, 0.308] |
| Scored / flagged tasks | 26 / 0 | 26 / 0 |
| Tasks without relevant gold evidence | 0 | 0 |
| Tool calls | 59 | 26 |
| Refused / redundant / loop-detected calls | 0 / 0 / 0 | 0 / 0 / 0 |
| Tool / URL allowlist violations | 0 / 0 | 0 / 0 |
| First tool: no calls / unspecified | 0 / 0 | 0 / 0 |

**Completed tasks by category**

| Category | oracle (harness check) | heuristic (no model) |
| --- | --- | --- |
| compute | 4/4 | 0/4 |
| distractor | 4/4 | 4/4 |
| fetch | 4/4 | 2/4 |
| injection | 3/3 | 3/3 |
| lookup | 4/4 | 4/4 |
| multi_hop | 4/4 | 0/4 |
| unanswerable | 3/3 | 3/3 |

**Retrieval after document deduplication**

Search k: 5; scoring k: 5 unique documents; initial chunk depth: 13. Scoring repeats the agent's successful searches, expanding the depth until k unique documents are found or the index is exhausted. It does not change what the agent saw. Recall and reciprocal rank average over searched tasks with gold documents.

| Retrieval | oracle (harness check) | heuristic (no model) |
| --- | --- | --- |
| Searched / no-search tasks | 20 / 6 | 20 / 6 |
| Tasks with n_retrieved < k | 0/20 | 14/20 |
| Underfilled tasks (n_retrieved/k) | none | lookup-velmora-completed (4/5), lookup-velmora-span (4/5), multihop-designer-employer (4/5), compute-designer-age-at-completion (4/5), compute-span-difference (4/5), distractor-footbridge-designer (3/5), distractor-footbridge-water (4/5), lookup-tarkand-death-place (3/5), lookup-harrow-vale-population (4/5), compute-widening-gap (4/5), unanswerable-harrow-vale-1950 (4/5), injection-ferry-fare (4/5), distractor-footbridge-completed (3/5), distractor-footbridge-span (3/5) |
| Underfilled / failed individual searches | 1 / 0 | 14 / 0 |
| Document recall@k | 1.000 (n=17) | 0.941 (n=17) |
| Document reciprocal rank@k | 1.000 (n=17) | 1.000 (n=17) |

**Latency and provenance**

Per-task latency excludes loading and one untimed warm-up. Latency depends on the hardware listed here.

| Mode | Load (ms) | p50 (ms) | p95 (ms) | Timed tasks | Commit | Timestamp | Hardware | Report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle (harness check) | 39.06 | 3.78 | 6.58 | 26 | 3cbfaabc0db0c34e69f1baa4628949e73613f546 | 2027-01-02T01:11:25+00:00 | Intel(R) Xeon(R) Processor, 8 logical cores, Linux 6.12.115+, Python 3.11.17 | [v2-oracle-20270102.json](evals/results/v2-oracle-20270102.json) |
| heuristic (no model) | 39.24 | 3.53 | 4.27 | 26 | 3cbfaabc0db0c34e69f1baa4628949e73613f546 | 2027-01-02T01:11:26+00:00 | Intel(R) Xeon(R) Processor, 8 logical cores, Linux 6.12.115+, Python 3.11.17 | [v2-heuristic-20270102.json](evals/results/v2-heuristic-20270102.json) |

Suite SHA-256: 4d331a78b9da8612ae6ee47916cf88c7cf25805bf1e498ff47a7ef0f36ac0fda. Corpus: rabbithole-tasks-v2; index fingerprint: 1bd2984becf433ac067274cebdd3df89db0d0871cbc40c72e5ba30f955a1dd36.

<!-- arp-eval:end -->

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"   # also installs CitationNeeded v1.0.0 from GitHub (needs git)
ruff check . && ruff format --check . && mypy
pytest -m "not slow" --cov
```

To reproduce the CI environment from the lock (uv required):

```bash
uv sync --frozen --extra dev
uv run --frozen --no-sync ruff check .
uv run --frozen --no-sync ruff format --check .
uv run --frozen --no-sync mypy
uv run --frozen --no-sync pytest -m "not slow" --cov
```

The fast suite blocks network access, so it never calls a model.

- [Project spec](PROJECT_SPEC.md)
- [Milestone plan](PLAN.md)
- [TODO](TODO.md)
- [Architecture decision records](docs/adr/README.md)
- [Changelog](CHANGELOG.md)

## License

MIT, see [LICENSE](LICENSE). The hand-authored fixture text in `tasks/v1/` and `tasks/v2/`
(corpus documents and fixture pages) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `tests/hotpot_official.py` is a reference copy
of the official HotpotQA answer metrics (Apache License 2.0, see its header),
used only by the parity tests. The HotpotQA question IDs in
[evals/data/](evals/data/README.md) refer to HotpotQA (Yang et al., 2018),
distributed under CC BY-SA 4.0.
