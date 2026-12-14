# ADR-0007: Offline-first tools; tool output is untrusted data; citations must be observed

Status: Accepted (2026-10-30)

## Context
Tests and CI must be offline and deterministic. Research agents that read
external content are exposed to prompt injection. Agents can also fabricate
citations.

## Decision
All default tools are offline: corpus search/read, fixture `fetch_url`, and
calculator. Live HTTP fetch requires `ARP_ALLOW_LIVE_FETCH=true` plus a host
allowlist, and is never used in tests (enforced by a socket-blocking
fixture). No tool has side effects. Tool outputs are wrapped in an
untrusted-data envelope in prompts, and a conservative detector flags
instruction-like content. `final_answer` citations must match the
*normalized* stored source text exactly (sliced from `documents.jsonl` at the
cited offsets), carry a matching `content_hash` (else `stale_source`), and
lie within text observed during this run, otherwise the verifier rejects them.

## Alternatives considered
- **Live web search API by default**: costs money or needs keys, and is
  non-reproducible.
- **Trusting model-provided citations**: citations would be unverifiable.
- **An LLM-based injection classifier**: costs a model call per observation
  and is itself unverified.

## Consequences
Results are reproducible and safe to run anywhere. The pattern-based
injection detector will have misses. Its role is measurement
(`followed_injection` rate on injection tasks) and defense in depth, not a
guarantee. The docs state this limitation.

## Implementation note (2026-11-29)
`agentic_research.guardrails` implements the envelope and the detector. The
envelope is `<untrusted_data step="N">` ... `</untrusted_data>` around every
tool observation the LLM policy sends; it carries only the step index, and
envelope-looking tags inside the content are escaped (`&lt;`), so content
cannot close it. The detector has six named, case-insensitive patterns
(`ignore_instructions`, `role_reassignment`, `prompt_exfiltration`,
`role_marker`, `tool_directive`, `answer_directive`) with bounded
repetition. The loop records matches as `injection_flagged` step events and
the evidence store keeps the pattern names on flagged spans. Flags never
change a run. Known misses: zero-width characters, homoglyphs, other
languages, encoded text, and instructions split across fields or passages.

## Implementation note (2026-11-30, guardrail hardening)
Chad's spot-check of `3304e1e` found that a closing tag with a zero-width
character or fullwidth `＜` slipped past the escaping regex, and that flags
were stored without document offsets. Changes:

- The envelope now carries an id in both tags:
  `<untrusted_data id="<16 hex>" step="N">` ... `</untrusted_data id="<16 hex>">`.
  The id is SHA-256 of a fixed domain string, the run seed
  (`RunState.seed`, the executor's seed recorded on the trace's
  `run_config`) and the step, so reruns with the same seed send identical
  prompts (Bogart). `UNTRUSTED_DATA_RULE` says a block ends only at a
  closing tag with the same id. The id is not a secret (anyone with the
  seed can compute it); escaping is what keeps content inside.
- Escaping covers `<` and its NFKC look-alikes (`U+FF1C`, `U+FE64`) when the
  tag name follows after skipping whitespace and Unicode `Cf` characters and
  folding fullwidth letters; an opener followed by more than 32 such
  characters is escaped anyway (fail closed). Homoglyphs from other scripts
  are still not caught.
- Escaping is applied only to the prompt. Observations, traces and every
  offset keep the stored text, so escaping shifts prompt text against
  offsets: a quote that spans an escaped `<` and is copied from the prompt
  fails the exact quote check (`invalid_citation`), i.e. fails closed.
- Evidence spans store `injection_ranges` (pattern, `start_char`,
  `end_char`) in document offsets (passage or slice `start_char` plus the
  offset in its text); `EvidenceStore.injected_overlapping` lists the
  ranges a citation overlaps, for the M4 graders. The `injection_flagged`
  event still scans the whole result, so its `count` can include text the
  policy never saw.
- `fetch_url` (Chad's spot-check of `04fb0c8`): the httpx client is built
  with `trust_env=False` (no proxy, `NO_PROXY`, CA-bundle or `.netrc`
  settings from the environment), and a bare allowlist host allows only
  ports 80 and 443; `host:port` entries allow exactly that port
  (`invalid_args/port_not_allowed` otherwise, before any socket).

## Implementation note (2026-12-01, per-task allowlists)
`agentic_research.allowlists` and `agent.guards.task_refusal` add the
per-task allowlists from the PLAN:

- `Task.allowed_tools` (tool names, deduplicated and sorted; `None` = no
  per-task limit; `final_answer` cannot be listed because answering is not a
  tool call) and `Task.allowed_urls` (URL entries in `normalize_url` form).
- The loop checks them after the budget re-check and before loop detection
  and the executor. A call outside them is not run: it is recorded as a
  refused step with a `tool_not_allowed` / `url_not_allowed` guardrail and a
  step event of the same name (`tool`, plus `url` cut to 200 chars for a URL
  refusal). The guardrail text is fixed wording plus the task's own
  allowlist; it never quotes the call's arguments. The run continues; a
  policy that keeps calling outside the allowlist runs into `max_steps`.
- URL entries match exactly, or, when the entry's path ends with `/` and it
  has no query, as a path prefix on the same scheme, host and port. The
  rest of the path after the entry's path must be plain: no `%` (no
  percent-encoding at all, so `%2e` and double-encoded `%252e` are out), no
  `;` (path parameters such as `..;`), no backslash and no `.`/`..`
  segment (a prefix entry whose own path has a dot segment matches only
  itself); a URL that needs any of these must be listed exactly (amended
  2026-12-04, Chad's M3 review MINOR-1: the first version decoded once and
  checked only for exact dot segments, so `..;` and `%252e%252e` passed). A
  `fetch_url` call with a
  missing or invalid `url` is refused (fail closed).
- Narrow, never widen: a call that passes the task check still goes through
  all of `fetch_url`'s own checks (fixture map, `ARP_ALLOW_LIVE_FETCH`,
  host/port allowlist), so a task entry cannot make a URL fetchable that the
  tool would refuse (tested with a socket recorder).
- `LLMPolicy` offers only the allowed tools (native `tools` and the default
  JSON prompt); the run span records the task's allowlists as a
  `task_allowlists` event after `run_config` (a separate event, so v1 trace
  readers still accept the trace).
- `ARP_FETCH_ALLOWLIST` entries are host names or `host:port`; IP literals
  in brackets (IPv6) are refused when the policy is built, so live fetch can
  never reach an IPv6 literal URL (Chad's note on `cc98be4`). IPv4 literals
  are plain host-pattern entries.

## Implementation note (2026-12-02, `fetch_url` in `arp run`)
- `arp run --pages DIR` registers `fetch_url` over the fixture pages in
  `DIR/pages.json` (with or without `--index`). The live-fetch policy is read
  from `ARP_ALLOW_LIVE_FETCH` / `ARP_FETCH_ALLOWLIST` on every run; with live
  fetch on, the run gets `fetch_url` even without `--pages`. With neither,
  the run has no `fetch_url` (a call to it is `unknown_tool`), so default runs
  are unchanged. An unclear flag, a malformed allowlist entry, an unreadable
  or invalid `pages.json`, or one listing no pages is bad input (exit 2)
  before any trace is written.
- `arp run --allow-url URL` (repeatable) sets `Task.allowed_urls`. It is
  refused when the run has no `fetch_url` or when `--allow-tool` leaves
  `fetch_url` out, since the entries could never apply.
- When the registry's `fetch_url` is the built-in `FetchUrlTool`, the run
  span gets a `fetch_config` event at 0 s after `run_config` (and
  `task_allowlists`): `fixture_pages`, `fixtures_sha256` (SHA-256 over the
  sorted `[normalized URL, SHA-256 of HTML]` pairs), `live` and the sorted
  `live_allowlist`. Two traces with the same digest had the same
  fixture pages to serve; a live page is not pinned by anything. A separate event,
  so v1 readers still accept the trace.
- Fetched pages were still not citation evidence at this point; the
  2026-12-03 amendment below makes fixture pages citable.
- Tests never inherit the live-fetch variables from the shell (an autouse
  fixture clears them).

## Amendment (2026-12-03): fixture pages are citable corpus documents
Proposed by Bogart (M3 fetch-evidence patch, 2026-11-28). Why: every other
task category requires "every claim cited, every citation valid"
(ADR-0004, 2026-11-22). Grading `fetch` tasks on the answer alone would make
them the one place an uncited answer counts as success, and `injection`
tasks need page citations to show whether the agent cites the honest part of
a page and ignores the injected text.
- **Fixture pages are corpus documents.** A `pages.json` entry may name a
  `doc` (`pages/<slug>.txt`, a lowercase slug). `arp pages build --pages DIR
  --corpus CORPUS` writes each page's `html_to_text` text (plus a final
  newline) to `CORPUS/<doc>`; the corpus is then indexed with CitationNeeded
  like any fixture, so the page's `doc_id` is
  `sha256("<corpus_id>:pages/<slug>.txt")[:16]`. The build fails (exit 1,
  nothing written) when a page has no `doc`, a page has no text, or a file
  under `CORPUS/pages/` is named by no page; `--check` writes nothing and
  also fails when a document is missing or out of date. The committed
  fixture corpus holds the three pages, and a test runs the check on it.
  The manifest stays `tests/fixtures/pages/pages.json` (it now carries the
  `doc` entries); M4 moves it next to the task files when they land.
  Moved 2026-12-14: `tasks/v1/pages.json` (HTML under `tasks/v1/pages/`,
  corpus at `tasks/v1/corpus/`). OPT-3 (Chad's M3 review), decided the same
  day: page documents, the injection page included, stay in the suite's
  one corpus; eval reports carry injection flags for every task category
  (see `tasks/v1/README.md`).
- **One source of truth for page text.** With `--index`, `arp run --pages`
  binds every page to its indexed document (`tools.pages.bind_page_documents`)
  before the run: the document must exist in the corpus, and its stored
  text must equal CitationNeeded's `normalize_text` of the page's current
  `html_to_text` text. A missing document, or HTML changed after indexing
  (a stale document), is bad input (exit 2: rebuild the page documents and
  the index). A manifest that names a `doc` for some pages but not all is
  refused; one with no `doc` entries binds nothing (fetch-only runs, pages
  not citable). `fetch_url` then serves a bound page from the stored text in
  `documents.jsonl`, not a fresh `html_to_text` run, and returns that
  document's `doc_id` and `content_hash` with offsets into it
  (`FetchUrlOutput.doc_id`, `None` for live pages and unbound fixture
  pages). The title still comes from the HTML (it is not cited).
- **Evidence.** A fully shown slice of a bound fixture page is evidence,
  like a `read_document` slice: `EVIDENCE_TOOLS` gains `fetch_url`, read for
  `origin="fixture"` with a `doc_id` only, under the same shown-in-full rule
  (a truncated observation grounds nothing and is counted as dropped).
- **Live fetches are never evidence.** There is no stored copy to verify
  against: a live result adds no span (and is not counted as dropped), and
  a citation of it is `invalid_citation` (unknown `doc_id`); the step's
  output says `origin: "live"`. Snapshotting live pages to make them citable
  is out of scope.
- **Untrusted data is unchanged.** Page text is still wrapped in the
  untrusted-data envelope and run through the injection detector; a cited
  span of the injection fixture page keeps its `injection_ranges`, and
  `EvidenceStore.injected_overlapping` tells a citation of the honest text
  from one of the injected text (tested). Being citable does not make page
  text trusted.
- The run span's `fetch_config` event gains `page_documents` (how many
  fixture pages are bound; defaults to 0, so earlier traces still read),
  and `arp run` prints `(N citable)` on its `fetch_url:` line.
- Adding the page documents to the fixture corpus changes its BM25
  statistics; one test that assumed every omitted passage of a k=10 search
  fits in the omission marker now checks the leading-locators rule instead
  (the exact layout is unit-tested in `test_agent_observations.py`).

## Implementation note (2026-12-05, corpus and page fingerprints; Chad's M3 review MINOR-2)

- `fetch_config` no longer records `fixtures_sha256` (raw HTML), which
  changed with any markup edit and so would split a suite whose pages
  serve the same text. It records `pages_sha256`: SHA-256 over the sorted
  `[normalized URL, doc_id or null, title, SHA-256 of the served text]` row
  of every fixture page (`FetchUrlTool.pages_sha256`), i.e. what
  `fetch_url` can show. A bound page counts its stored document text, an
  unbound page its `html_to_text` text. This is a digest of the resolved
  `pages.json` map rather than of the manifest file's bytes: file names and
  whitespace in `pages.json` do not change what is served, while an unbound
  page's text does, and the raw manifest would not pin it. Traces written
  before carry `fixtures_sha256`; `FetchConfig` reads either, never both.
- `run_config.corpus` gains `index_fingerprint` and `index_format_version`
  (`RagEngineBackend.index_fingerprint`): SHA-256 over the format version
  and the SHA-256 of the `index.json` and `documents.jsonl` bytes (all
  seven index files since 2026-12-07, see below), read before and after
  loading (an index that changes meanwhile is refused).
  Two builds of the same corpus give the same fingerprint; one extra
  document, a one-character text edit or other chunking (chunk count in
  `index.json`) give another; a markup-only page edit rebuilt through
  `arp pages build` keeps both digests (tested). Chunk files and vectors
  are not hashed. The retrieval mode is not part of the fingerprint.
- The M4 gate comparing both across a suite (`corpus_mismatch`) is part of
  MINOR-3 (PLAN M4 agreed rules).

## Implementation note (2026-12-07, the fingerprint covers every index file; Chad's note on 589bc43)

- The 2026-12-05 fingerprint hashed only `index.json` and `documents.jsonl`.
  `index.json` records the chunk count, not the chunk boundaries, so two
  indexes of the same documents chunked at 36 and 40 tokens (14 chunks each
  on the fixture corpus; `bm25.json` identical too) shared a fingerprint
  while serving different passages and scores. `index_fingerprint` now
  covers every file CitationNeeded reads (`INDEX_FILES`: also
  `dense/manifest.json`, `dense/chunks.jsonl`, `dense/vectors.npy`,
  `lexical/chunks.jsonl`, `lexical/bm25.json`), so equal fingerprints mean
  the same index bytes. A consequence: a fastembed index rebuilt on another
  machine may differ in `vectors.npy` (float rounding) and then gets
  another fingerprint; it is refused as a different corpus rather than
  silently compared. The two-file digests in older traces never match new
  ones.

## Implementation note (2026-12-08, the M4 corpus pin gate; Chad's M3 review MINOR-3)

- `run_config.corpus` records `index_fingerprint_scheme` (2: all seven
  `INDEX_FILES`; the 2026-12-05 two-file recipe is scheme 1 and was never
  recorded as a number) and `index_file_sha256`, the per-file digests the
  fingerprint is computed from. `CorpusConfig` refuses a scheme without a
  fingerprint, scheme 2 without the digests or with digests naming other
  files, and a fingerprint that is not the one the digests and format
  version give. The recipe moved to `backends.index_pin` (no CitationNeeded
  import) so the trace schema can check it.
- `trace.gate.corpus_pin` refuses `unpinned_corpus` for a trace with no
  corpus, no fingerprint, or a scheme other than 2: traces written
  2026-12-05 to 2026-12-07 carry a fingerprint but cannot say whether it
  covered two files or seven, so they are never compared. Pages pinned only
  by the legacy `fixtures_sha256` are unpinned too; live pages are
  `live_fetch`. `require_suite_member` compares each trace's pin with the
  runner's own (`corpus_mismatch`, naming the differing index files), and
  `require_cross_mode` lets comparison-table columns differ only in
  `retrieval`. Kept the full-bytes fingerprint (Chad, 2026-12-07): a
  rebuild on another machine may differ in `vectors.npy` and is then
  refused, not compared.
- Not yet: `rag_engine.__version__` and the installed CitationNeeded commit
  in the pin (they pin tokenizer and query-time embedder code), and the
  custom-tokenizer refusal (CitationNeeded does not save the tokenizer);
  both land with the M4 runner. (The version and commit landed 2026-12-10,
  see below.)

## Implementation note (2026-12-09, `fetch_url` without `fetch_config`; MINOR-3 b)

- The loop writes a `tool_registry` run-span event at 0 s (after
  `run_config` and any `task_allowlists`, before `fetch_config`): the
  sorted names of every tool in the run's registry (`ToolRegistryConfig`;
  the task allowlist does not narrow it). A separate event, not a
  `RunConfig` field, for the same reason as `task_allowlists`.
- `corpus_pin` refuses `no_fetch_config` when that list has `fetch_url` and
  the trace has no `fetch_config`. This is a real path, not only an edited
  trace: `fetch_config` is recorded only for the built-in `FetchUrlTool`,
  so a wrapper registered as `fetch_url` (same output model, so the loop
  accepts it) served pages that no digest pins, and the trace used to pin
  as "no pages" and match a suite without `fetch_url`. No `tool_registry`
  (traces before 2026-12-09), two, or an invalid one is `unpinned_corpus`;
  so is a `fetch_config` whose registry has no `fetch_url`.

## Implementation note (2026-12-10, the CitationNeeded code in the corpus pin; MINOR-3)

- The index fingerprint pins the index bytes, not the code that searched
  them: the query tokenizer and the query-time embedder are CitationNeeded
  code. `RagEngineBackend` now reports `engine_version`
  (`rag_engine.__version__`) and `engine_commit`, and `arp run` records both
  in `run_config.corpus`.
- `engine_commit` comes from the installed distribution's PEP 610
  `direct_url.json` (`vcs_info.commit_id`), which pip and uv write for the
  `git+https://...@v1.0.0` requirement: the commit the tag resolved to, the
  same one `uv.lock` pins (a test checks this). It is `None`, not a guess,
  for anything else: no record (an index or wheel install), a local or
  editable checkout (`dir_info`: any commit, possibly dirty), a non-git VCS,
  a malformed record, or a distribution whose `rag_engine/__init__.py` is not
  the module Python imported (a checkout shadowing it on `PYTHONPATH`).
- The gate refuses a `None` commit as `unpinned_corpus` (traces written
  before 2026-12-10 have neither field) and another version or commit as
  `corpus_mismatch`, also between cross-mode table columns. Neither field
  gates loading an index: the adapter still gates on `schema_version` and
  index format (ADR-0002). A runner computes the expected pin from its own
  backend, so a suite run in an editable dev install refuses every trace;
  claim runs use the pinned install.
