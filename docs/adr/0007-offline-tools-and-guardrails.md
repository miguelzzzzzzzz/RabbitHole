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
  has no query, as a path prefix on the same scheme, host and port. A URL
  whose path has a `.`/`..` segment or a backslash after one
  percent-decoding never matches a prefix entry. A `fetch_url` call with a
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
- Fetched pages are still not citation evidence: with `--index` the citation
  verifier rejects a citation of a fetched page as `invalid_citation`
  (tested). Making fixture pages citable (Bogart's fetch-evidence patch) is
  the next M3 item.
- Tests never inherit the live-fetch variables from the shell (an autouse
  fixture clears them).
