# June — plan of record

June is a private AI workspace for the Mac. Start with one job people already
have: bring a conversation from one assistant, find it quickly, and continue
it on whichever model makes sense. The conversation remains an ordinary
Markdown file in a folder they control. June shows what context it sends,
where it goes, and which work actually reached disk.

**Your AI, your files.** The product combines an owned history, model choice,
and confidence in what leaves the Mac. Treat those as product requirements
from the first engine test through the eventual interface. The founder's
ranking of those three promises will guide UX tradeoffs.

## Status

| Slice | State |
| --- | --- |
| Rust foundation | Started 2026-11-30. Root Cargo workspace, portable `june-core`, `june-daemon`, and Rust CI. Shared fixtures cover provider completion, existing Markdown threads, canonical JSON, and a two-month receipt chain. Rust verifies the same thread IDs, metadata, escaped text, and receipt hashes as the TypeScript reference, and reports the same first broken record. `june-daemon` serves `GET /api/health`, the static app with CSP inline-script hashes, the vault bookmark, and read-only thread list/detail behind the launch token. Added `sha2` and `ryu-js`; both pure Rust, and `sha2` was already in the lock via Tauri. The hyper/tokio HTTP stack was already in the lock; only `httpdate` was added. |
| Current app | The TypeScript daemon remains the runnable reference while the Rust implementation reaches parity. It streams chat, opens a vault, imports Claude and ChatGPT exports, searches, branches, exports, and displays receipts. Both reference adapters now reject premature EOF. The browser preserves the error after loading the saved conversation. Real export coverage, exact send approval, recoverable import, and release packaging are open. |
| Rust cutover and new UX | Pending. Build a verified Rust vertical slice, then finish the foundation release gates below. Use the existing Svelte app as the integration surface during the migration. |

The November 2026 TypeScript build and earlier decisions are in git history.
The earlier Python app is on `legacy` and `v0-final`.

### Active slice

**R1, second checkpoint: one runnable Rust chat flow.** The read-only daemon
landed 2026-12-07: `crates/june-daemon` has `june serve`, the config bookmark,
static serving with CSP inline-script hashes, `GET /api/vault`,
`POST /api/vault/open`, `GET /api/threads`, and `GET /api/threads/:id`, with
the token, Host, and static-traversal rules. Next add one local provider route
through preview label, preflight receipt, a durable user turn, streaming, and
the assistant save, plus receipt list/verify. Then run the existing browser
flow against the Rust daemon with a fake provider. Search and thread mutations
stay out until the index slice. Run `pnpm check` and
`cargo check --locked -p june-desktop`.

R1 is not "done" on browser smoke alone. Before calling it landed:
- A fake-provider Rust integration test covers the full turn: label (same
  request the provider receives), preflight receipt, durable user turn,
  streaming text/usage, assistant save, and `saved` carrying ids/receipt only
  after bytes are on disk. It also covers the abort cases the promise names:
  failed receipt/user-turn write means zero provider calls; interrupted/errored
  stream leaves the user turn and no completed assistant reply.
- A shared turn-lifecycle conformance vector proves TS and Rust agree on "what
  leaves" and "saved means durable". `tests/fixtures/turn-lifecycle.json` now
  pins one happy-path turn (outbound messages, frame order, reply text) for both
  suites; extend it to the error and history cases before calling R1 done.
- CI enforces the same Rust gate as local (`cargo fmt --all --check`,
  `cargo test --locked --workspace`); no core-only shortcut.

R0 landed 2026-12-07: `june-core` canonical JSON and receipt verification
match the TypeScript reference on shared fixtures
(`tests/fixtures/receipts/`, `tests/fixtures/canonical-json.json`). Both
runtimes verify the valid two-month chain and locate the same edited record.

The read-only daemon landed 2026-12-07 with 12 unit and 9 integration tests
(39 Rust tests total). Integration tests use raw HTTP to check the token,
foreign Host, CSP inline hash, static traversal and malformed escapes, vault
persistence across a restart, thread list/detail against the shared legacy
fixture, and body limits.
`pnpm check` passes with 259 Vitest tests and 14 browser tests, and
`cargo check --locked -p june-desktop` passes. `check:rust` now formats the
workspace and tests both `june-core` and `june-daemon`. Search and thread
mutations answer 501 until their slices land.

**2026-12-08 plan review.** Tightened the R1 definition and fixed the gates: CI
now runs `cargo fmt --all --check` and `cargo test --locked --workspace` (the
previous config checked core-only formatting and, with `default-members`,
core-only tests, so daemon tests were a local-only gate). A vault-open path now
persists config before mutating in-memory state, and receipt listing compares seq
as an integer. Unreviewed generated scratch files under
`crates/june-daemon/tests/` were removed.

**2026-12-08 fault cases and recovery (both runtimes).** A failed user-turn write
after the preflight now appends a `send-aborted` receipt whose meta names the
preflight seq and the reason, so "prepared but never sent" is distinguishable
without editing an existing line; the same path, kind, and meta keys exist in the
TypeScript engine and the Rust daemon. Receipt appends repair a crash-torn tail:
a complete record missing only its newline is completed, a partial fragment
(including invalid UTF-8) is moved to `receipts/.torn/` and the file is cut back
to its last complete line, while a syntactically complete but unreadable last
line still fails closed with an actionable error. Reads are lossy so a damaged
byte is repaired or reported, never silently treated as a missing file. Vault writes sync before rename and receipt appends sync
before returning. Provider error text is bounded before it reaches a frame. The
per-thread lock map drops idle entries. Both are covered by tests: Rust unit
(receipts), Rust integration (fake provider: receipt failure, user-turn failure,
interrupted stream, happy path), and the matching TypeScript engine test.
`tests/fixtures/turn-lifecycle.json` is now the first shared turn vector: both
suites send the same draft through a fake provider and assert the same outbound
messages, frame order (`label, text, text, usage, saved, done`) and reply text.

## Product decisions

- **Vault first.** Markdown and receipt files are authoritative. Default path
  is `~/June`. Preserve current vaults in place by default, including user
  edits, stable IDs, branches, timestamps, raw imports, and receipt hashes.
  Use fixtures from the current format to prove compatibility before cutover.
- **Mac and browser first.** A Tauri window and localhost browser use the same
  static app and daemon. Keep the portable core testable on macOS, Windows,
  and Linux. Screen and platform priorities are open for the founder below.
- **Bring your own inference.** First run offers a local model or an API key.
  Credentials stay in the macOS Keychain. Use official provider routes and
  record the source and date for every data-practice claim. Start with Ollama
  and the OpenAI-compatible protocol, then add Anthropic API-key chat.
  Follow [lab 007](lab/007-claude-cli-policy.md) for the Claude CLI decision.
- **Private by design.** No accounts, hosted inference, telemetry, sync, or
  background agents in the foundation. The app can show a saved receipt even
  after the original conversation is closed. Provider retention is outside
  June's control.
- **A unique interface follows usable primitives.** Chat is the daily surface.
  Add visual treatments when the engine can consistently tell the UI what
  was sent, saved, imported, or recovered.

## Rust architecture

| Location | Responsibility |
| --- | --- |
| `crates/june-core` | Portable domain library. Reply completion, turn rules, vault formats, import normalization, and receipt verification as those slices land. Keep filesystem, HTTP, Keychain, and process access out of the core. |
| `crates/june-daemon` (planned) | A single `june serve` binary. Own the vault session and file I/O, SQLite, provider HTTP, transport parsing, credentials, and the HTTP/SSE wire contract. Start with modules inside this crate and extract a crate when it has a second consumer. |
| `apps/desktop/src-tauri` | Thin native shell. Start the bundled Rust sidecar, navigate to its ready URL, provide native dialogs, and handle shutdown and recovery. The installed app needs no Node runtime. |
| `apps/web`, `packages/ui`, `packages/design` | Static SvelteKit reference UI, typed client, components, and design tokens. Keep UI state and rendering here. The daemon owns policy, persistence, and provider state. |
| `apps/server`, `packages/{core,engine,node,providers}` | Transitional TypeScript reference. Keep it usable, share contract fixtures, and retire it after Rust cutover. |

Use one root Cargo workspace and lockfile. Prefer standard Rust and a small
set of dependencies chosen by each slice. Keep JSON contracts and wire tests
at the HTTP/SSE boundary. Add a schema or generated types if that reduces
actual drift. Keep SQLite as a rebuildable index and verify FTS5 trigram
support in the release binary ([lab 004](lab/004-sqlite-fts5.md)).

### Local daemon contract

- Listen on `127.0.0.1` with an OS-assigned port. Check `Host`, issue a fresh
  per-launch token, accept it via `X-June-Token`, and serve the UI from the
  same origin. Health is the only unauthenticated API endpoint. Keep its
  response public and minimal. Disable CORS and framing and serve a strict CSP.
- The app opens the URL with the token in the fragment. The client clears the
  fragment after moving the token to session storage. Never log the token,
  conversation text, archive content, or credentials.
- Keep the working endpoints for vault setup, reads, search, chat, branching,
  trash, settings, receipts, import, and export through cutover. The current
  reference contract is in `packages/ui/src/api/types.ts` and the API tests.
  Land intentional contract changes with client and end-to-end coverage.
- Treat provider output and imported text as untrusted. Render Markdown
  without raw HTML. Keep network calls and filesystem mutations behind the
  daemon's explicit user operations.

### Turn lifecycle

1. Load a specific thread revision and build the outbound request. Derive the
   user-visible label from that same request. In Full mode, bind approval to the
   destination, model, selected content, and thread revision. Re-preview stale
   approvals before provider contact.
2. Write a preflight receipt, then persist the user turn. If either fails,
   make zero provider calls. The receipt records preparation at this stage.
3. Stream visible text and usage. Distinguish cancellation, provider failure,
   disconnect, and explicit completion. A clean EOF alone is insufficient.
4. Confirm the reply can still be attached to its originating turn, then
   persist it. Only a successful write permits a `saved` frame. Record the
   outcome and have the UI reconcile against the disk after interruption.

Quiet, Glance, and Full control how much the user sees. They leave the audit
trail consistent. Glance shows route, model, and whether the request leaves
the Mac. Full makes the context inspectable before sending and lets users
exclude it. The receipt viewer shows newest entries first and explains that
hash-chain verification checks the internal consistency of available records.

**Turn contract (conformance, not convention).** The turn is a small state
machine with a fixed event vocabulary: `label`, `text*`, `usage*`,
`saved | error`, `done` (SSE). The label is derived from the exact outbound
messages; the preview and the send use the same builder. `saved` carries the
ids/receipt of a reply already on disk and is never emitted on a failed write.
Any terminal failure after the preflight yields `error` then `done`, never a
fabricated reply. TS and Rust must satisfy the same turn-lifecycle fixture
(recorded outbound request + ordered frames + resulting vault files) so the
product promises do not drift by runtime.

### Vault compatibility

- `threads/YYYY/MM/<slug>-<id-tail>.md` uses JSON-valued frontmatter and hidden
  `june:turn` markers. Preserve existing roles, metadata, source IDs, external
  edits, and text escaping. Resolve a thread by its ID after a file rename.
- Imported threads keep provider JSON beside the Markdown in `.raw.json`.
  Deduplicate by provider source and source ID. Write and recover each pair
  together. Re-imports must preserve user edits or surface a conflict.
- `receipts/YYYY-MM.jsonl` holds metadata, a canonical payload hash, and the
  prior receipt hash. Preserve canonicalization and line verification for
  existing receipts. A new receipt version requires explicit compatibility
  tests. Logs and receipts never contain message bodies or credentials.
- `.june/` is derived or transient. Rebuild search from readable files. Use
  one writable process per canonical vault and coordinate thread changes
  inside it. Trash moves thread and raw source into the vault's `.trash/`.
- Future notes and plans stay in `notes/` and `plans/`. Use `nt_` and `pl_`
  IDs and `[[id#anchor]]` links. A note records its source, revision, status,
  and trust. Preserve `untrusted` through derived notes and context.

**Recovery invariants.** File writes are atomic (temp + rename). A preflight
receipt is append-only and must never block recovery behind manual JSONL
surgery: a truncated/corrupt tail is detected, reported, and recovered by a
documented, tested path (never by silent overwrite of valid lines). A failed
user-turn write after a preflight receipt leaves an explicit, distinguishable
audit record (prepared but not sent / no provider contact) rather than an
ambiguous "send". Outcome fields are additive and versioned so existing receipt
hashes remain verifiable.

## Development sequence

| Milestone | Work and release evidence |
| --- | --- |
| **R0. Executable foundation** | Done 2026-12-07. Shared provider-completion, Markdown-thread, canonical-JSON, and receipt-chain fixtures. Rust matches the TypeScript reference for reply completion, existing threads, and receipt verification, including the first broken record. |
| **R1. One runnable Rust chat flow** | Serve health, the static app, and vault/thread reads. Add one local route through preview, preflight receipt, durable user turn, streaming, and assistant save. Run the existing browser flow against the Rust daemon with a fake provider. It must survive restart, reject a stale approval, retain the user turn on interruption, and show `saved` only for a persisted reply. Evidence is a fake-provider Rust integration test plus a shared turn-lifecycle conformance vector (recorded outbound request and ordered frames), not browser smoke alone. |
| **R2. Daily use and vault parity** | Add API-key chat and Keychain, the remaining supported adapters, import, FTS5 search, branch, export, and recoverable trash. Run real Claude and ChatGPT exports privately and reconcile counts. Retry interrupted imports, preserve user edits, and prove the index can be deleted and rebuilt. Target search p95 below 100 ms through HTTP on the pilot vault. Record cold rebuild separately. Before the first remote API-key route lands, record the TLS stack choice (and its transitive/native footprint) in `lab/` and get founder confirmation; local loopback HTTP stays the R1 path. |
| **R3. Cutover and Mac beta** | Package the Rust sidecar, sign and notarize the app, and verify on a clean Mac. Exercise existing vaults, native dialogs, Keychain, local and real API-key chat, and daemon recovery. Run browser acceptance against Rust and remove the reference backend after parity. Ten outside users try their own history for one week, followed by interviews. |
| **R4. Design and product expansion** | Use pilot evidence to choose the first UX investment. Explicit notes and source trace are candidates where people carry facts across threads. The Map follows when there are real links worth navigating. A subscription route requires a fresh official policy check. Plans and read-only MCP are later slices. |

### One test for each product promise

| Promise | Acceptance check |
| --- | --- |
| Files belong to the user | Open a pre-migration vault. Rename and edit a thread externally. Rebuild the index and find the edited thread by its stable ID. Verify existing receipt hashes. |
| The user controls what leaves | Compare the approved preview to the actual outbound request captured at a fake provider. Changing destination, model, or context makes the approval stale. Denying receipt persistence causes zero calls. |
| Saved means durable | Interrupt an upstream stream or kill the daemon during a reply. Restart keeps the user turn and no completed assistant reply. A successful `saved` frame names a reply already on disk. |
| Imports can be retried | Fail between raw and Markdown writes, then retry. Verify both files, stable IDs, preservation of user edits, and a truthful count report. |
| Installed builds work independently | Launch the notarized app on a clean supported Mac, exercise native features, and verify recovery after a daemon exit. |

Use Rust tests for domain rules, real temporary files and fault injection for
persistence, fake-provider HTTP for integration, and Playwright for the
whole browser workflow. Use a clean Mac for the installed artifact. Keep
fixtures synthetic or redacted in `tests/fixtures/` or next to their owner.
Current local gate: `pnpm check`. Rust-only gate: `pnpm check:rust`.

## Design direction

Start with a calm writing surface. Make route, provenance, and persistence
visible near the action without interrupting ordinary chat. Make imported
history easy to search, continue, and take back out. Use real flow outcomes
in UI prototypes, including failure, retry, and partial import.

The Map is a candidate for June's distinctive second surface: conversations,
notes, and plans along a timeline, with links showing which source shaped
which decision. Validate useful trace before committing to a visualization.

## Open decisions

- Which promise leads the first Rust release: owning all AI history, knowing
  what leaves the Mac, or the best cross-model daily chat?
- Which delivery surface should lead the beta, and which older Macs are in
  scope for the first installed build?
- Is in-place compatibility the right policy for every existing vault, or do
  users need a previewable, explicit migration for any future format change?
- How June makes money ([lab 003](lab/003-business-model.md)).
