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
| Rust foundation | Started 2026-11-30. Root Cargo workspace, portable `june-core`, and Rust CI. Shared fixtures cover provider completion and reading existing Markdown threads. Rust verifies the same thread IDs, metadata, and escaped text as the reference reader. Receipt verification is open. |
| Current app | The TypeScript daemon remains the runnable reference while the Rust implementation reaches parity. It streams chat, opens a vault, imports Claude and ChatGPT exports, searches, branches, exports, and displays receipts. Both reference adapters now reject premature EOF. The browser preserves the error after loading the saved conversation. Real export coverage, exact send approval, recoverable import, and release packaging are open. |
| Rust cutover and new UX | Pending. Build a verified Rust vertical slice, then finish the foundation release gates below. Use the existing Svelte app as the integration surface during the migration. |

The November 2026 TypeScript build and earlier decisions are in git history.
The earlier Python app is on `legacy` and `v0-final`.

### Active slice

**R0, verify existing receipt chains in Rust.** Use the TypeScript receipt
writer and verifier in `packages/core/src/receipts.ts` and canonical JSON in
`packages/core/src/hash.ts` as the compatibility reference. Start with a
synthetic chain spanning two months under `tests/fixtures/`. Cover numeric
and Unicode metadata and an invalid record with a known file and line.
Run both implementations against the same bytes and compare the verified
count or the first failure location. Keep existing hashes valid and keep
file I/O outside the Rust core. Run `pnpm check` and update this checkpoint
with the result before moving to R1.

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
   user-visible label from that request. In Full mode, bind approval to the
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

## Development sequence

| Milestone | Work and release evidence |
| --- | --- |
| **R0. Executable foundation** | Share provider completion and Markdown parsing fixtures across runtimes. Next, add golden fixtures for current receipt files, implement Rust verification, and prove that the same bytes produce the same chain results across runtimes. Add fault cases before implementing each mutation. |
| **R1. One runnable Rust chat flow** | Serve health, the static app, and vault/thread reads. Add one local route through preview, preflight receipt, durable user turn, streaming, and assistant save. Run the existing browser flow against the Rust daemon with a fake provider. It must survive restart, reject a stale approval, retain the user turn on interruption, and show `saved` only for a persisted reply. |
| **R2. Daily use and vault parity** | Add API-key chat and Keychain, the remaining supported adapters, import, FTS5 search, branch, export, and recoverable trash. Run real Claude and ChatGPT exports privately and reconcile counts. Retry interrupted imports, preserve user edits, and prove the index can be deleted and rebuilt. Target search p95 below 100 ms through HTTP on the pilot vault. Record cold rebuild separately. |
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
