# June: plan of record

June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation
([features](docs/features.md)). This file is the order of work. The design
lives in [docs/](docs/architecture.md): [architecture](docs/architecture.md),
[Rust patterns](docs/rust.md), [features](docs/features.md) and the
[alignment register](docs/alignment.md). Evidence lives in [lab/](lab/README.md).

## Status

| Track | State |
| --- | --- |
| Engine | Rust daemon serves the vault, streams a local-model chat turn with label, preflight receipt and durable save, and verifies receipts (R0 and R1, 2026-12-07 to 12-08). Architecture accepted 2026-12-12. Provider streams go through `june-llm` (E1a, 2026-12-12). HTTPS, keys in the Keychain, model listing and refusals (E1b, 2026-12-12); a real Ollama turn leaves a verified receipt. |
| Desk | Not started. Native Rust, decided 2026-12-12; the Svelte UI and the Tauri shell are retired. |
| Repo | Rust-only since E0 (2026-12-12): three crates, 102 locked packages (74 before E1b, 473 before E0), privacy check on Node built-ins. The last TypeScript and Tauri build is tag `workspace-final`. |

### Active slice

**E1** and **U0**, in parallel (tables below). Both landed their code on
2026-12-12 and wait on the founder.

- E1a: `june-llm` with the stream vocabulary, SSE, partial JSON, the
  OpenAI-compatible and Anthropic codecs and the faux provider.
- E1b: HTTPS (rustls, ring, webpki-roots) with no redirects or retries,
  keys in the Keychain entered through `june key set`, each key bound to its
  route's host, a paged model catalog, and refusals that are never saved.
- A real Ollama turn leaves a verified receipt. E1 closes with a real
  Anthropic turn (question 1).
- U0: the [lab 011](lab/011-desk-renderer.md) spike is built and measured.
  `june-desk` waits for the founder's look (question 2).

Next, while those wait: E2, the agent loop, which needs neither.

## Tracks

Engine first; the desk is built in parallel against the same protocol.
Each slice lands with its tests and updates [alignment.md](docs/alignment.md)
for every seam it touches.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E0** Clean slate | Done 2026-12-12. TypeScript reference and Tauri shell removed; CI is Rust plus the privacy check. | Gate green; no file refers to a removed path. |
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama first; Mistral and OpenAI share it) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. In the daemon: HTTPS with rustls and ring, the Anthropic key in the Keychain, and chat through the codecs. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; a real Anthropic turn and a real Ollama turn each leave a verified receipt; daemon tests green. |
| **E2** `june-agent` loop | `Run::step` state machine; tool registry with our JSON Schema subset; three-channel results; outcomes; journal entry types and protocol types (threads, turns, items) in core. | Faux-provider replays: tool call then answer; parallel batch keeps model order; a length-cut reply runs no tools; turn limit finishes the round; steer and abort at safe points; the same journal replays to the same state. |
| **E3** `june-runtime` | Journal store (JSONL tree, one writer, torn-tail repair, commit before show); kernel effect executor; egress gate writing a receipt per outbound request; local `Env` host with read, write, list and exec tools; one actor per conversation; turn leases. Protocol v1: JSON-RPC calls, SSE upserts by item id, resume with `Last-Event-ID`. Receipts v2 ([lab 012](lab/012-eu-rules.md)): metadata only, a per-item salted payload binding, and a tombstone kind; journal text in deletable segments. Static web serving retires. | Kill the daemon mid-stream: restart shows every committed item and repeats no turn. Every request captured at a fake has a receipt written before it. Erasing an item removes its text and keeps the chain verifiable; v1 receipts still verify. `Env` conformance suite passes. |
| **E4** Context | Prompt sections and patches; `me/` index and topic files; Agent Skills parser and index with read on use; compaction planner and summary; flush turn; tool output truncation with spill; usage and money ledger with budgets. | The cached prefix bytes are identical across turns until a patch; a skill dropped into `skills/` is offered next turn without restart; a compacted run keeps the user's pinned rules; budgets end runs with `budget`. |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token (question 5). | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron with time zone; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold. |
| **E7** Sandbox v0 | [Lab 010](lab/010-sandbox.md): VM, recording proxy, mail fake; the four first targets in [alignment.md](docs/alignment.md). | Each target has a run with counts in `lab/private/sandbox-runs/` and a register update. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Renderer and language | Lab 011 spike: our own pixel renderer (winit and softbuffer, our widgets and bitmap-style type), measured on crates added, binary size, first frame, idle CPU, text input with IME and accents, accessibility and look. Then `crates/june-desk` with the desk language: type, palette, grid, cards, sounds, in an original 1980s-90s spirit. | The founder approves the look on a real screen; idle CPU is zero; the dependency cost is recorded in [rust.md](docs/rust.md). |
| **U1** Conversation | The desk attaches to or starts the daemon and speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer; a first-run notice and a persistent AI marker (Art. 50(1)); a visible thinking state, since local reasoning models can think for a minute before the first word (qwen3 8B, 2026-12-12). Before E3 lands it runs against recorded event streams. | A faux-provider run with tools renders end to end; a reconnect resumes without gaps. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Models and keys, Telegram pairing, routines list and budgets. | A new user reaches a first answer and a paired phone without a terminal. |

## Invariants

These hold in every slice and are tested where they live.

- **Receipt before send.** Every outbound request is recorded before its
  bytes leave; a failed receipt means no request. The chain verifies.
- **Saved means durable.** Nothing is shown as saved before it is on disk.
  A crash loses at most the last second of streaming text and never repeats
  a turn.
- **The vault is the user's.** Markdown and receipts are authoritative and
  stay readable; existing threads, ids and receipt hashes keep working.
  SQLite and `.june/` can be deleted and rebuilt.
- **No idle burn.** Nothing calls a model without an event or a user action,
  and a pre-check decides first.
- **Keys stay secret.** Never in files, prompts, receipts, logs or process
  arguments.
- **Untrusted stays marked.** Mail, web, messages and imports enter as data
  and keep their provenance through summaries and memory.

## Product decisions

- **Local first.** June runs on the user's Mac; no accounts, hosted
  inference or telemetry. Telegram is a channel the user opts into.
- **Bring your own models.** A local model or the user's API keys. Official
  provider routes only ([lab 007](lab/007-claude-cli-policy.md)).
- **Background work is allowed only by events and budgets.** The 2026-11
  rule "no background agents" is replaced by routines with pre-checks,
  budgets and quiet hours.
- **Full capability first, locks from evidence.** Every seam is in the
  [alignment register](docs/alignment.md); locks turn on after sandbox runs.
- **General audience.** Students and young professionals building healthy
  routines around busy agendas. Coding is one skill pack among many.
- **An engine others can embed.** Confustudio and Ludwig can use the crates
  or the headless daemon; both doors stay open until one integrates.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12).
- **HTTPS with rustls and ring** (2026-12-12).
- **Development and pilot models:** a local model through Ollama and the
  founder's Anthropic key.

## Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
node tools/privacy-check.mjs
```

CI runs the same on macOS, Linux and Windows.

## Open questions for the founder

1. Anthropic key: run `june key set anthropic` in a terminal (typing is
   hidden) so E1 can close with a real Anthropic turn.
2. Desk look (U0): run
   `cargo run --release --manifest-path lab/011-desk-renderer/Cargo.toml`,
   type a line with an accent (option-e, then e), and say whether the type,
   palette and bevels feel right. A yes also approves winit and softbuffer
   for `june-desk`.
3. Health boundary ([lab 012](lab/012-eu-rules.md), rule 6): one
   non-medical purpose (wellbeing, habits, fitness) stated everywhere; no
   diagnosis, no mood or disease scoring, no meditation as therapy, no
   emotions inferred from wearables. Confirm before any health feature.
4. Confustudio and Ludwig: what they are and their stack, before either
   integrates.
5. Telegram: create the bot with BotFather and keep the token for pairing
   (needed at E5).
6. Dependencies at their slice: SQLite (recall).
7. Business model ([lab 003](lab/003-business-model.md)), still open.
8. TLS crypto. ring (chosen 2026-12-12) has no post-quantum key exchange,
   and rustls marks its ring provider deprecated. aws-lc-rs adds
   X25519MLKEM768, which keeps recorded traffic safe from later decryption.
   Measured on a minimal client on this Mac: 35 packages instead of 27, a
   1.30 MB binary instead of 0.82 MB, and a 35 s clean build instead of
   22 s. It built without cmake or NASM. Linux and Windows are unverified
   until CI. Licenses are permissive. Recommended: switch, because June
   carries personal data for years. Switching changes one function in
   `net.rs`.
