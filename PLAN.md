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
| Engine | Rust daemon serves the vault, streams a local-model chat turn with label, preflight receipt and durable save, and verifies receipts (R0 and R1, 2026-12-07 to 12-08). Architecture accepted 2026-12-12. |
| Desk | Not started. The old chat UI is retired with the TypeScript reference. |
| Repo | Cleanup to Rust-only in progress (E0). The last full TypeScript build is tag `workspace-final`. |

### Active slice

**E0. Clean slate.** Tag `workspace-final`. Remove the TypeScript reference
(`apps/server`, `apps/web`, `packages/*`, Node workspace files). Keep the
crates, `tests/fixtures/`, the Tauri shell, `lab/`, the privacy check.
The Tauri shell starts the Rust `june` binary instead of Node. CI and the
gate are Rust plus the privacy check. Rust doc comments stop pointing at
TypeScript files.

Done when: the gate is green; `cargo run -p june-daemon -- serve` starts;
`cargo check --locked -p june-desktop` passes; no file refers to a removed
path.

## Tracks

Engine first; the desk is built in parallel against the same protocol.
Each slice lands with its tests and updates [alignment.md](docs/alignment.md)
for every seam it touches.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E0** Clean slate | Above. | Above. |
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama, Mistral, OpenAI) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. The daemon's chat uses it. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; daemon tests unchanged and green. |
| **E2** `june-agent` loop | `Run::step` state machine; tool registry with our JSON Schema subset; three-channel results; outcomes; journal entry types and protocol types (threads, turns, items) in core. | Faux-provider replays: tool call then answer; parallel batch keeps model order; a length-cut reply runs no tools; turn limit finishes the round; steer and abort at safe points; the same journal replays to the same state. |
| **E3** `june-runtime` | Journal store (JSONL tree, one writer, torn-tail repair, commit before show); kernel effect executor; egress gate writing a receipt per outbound request; local `Env` host with read, write, list and exec tools; one actor per conversation; turn leases. Protocol v1: JSON-RPC calls, SSE upserts by item id, resume with `Last-Event-ID`. | Kill the daemon mid-stream: restart shows every committed item and repeats no turn. Every request captured at a fake has a receipt written before it. `Env` conformance suite passes. |
| **E4** Context | Prompt sections and patches; `me/` index and topic files; Agent Skills parser and index with read on use; compaction planner and summary; flush turn; tool output truncation with spill; usage and money ledger with budgets. | The cached prefix bytes are identical across turns until a patch; a skill dropped into `skills/` is offered next turn without restart; a compacted run keeps the user's pinned rules; budgets end runs with `budget`. |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; reply routing to the origin chat. Needs HTTPS (question 2). | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron with time zone; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold. |
| **E7** Sandbox v0 | [Lab 010](lab/010-sandbox.md): VM, recording proxy, mail fake; the four first targets in [alignment.md](docs/alignment.md). | Each target has a run with counts in `lab/private/sandbox-runs/` and a register update. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Desk language | A lab file and a static prototype: type, palette, grid, cards, sounds, the desk metaphor in an original 1980s-90s spirit. Served by the daemon, opened by Tauri. Stack per question 1. | The founder approves the look on a real screen. |
| **U1** Conversation | The desk speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer. Before E3 lands it runs against recorded event streams. | A faux-provider run with tools renders end to end in the app; reload resumes without gaps. |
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
  or the headless daemon.

## Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
node tools/privacy-check.mjs
```

CI runs the same on macOS, Linux and Windows (`june-desktop` on macOS only).

## Open questions for the founder

1. Desk stack: plain HTML, CSS and JavaScript modules served by the daemon,
   no framework or build step (recommended: no Node toolchain, smallest
   surface, works in any browser), or Svelte as before.
2. HTTPS for Telegram and remote models: approve rustls with ring (builds C
   and assembly, about five crates), or prefer another route.
3. Confustudio and Ludwig: what they are, their stack, and which part of
   June each would use.
4. Models for development and the pilot: which API keys, and whether a local
   model runs on this Mac.
5. Telegram: create the bot with BotFather and keep the token for pairing.
6. Business model ([lab 003](lab/003-business-model.md)), still open.
