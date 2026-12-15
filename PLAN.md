# June: plan of record

June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation
([features](docs/features.md)). This file is the order of work. The design
lives in [docs/](docs/architecture.md): [architecture](docs/architecture.md),
[Rust patterns](docs/rust.md), [features](docs/features.md) and the
[alignment register](docs/alignment.md). Evidence lives in `lab/`.

## Status

| Track | State |
| --- | --- |
| Engine | The daemon serves the vault, streams a local-model chat turn with label, preflight receipt and durable save, and verifies receipts (R0, R1). Provider streams go through `june-llm`, with HTTPS, Keychain keys, model listing and refusals (E1a-b); a real Ollama turn leaves a verified receipt. `june-agent` holds the tool loop and argument validation (E2, 2026-12-12); the daemon does not run it yet. Since 2026-12-14 `june-protocol` holds the client contract (items, events, cues, method names) and `june-harness` the skill front matter, model profiles and tool loading plan. |
| Harness | Workshop rounds 1 and 2 done (2026-12-13). A warm prompt prefix answers in 0.24-0.46 s against 13.7-33.9 s cold (qwen3:8b). The local reader needs a JSON schema to be usable (25/26 valid vs 7/26) and still repeats injected values, so code checks bind payees and flag conflicting amounts and dates; one loaded model slot beats two. |
| Desk | Not built; a parallel session is building the first UI. June presents as a plain machine: a clean full-screen stage and a rail of small instruments and controls, the light among them (`research/screen-division/`). The desk scene is parked as U4 (founder, 2026-12-13). Renderer open: egui with egui-wgpu (founder's leaning) or lab 011. |
| Repo | Rust-only since E0 (2026-12-12): six crates, 105 locked packages (473 before E0), privacy check on Node built-ins. Since 2026-12-13: Rust 1.95.0 pinned in `rust-toolchain.toml`, edition 2024, workspace lints with unsafe code forbidden, and `cargo deny check` in CI. The last TypeScript and Tauri build is tag `workspace-final`. |

On 2026-12-15 the local integration experiment replayed checked CAD and
audio previews through one June loop. The harness simulated approval and
used the hosts' existing revision checks and undo. The harness compiler
and durable run driver are the next implementation work.

### Next session

Founder decisions (2026-12-14): chat-first, with an optional task on a
thread; synthetic routines are the first tests; a library node is a
`SKILL.md` with a `node.json` beside it; the harness, not the loop, owns
context assembly, skills, tool loading and policy.

Founder direction (2026-12-15) puts June in charge of the user conversation
and delegation. Ludwig supplies the self-contained CAD harness and keeps
its editor and document writer usable with AI off. Use Confustudio's
existing control dispatcher as the second specialist host in the lab.

The [development spec](docs/harness-development.md) defines crate ownership,
the prompt compiler and the experiments for the next session. Work in this
order:

1. Agree on three synthetic fixture outcomes. Compile one June mode and
   one specialist skill into a run spec with a stable prompt ID. Add
   compiler vectors for deterministic order, conflicts and grants.
2. Start E3 with a small in-memory effect driver. Replay one June routine
   and prove a failed append stops dispatch. Adopt Ludwig's newly scoped
   document port and Confustudio's dry host preview in the driver. Run
   the three fixtures offline through the shared engine in the lab.
3. Add a task checkpoint and a bounded stale-scope recovery case. Follow
   with the journal, egress gate and the `Env` and `Store` ports. Include
   model discovery and local readiness probes in the egress conformance
   cases. Exercise a paired live-model variant after the offline checks.

JSON-RPC 2.0 framing and method types can proceed alongside the in-process
fixture for the desk. Memory compaction, timers and outbox modes follow
the first recoverable task. Dependency cleanup is a separate slice. The
gate currently warns on duplicate versions. Audit the remaining
per-target graph before denying them and remove utility crates where the
replacement preserves their behavior.

E1 closes with a real Anthropic turn once the founder adds the key. The
desk builds against `june-protocol` and its recorded streams.

## Tracks

Engine first; the desk is built in parallel against the same protocol.
Each slice lands with its tests and updates [alignment.md](docs/alignment.md)
for every seam it touches.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E0** Clean slate | Done 2026-12-12. TypeScript reference and Tauri shell removed; CI is Rust plus the privacy check. | Gate green; no file refers to a removed path. |
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama first; Mistral and OpenAI share it) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. In the daemon: HTTPS with rustls and ring, the Anthropic key in the Keychain, and chat through the codecs. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; a real Anthropic turn and a real Ollama turn each leave a verified receipt; daemon tests green. |
| **E2** `june-agent` loop | E2a: entries; `Run::step` with the inputs and effects in [architecture](docs/architecture.md#the-loop-june-agent); call ids June owns; request building; resume; concurrency from declared effects; steering, follow-ups, abort and an optional turn limit; outcomes. E2b: argument validation with our JSON Schema subset. | Faux-provider runs: a call then an answer; read-only calls run together and results keep model order; a call with effects runs alone; a cut reply runs no tools; the turn limit ends `budget` with no extra call; steering lands after the batch; abort keeps results that report in the grace window. Property tests over random runs: every call has exactly one result, ids are unique, and every prefix of the entries resumes to a provider-valid transcript ending `interrupted`. A live multi-round run against qwen3 8B in Ollama. |
| **E3** `june-runtime` | Journal store (JSONL tree, one writer, torn-tail repair, commit before show); kernel effect executor; egress gate writing a receipt per outbound request; the `Env` seam and a local host (which tools ship waits on the founder's brainstorm); one actor per conversation; turn leases. The journal's disk format, ids and timestamps. Protocol v1 and its types (threads, turns, items): JSON-RPC calls, SSE upserts by item id, resume with `Last-Event-ID`. Receipts v2 (lab 012): metadata only, a per-item salted payload binding, and a tombstone kind; journal text in deletable segments. Static web serving retires. | Kill the daemon mid-stream: restart shows every committed item and repeats no turn. Every request captured at a fake has a receipt written before it. Erasing an item removes its text and keeps the chain verifiable; v1 receipts still verify. `Env` conformance suite passes. |
| **E4** Context | Prompt sections and patches; `me/` index and topic files; skills and their loading modes after the founder's brainstorm; compaction planner and summary; flush turn; tool output truncation with spill; usage and money ledger with budgets. | The cached prefix bytes are identical across turns until a patch; a skill dropped into `skills/` is offered next turn without restart; a compacted run keeps the user's pinned rules; budgets end runs with `budget`. |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token, which comes later. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron with time zone; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold. |
| **E7** Sandbox v0 | Lab 010: VM, recording proxy, mail fake; the four first targets in [alignment.md](docs/alignment.md). | Each target has a run with counts in `lab/private/sandbox-runs/` and a register update. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Renderer and screen | The renderer: egui with egui-wgpu (as in Confustudio and Ludwig; a large dependency graph that needs approval; the light and the screen styles need custom wgpu passes) or our own winit and softbuffer renderer (lab 011: 464 KiB, own widgets). Then a pure `june-screen` crate (the catalog, the layout solver, the light's expression engine) and `crates/june-desk`. June presents as a plain machine: one clean full-screen stage holds the work, and a thin rail of small cells holds the instruments (the light, a readout, held items) and the display and playful controls. June splits the stage once when a task needs it; dense layouts only on request. Templates per task kind keep the person's adjustments; the instruments emulate display physics (`research/screen-division/`). A spike on the chosen renderer measures idle CPU and battery first. | The founder approves the look on a real screen; idle CPU is zero when the desk is hidden or settled; focus is the default layout; the solver tiles the grid exactly and keeps every minimum on all fixtures; the dependency cost is recorded in [rust.md](docs/rust.md). |
| **U1** Conversation | The desk attaches to or starts the daemon and speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer; a first-run notice and a persistent AI marker (Art. 50(1)); a visible thinking state, since local reasoning models can think for a minute before the first word (qwen3 8B, 2026-12-12). Before E3 lands it runs against recorded event streams. | A faux-provider run with tools renders end to end; a reconnect resumes without gaps. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Models and keys, Telegram pairing, routines list and budgets. | A new user reaches a first answer and a paired phone without a terminal. |
| **U4** Desk scene (parked) | Parked by the founder on 2026-12-13, kept for later: the lab 014 scene around the screen (a room relit by the real sun, the monitor casing, the residents), drawn by `june-desk`. | The founder reopens it; no code before then. |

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
  provider routes only (lab 007).
- **Background work is allowed only by events and budgets.** The 2026-11
  rule "no background agents" is replaced by routines with pre-checks,
  budgets and quiet hours.
- **Full capability first, locks from evidence.** Every seam is in the
  [alignment register](docs/alignment.md); locks turn on after sandbox runs.
- **General audience.** Students and young professionals building healthy
  routines around busy agendas. Coding is one skill pack among many.
- **Reusable engine and independent specialist hosts.** June coordinates
  the work. Ludwig and Confustudio supply their own tools, approvals,
  document authority and deterministic workflows. Qualify reuse of the
  pure crates in the lab and keep the client protocol available as a
  separate integration path.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12).
- **HTTPS with rustls and ring** (2026-12-12).
- **Development models:** the local Ollama models
  (lab 013): qwen3 8B for reliable tool
  calls, qwen3-coder 30B for speed, llama3.2 3B as the sloppy-argument
  target. The Anthropic key comes later.
- **Open source first.** June is an open-source project; the business model
  waits (2026-12-12).
- **Health stays non-medical.** One wellbeing purpose stated everywhere; no
  diagnosis, mood or disease scoring, meditation as therapy, or emotions
  inferred from wearables. The most medical word June uses is the
  self-check command `june doctor` (2026-12-12).
- **Tools, skills and loading modes are brainstormed with the founder**
  before any is built. Until then the engine builds the mechanisms only:
  the registry, schemas, results and the `Env` seam.

## Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo deny check
node --test tools/
node tools/privacy-check.mjs
```

CI runs the same on macOS, Linux and Windows, on the toolchain pinned in
`rust-toolchain.toml`, so local and CI lints match. A toolchain bump is its
own commit. Watch the CI run after every push before calling a slice done.

## Open questions for the founder

1. Renderer (U0): egui with egui-wgpu (matches the sister apps; the light
   and screen styles need custom wgpu passes; approves a large dependency
   graph) or the lab 011 renderer
   (`cargo run --release --manifest-path lab/011-desk-renderer/Cargo.toml`;
   winit and softbuffer, our own widgets).
2. Health wording: "otherwise we should look for chip's medical wording".
   Which product's wording did "chip's" mean?
3. Loop defaults: a turn limit in the tens as a runaway backstop (harnesses
   range from 10 to 1000), and an abort grace window of a few seconds
   (Codex waits 100 ms). And retries: at most 2 per request, backoff
   0.5-8 s, and a provider's `retry-after` honoured up to 60 s before the
   run fails and asks you (`research/agent-loop/r1-providers.md`).
4. The first benchmark: synthetic routines come first (2026-12-14). Later,
   five tasks you actually repeat in life and work, each with how often,
   which apps or data it touches, and what "done" means. Real data stays
   in `lab/private/`; tests use synthetic copies.
5. Answered 2026-12-14: chat-first, with an optional task on a thread.
6. Autonomy: once you approve a procedure, may June run it unattended up to
   the outbox, with you approving only what leaves the Mac?
7. The retrospective planned for this session (git log since E0, the CI
   history, lab 011 built before the egui leaning, and a reviewer's blind
   critique; done when at most three changes land): run it now, fold it
   into the workshop, or postpone it?
8. Screen division (`research/screen-division/`): are the stage panes and
   rail cells enough for your tasks, and which playful controls do you
   want; the rail along the bottom or a side; does June announce a new
   layout or just make it; the light's colour (a warm black-body range,
   not HAL's red) and whether it ever grows beyond the rail lamp.
9. Instruction graph (`research/harness-workshop/r3-instruction-graph.md`):
   linked Markdown nodes from core to task, model overlays, and tests that
   prune rules a newer model no longer needs. The format is answered
   (2026-12-14: `SKILL.md` plus `node.json`). Who writes library nodes?
10. Mail and models (round 2): may a cloud model ever read mail? May June
    pull qwen3.5:9b and gemma4:12b (6-8 GB each) and re-pull gemma4:e4b and
    e2b?

Waiting on the founder, later:

- The Anthropic key (`june key set anthropic`), which closes E1 with a
  real Anthropic turn.
- The Telegram bot token from BotFather, needed at E5.

Brainstorms the founder will lead, later:

- Tools, skills and loading modes.
- SQLite for recall (frozen until then).
- TLS crypto: ring stays; aws-lc-rs adds post-quantum key exchange
  (X25519MLKEM768) for 8 more packages and 0.5 MB, measured 2026-12-12.
- The business model (lab 003).
