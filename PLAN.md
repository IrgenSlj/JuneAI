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
| Harness | The pure crate holds node manifests and their library, the compiler, the task reducer, scoped tool selection, prompt identity, compaction with source references, an MCP wire codec and a bounded tool scripting VM. `june-runtime` drives tasks with group commit into a JSONL journal, gates model requests on receipts, parks a task on a host preview and routes tool calls through a grant check. All of it runs against fakes; the daemon runs none of it yet (R3). The daemon streams and persists provider-reported cache counters. |
| Desk | Not built; a parallel session is building the first UI. June presents as a plain machine: a clean full-screen stage and a rail of small instruments and controls, the light among them (`research/screen-division/`). The desk scene is parked as U4 (founder, 2026-12-13). Renderer open: egui with egui-wgpu (founder's leaning) or lab 011. |
| Repo | Rust-only since E0 (2026-12-12): seven crates, 83 locked packages (473 before E0), privacy check on Node built-ins. Since 2026-12-13: Rust 1.95.0 pinned in `rust-toolchain.toml`, edition 2024, workspace lints with unsafe code forbidden, and `cargo deny check` in CI, which since G1 fails on a second version of a crate. The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

Binding founder decisions: chat-first, with an optional task on a thread,
and synthetic routines as the first tests; a library node is a `SKILL.md`
with a `node.json` beside it, and the harness, not the loop, owns context
assembly, skills, tool loading and policy (2026-12-14). June leads the
conversation and delegates to specialist hosts, Ludwig for CAD and
Confustudio for audio, each usable with AI off; the replays may change
those repositories, but nothing is pushed there without asking
(2026-12-15). The founder's ideas of 2026-12-15 wait on question 9.

Next: the slices below, in order.

### Landed

One commit each; the tests are the evidence and the
[harness contracts](docs/harness-development.md) hold the detail.

| Slice | Proof (2026-12-15) |
| --- | --- |
| **H1** Node spec and library | Six synthetic nodes load in every file order; each graph, step and template error has a vector; a 20,000-node chain loads without recursion. |
| **H2** Compile | Load order does not change the prompt ID and a rule edit does; tools whose effects exceed the caveats are never offered; the bills procedure never reaches the payment tool. |
| **H3** Task reducer | An empty calendar ends `silent` with no model step; a failed check leaves the task open; `resume` closes dispatched calls as interrupted. |
| **R0** Driver | Group commit: the brief completes in five syncs, the quiet case in three; a failed commit runs nothing and resumes `interrupted`; abort closes a hung call at the grace deadline. |
| **G1, G2** Dependencies | A second crate version fails `cargo deny`; own code replaced `uuid`, `futures-util`, `hyper-util` and `time`, from 106 packages to 83. |
| **G3** Gate time bound | Each CI job has a `timeout-minutes` of about twice its slowest of the last ten green runs (2026-12-16): privacy and deny 1 minute (15 and 18 s), rust 5 minutes (2 m 26 s on Windows). |
| **G4** Crate labels | Every crate has a one-line `description` and an agora `layer` in `cargo metadata`; no crate depends on a higher layer: core and protocol 1, llm 2, agent and harness 3, runtime 4, daemon 6 (`kind = "machine"`). Three crates span layers and could split when a user needs one part alone: core holds layer 0 canonical JSON and ids beside its formats; llm holds the stream vocabulary (1) beside its codecs; harness holds node formats (1) and the MCP codec (2) beside the reducer and script VM. |
| **S1** Split the task reducer | `task.rs` became `task/` (types and `step`, data steps, model step with park and checks, resume, tests by topic) and the driver tests one file per slice; every file is under 400 lines. The same 104 test names pass; the moved lines differ only by formatting and `pub(super)`. |
| **E4b** Usage and budget (2026-12-16) | 600 in and 50 out under a 1000-token budget runs the tool and sends no second request, ending open `budget: tokens`; a reported zero continues and a missing count ends `unmetered`; a priced route with no money sends nothing, and 150 spent plus a 10 floor passes 160 and stops at 159; a stale re-inspection under one turn sends nothing; requests record `[false, true]` for extending the prefix, and compacted history, system, model, tools or output limit never extend it. Wall time is the remaining part. |
| **R1** Journal file | 47 fixture lines pin format 1; a cut at any byte keeps every earlier group; a damaged line fails closed; a second writer is refused. |
| **R2** Receipt gate | Every request has its receipt first; journal, receipt, refusal and provider failures are four distinct results. |
| **X1a** Approval park | `Parked` commits before the preview shows and `Decided` before the host commits; a changed target gets one re-inspection and a second change ends `stale`. |
| **X1b** Specialist replays | Ludwig and Confustudio previews run through the driver with no June type change; a reopened Confustudio project needs a host-session check as well as the revision. |
| **E4a** Tool dispatch | Every driver test runs its tools through `Tools`; a failed `Dispatched` commit hands it no call; a grant withdrawn after compile is refused before the tool runs. |

### Next, in order

One commit each, with the gate green and CI watched. A slice is one step:
its types and test first, then `cargo check -p` and `cargo test -p <crate>
<name> -q` while building, the gate once at the end, push on green. Read by
address (`grep -n`, then a line range); keep files under about 400 lines and
split one that keeps being re-read.

| Slice | Work | Done when |
| --- | --- | --- |
| **E4b** Wall time | The task ends at the node's `wall_s` from its start: running model and tool work is cancelled as on abort, and no further request is sent. The driver holds the deadline beside the grace window. Last part of the cross-run budget (M3) before any live loop. | A task past its wall time ends open `budget: wall` after the grace window, sends nothing more, and a parked preview still waits for its decision. |
| **R3** Daemon owner | The daemon owns one driver per conversation: the journal file in the vault, its receipt log behind the gate, the local provider as the model port and `Tools` with synthetic executors; a second owner of the same conversation is refused. Every slice since E2 runs only against fakes, and a real model finds what fakes hide: sloppy arguments, slow first tokens, cut streams. | An ignored live test runs the morning brief on qwen3 8B through the daemon with a verified receipt for each request; a daemon killed mid-run resumes the task `interrupted` and repeats no call; a second owner is refused. |
| **E4c** Script tool | A `script` tool runs `script::Vm` over the granted read-only tools. Each yielded call goes through `Tools`, grant check included; only the returned value reaches the model, and the subcalls with their provenance go to the result's details. Write subcalls wait for a use. | A branch-and-loop script over the agenda returns what direct calls return; exhausted fuel, the call limit, a write or ungranted tool and an oversized value each end in an error result with no further subcall. |
| **E4d** Foreground compaction | Before a request that would not fit, first clear old tool result bodies and keep their references. If it still does not fit, ask for one bounded summary of the prefix through the gate, record it with its sources and prompt identity, and continue from the summary and the unchanged recent suffix. Needs a `june-agent` run that starts from a summary. | The compaction row of [capability wiring](docs/harness-development.md#capability-wiring); a request that fits after clearing makes no summary call. |
| **E4e** MCP over stdio | First an `Env` process port in `june-runtime`, since processes go through it. Then one child per configured server: argv only, an environment allowlist, newline-delimited JSON on stdin and stdout, stderr dropped, one request in flight. Bound message bytes, list pages, tool count and time; a timeout kills the child and the next call starts a new one. Configuration pins each tool's alias, remote name, effects and schema hash; a tool is offered only while `tools/list` matches its pin. Results carry external provenance. Last because it is the largest surface and the first child process. | The test binary, run as an agenda server, lists, binds and answers through `Tools`. A repeated cursor, a wrong id, an oversized line, a changed schema, a timeout, `input_required` and a revoked grant each give a typed failure; a stopped server is refused as unreachable, apart from a withdrawn grant; the server sees zero calls on an append or receipt failure; June's environment does not reach the child. |

Calls run one at a time until a measured latency asks for parallel reads.
Before a specialist node is tracked, the closed `data` caveat needs a class
for host documents (X1b). The child's network access is not enforced until
the first sandbox target in [alignment](docs/alignment.md) lands; warm and
cold first-token latency stays a lab measurement.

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
| **E3** `june-runtime` | Landed: driver, task checkpoint, JSONL journal with one writer and torn-tail repair, receipt gate (R0-R2). R3 adds the daemon owner and E4e the `Env` process port. Remaining: protocol v1 projects committed items and resumes by sequence; receipts v2 keep metadata, a per-item salted payload binding and tombstones; journal text lives in deletable segments. | Failed append stops dispatch. Crash recovery shows committed items, reconciles or surfaces uncertain writes, and repeats no turn. Fake receivers see receipts before requests. Erasing payloads preserves verification, including v1 chains. |
| **E4** Capability wiring | E4a-E4e above. | Each slice's test, and a comparison of total cost, cache use and time per verified result. |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token, which comes later. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron in the user's time zone, read from the system zone database by June's own TZif reader; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold. |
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
- **Default tools, skill packs and loading modes** are chosen with the
  founder. The engine can exercise its mechanisms with synthetic tools,
  explicit skills and a bounded host before picking what ships.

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
3. Production loop defaults: choose the turn limit, abort grace, and retry
   policy after measuring fixture rounds and host cancellation. E3 uses
   explicit fixture limits and tests that each actual send has a receipt.
4. The first benchmark: synthetic routines come first (2026-12-14). Later,
   five tasks you actually repeat in life and work, each with how often,
   which apps or data it touches, and what "done" means. Real data stays
   in `lab/private/`; tests use synthetic copies.
5. Autonomy: once you approve a procedure, may June run it unattended up to
   the outbox, with you approving only what leaves the Mac?
6. Screen division (`research/screen-division/`): are the stage panes and
   rail cells enough for your tasks, and which playful controls do you
   want; the rail along the bottom or a side; does June announce a new
   layout or just make it; the light's colour (a warm black-body range,
   not HAL's red) and whether it ever grows beyond the rail lamp.
7. Instruction graph (`research/harness-workshop/r3-instruction-graph.md`):
   linked Markdown nodes from core to task, model overlays, and tests that
   prune rules a newer model no longer needs. The format is answered
   (2026-12-14: `SKILL.md` plus `node.json`). Who writes library nodes?
8. Mail and models (round 2): may a cloud model ever read mail? May June
   pull qwen3.5:9b and gemma4:12b (6-8 GB each) and re-pull gemma4:e4b and
   e2b?
9. The ideas of 2026-12-15 (lab 025): which enter the sequence, and when.
   Three need an answer first. A sentiment and room detector conflicts with
   the decision that health stays non-medical and with the EU AI Act limits
   on emotion recognition. "Western behaviour borders" and "loyalty to the
   owner" need wording and an order against safety. The lens, its closing
   mechanism and a colourful terminal reverse parts of the 2026-12-13 desk
   direction. The user's clock is engineering and joins E6.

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
