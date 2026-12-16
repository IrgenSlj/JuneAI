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
| Engine | The daemon serves the vault, streams a local-model chat turn with label, preflight receipt and durable save, and verifies receipts (R0, R1). Provider streams go through `june-llm`, with HTTPS, Keychain keys, model listing and refusals (E1a-b); a real Ollama turn leaves a verified receipt. `june-agent` holds the tool loop and argument validation (E2, 2026-12-12); since R3 the daemon runs it in a task's model step. Since 2026-12-14 `june-protocol` holds the client contract (items, events, cues, method names) and `june-harness` the skill front matter, model profiles and tool loading plan. |
| Harness | The pure crate holds node manifests and their library, the compiler, the task reducer, scoped tool selection, prompt identity, compaction with source references, an MCP wire codec and a bounded tool scripting VM. `june-runtime` drives tasks with group commit into a JSONL journal, gates each model request on a receipt bound under its conversation's salt, parks a task on a host preview, routes tool calls through a grant check, runs `script` programs and pinned MCP tools, and fits each request to its context limit. The daemon starts, streams (items, live text, cues over SSE) and interrupts tasks compiled from the vault's `skills/`, and persists provider-reported cache counters; `june chat` holds one conversation in the terminal (P1b). One daemon per vault: an OS lock refuses a second (P1c). |
| Desk | Not built. Renderer: egui with egui-wgpu (founder, 2026-12-16). Design round 5 closed on 2026-12-16 with one complete design file (lab 030): the eye merges with its ground and keeps its mechanism down to 54 px, the iris carries all colour at 3:1, 86 palette colours pass 1,860 contrast pairs, one tile grammar serves rail and panes, June places the rail on any edge, and night, the console, multitask and share are moments. `june-screen` holds the round 2 eye model, OKLab colour, contrast and the lens spring (U0a, U0b). The desk scene and Telegram come last. |
| Repo | Rust-only since E0 (2026-12-12): eight crates, 84 locked packages (473 before E0), privacy check on Node built-ins. Since 2026-12-13: Rust 1.95.0 pinned in `rust-toolchain.toml`, edition 2024, workspace lints with unsafe code forbidden, and `cargo deny check` in CI, which since G1 fails on a second version of a crate. The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

Binding founder decisions: chat-first, with an optional task on a thread,
and synthetic routines as the first tests; a library node is a `SKILL.md`
with a `node.json` beside it, and the harness, not the loop, owns context
assembly, skills, tool loading and policy (2026-12-14). June leads the
conversation and delegates to specialist hosts, Ludwig for CAD and
Confustudio for audio, each usable with AI off; the replays may change
those repositories, but nothing is pushed there without asking
(2026-12-15). The founder's UI ideas of 2026-12-15 went to Claude Design
round 3 (2026-12-16), and round 4 came back the same day (lab 027); two
others wait on question 8. The founder's review of 2026-12-16 made colour
the everyday look and black a moment (product decisions), and sent the
eye's colour, the logo's sun, the palette's contrast and one look for every
screen to round 5 (labs 028, 029). Round 5 closed the same night (lab 030):
the eye merges with its ground except the iris and keeps its mechanism;
the founder kept the dark dawn sun and the dark daytime irises, chose the
pure model before the window, and asked for platform defaults on small UI
choices until later UI studies.

The founder's first preview is `june chat --vault DIR`, on Ollama
qwen3 8B by default (P1b).

Next: the slices below, in order: the desk's pure model, its first
window, then the readable record.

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
| **E4e** MCP over stdio (2026-12-16) | Against its test binary as an agenda server, a task calls a pinned tool through the driver and records the reply as the server's external data; the write tool beyond the caveats is never offered. A changed schema or unlisted tool is never called; paging, size, id and timeout faults fail typed and end the child; a revoked grant or failed `Dispatched` append leaves the server with zero calls; only variables June holds reach the child. |
| **E3a** Item projection (2026-12-16) | Every prefix of a two-task journal projects to a prefix of the whole, and a client resuming after its last seq holds the same items; a call cut mid-run shows interrupted after `resume`; the format-1 fixture projects to its pinned `v1.events.jsonl`. |
| **E3b** Events over SSE (2026-12-16) | A client dropped mid-task reconnects with its last id and receives each committed event once, in order; a wrong token gets 401 and a foreign Host 403; a torn tail is never read. |
| **E3c** Tasks over HTTP (2026-12-16) | A task started against a held fake upstream shows the request, then the reply; a second start while it runs gets 409; an unknown target gets 400 and writes no journal; the one receipt verifies. |
| **E3d1** Interrupt (2026-12-16) | An interrupt while a fake upstream holds a reply open ends the task with one aborted reply and `Run(Aborted)`, and the next start is accepted within a few milliseconds. |
| **U0a** Eye model (2026-12-16) | `june-screen`, 16 tests: each spring channel within 2% at its settle time without overshoot; gaze peaks at 1.07 to 1.09 at 1 and 16 ms ticks; blinks at least 1.2 s apart over 40 seeds, which fails with the floor removed; every cue maps as tabled. An hour-long servo tick went from 98 ms to 12 µs. |
| **U0b** Colour (2026-12-16) | `june-screen::colour`, 7 tests: the sRGB primaries land on the published OKLab values within 5e-4; 4,096 grid colours round-trip exactly; black and white mix to `#636363`, which an sRGB mix fails; `#767676` passes 4.5:1 on white and `#777777` does not; each lens channel follows the closed-form spring within 1e-9 at 1 and 16 ms ticks with no overshoot; a new surface mid-move moves under 0.02 a frame; reduce motion cuts. |
| **P1a** Conversation history (2026-12-16) | With `"continue": true` a second turn over HTTP sends the first turn and its reply upstream and both receipts verify; ignoring the flag fails it; a task on another node is left out; a malformed flag is a 400. |
| **P1b** Chat preview (2026-12-16) | Against a scripted upstream `june chat` prints the prompt, `· thinking` and the streamed reply, and the second request carries user, assistant, user, which fails with `continue` off. A stop mid-reply ends the task open `Aborted`, which fails with the interrupt removed. Live on qwen3 8B the second turn answered from the first and both receipts verify. |
| **P1c** Vault lock (2026-12-16) | A daemon holds an OS lock on the vault's `.june/daemon.lock`. With two daemons on one vault, in one process or as two, the second is refused in plain words: `june serve` and `june chat` exit with it, and an open gets 409. The first keeps serving. A close, a vault switch or a kill frees the vault, and a missing remembered vault is not recreated. Without the lock three of the four tests fail. |
| **E3f** Receipts v2 (2026-12-16) | The RFC 4231 cases pass; a salted line continues the format 1 fixture chain to five verified receipts. In the daemon the unsalted hash appears nowhere, the chain verifies with the salt deleted, and a fresh salt does not reproduce the old MAC; dropping the salt write fails the binding test. |
| **E3e** Task cues (2026-12-16) | Over HTTP a client sees thinking after the person's message, the live reply, then idle; an interrupted task ends idle. The projection test orders cues across a two-call batch, a declined preview and failed checks; the pinned events fixture gains 23 cue lines and keeps every other; dropping the end cue fails six tests. |
| **E3d2** Live text (2026-12-16) | Against a staged fake upstream a client sees the live item and an append before the reply commits, then its removal and the committed reply; a client back mid-reply gets the whole text, one that comes later only committed items. Applying the live events then the next record holds the same items as the committed records alone, for three endings. |
| **E4d** Foreground compaction (2026-12-16) | A request that fits after clearing old results makes no summary call; two summaries never rewrite each other; the record rebuilds the request sent; abort mid-summary records none; a summary that spends the budget is kept and nothing more is sent; removing the user-message stop fails a test. The journal fixture pins both entries. |
| **E4c** Script tool (2026-12-16) | A three-day branch-and-loop program over the agenda returns the total that three direct calls give, with the same arguments, subcall ids under the script's call and each subcall in the details; the program fits the schema offered to the model. Exhausted fuel, the call cap (5 calls seen), a write tool, a withdrawn grant, a 20 KB value and a non-program each end `Script stopped` with no further subcall. Budget deduction from the task is left for when a node grants `script`. |
| **R3** Daemon owner (2026-12-16) | A second owner of a conversation is refused; each request's receipt is durable before it leaves, hashes the exact body, and the log verifies. A child process killed during its model call resumes `interrupted` on reopen, with one receipt before and after and no tool run again. Live on qwen3 8B: one request of 386 input tokens, 9 to 25 s; the brief completed in 2 of 3 runs once the node asked for IDs in square brackets, and the third cited one event. |
| **E4b** Usage and budget (2026-12-16) | 600 in and 50 out under a 1000-token budget runs the tool and sends no second request, ending `budget: tokens`; a missing count ends `unmetered`; a priced route with no money sends nothing; a hung data call ends `budget: wall` at the wall time plus the grace window; a preview parked past it still waits. |
| **R1** Journal file | 43 fixture lines pin format 1; a cut at any byte keeps every earlier group; a damaged line fails closed; a second writer is refused. |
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
| **U0e1** Eleven states | `june-screen`'s seven round 2 states become round 4's eleven (idle, listening, thinking, working, waiting, held, error, quiet, confident, privacy, sleep) with the design file's values, entry rules and counts. Cues map per its `eye.triggers`. A passing check gives a new cue, `passed`, from `Record::Checked`, and the eye shows confident for 0.9 s, then the state before it; privacy and sleep are the desk's own inputs. | Every cue and the two desk inputs map as tabled; confident returns after 0.9 s; a projection test sees `passed` after a passing check and none after a failing one; the pinned events fixture gains only `passed` lines. |
| **U0d** Palette | `june-screen::palette`: the design file's colours with their OKLCH values, and per family the role colours screens use (ground, tile, ink, secondary ink, accent, accent 2, cool, held, now). Secondary ink is solved per tile: the largest OKLab mix of ink toward the tile, up to 0.38, that keeps 4.5:1; meaning colours are fitted by lightness only. | Each hex matches its OKLCH within 0.002; every role pair meets its WCAG 2.x ratio (text 4.5:1, large text and graphics 3:1) in every family; with a fixed 0.38 mix smoked amber fails, as lab 028 measured. |
| **U0e2** Iris and relief | The merge as lightness steps on the ground with the design file's headroom; the iris's three bands and its 44 colour sets (11 states, 4 families); the ladder: full relief and the heptagonal aperture from 512 to 54 px, then relief `smoothstep(20, 54, px)` and sun `1 − smoothstep(24, 48, px)`; the ring at least 5.5 px wide. | For every state and family the ring keeps 3:1 against each colour it touches; no iris colour is white (OKLab chroma under 0.07) or red (hue outside 47–328°); the merge never moves hue; relief and sun match the ladder table at 512, 54, 40, 32, 24 and 20 px. |
| **U0g** Rail placement | June's rules for the rail's edge as a pure function of the screen and the content; the minimum stage (80 × 24 cells); the short-edge drop order and the fold to the eye alone; the move guard (content changed, no input, 2 minutes apart, pinned edge, no repeat after an undo); the layout history with undo. Platform defaults until UI studies: Cmd+Z or the cue undoes, the cue shows 10 s, a side rail takes the leading edge. | Each rule has a fixture; no placement leaves less than the minimum stage on any screen from 720 × 432 px up; a change and its undo restore the layout exactly; a move within 2 minutes, during input or off a pinned edge is refused. |
| **U0c** First window | `crates/june-desk`: egui with egui-wgpu, one window: the stage in one family, the rail as a row of tiles in the grammar, and the eye from `june-screen` in a first wgpu shader with the merge and the iris, fed by a recorded event stream or a running daemon. | The eye follows every cue of a recorded stream; idle CPU is 0.0% over 60 s once settled and while hidden; at 54 and 512 px on two grounds the shader is within one 8-bit step of the design's reference renderer, measured in lab; first frame time and the package count are recorded in [rust.md](docs/rust.md); the founder sees it on a real screen. |
| **P1d** Readable record | Tasks write the thread Markdown of their visible turns, as the legacy turn does: today the task path, `june chat` included, writes only `journals/<id>.jsonl`, against "Markdown threads stay the readable record". `june chat --resume` continues the vault's last conversation; today every run starts a new one. | After a two-turn `june chat` the thread file parses and holds both turns, its ids and receipt hashes match the journal, and deleting `.june/` loses nothing; `--resume` sends the earlier turns, and fails without it. |
| **M1** Local model choice | `/research` the smallest local model whose tool calling and skill loading come close enough to the frontier pattern to judge the harness, in 32 GB shared with parallel sessions; reuse labs 013 and 018. The harness's ceiling is judged on a frontier model through the API-key route. | A ranked short list with sizes and measured tool-call results on the brief and the chat node; the founder approves any pull. |
| **E3g** Erasure | Deleting a conversation crypto-shreds, then tombstones it (alignment L3, `research/harness-infra/q3-storage.md`): remove its salt, its journal and its thread Markdown, then append a tombstone receipt naming it. Check the `.june/` state for leftover text first. | The chain still verifies, v1 chains included; nothing of the conversation's text remains in the vault outside rebuildable state; its receipts can no longer be matched to the deleted bodies. |
| **P1e** One turn path | Retire the legacy streamed turn (`send_turn` in `chat.rs`, the TypeScript-parity path) once P1d gives tasks the readable record; move its tests to the task path. | The daemon has one model-turn path; every former turn test passes through tasks; `chat.rs` is under 400 lines. |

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
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama first; Mistral and OpenAI share it) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. In the daemon: HTTPS with rustls and ring, the Anthropic key in the Keychain, and chat through the codecs. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; a real Anthropic turn and a real Ollama turn each leave a verified receipt; daemon tests green. |
| **E2** `june-agent` loop | E2a: entries; `Run::step` with the inputs and effects in [architecture](docs/architecture.md#the-loop-june-agent); call ids June owns; request building; resume; concurrency from declared effects; steering, follow-ups, abort and an optional turn limit; outcomes. E2b: argument validation with our JSON Schema subset. | Faux-provider runs: a call then an answer; read-only calls run together and results keep model order; a call with effects runs alone; a cut reply runs no tools; the turn limit ends `budget` with no extra call; steering lands after the batch; abort keeps results that report in the grace window. Property tests over random runs: every call has exactly one result, ids are unique, and every prefix of the entries resumes to a provider-valid transcript ending `interrupted`. A live multi-round run against qwen3 8B in Ollama. |
| **E3** `june-runtime` | Landed: R0-R3 and E3a-E3f. Remaining: tombstones (E3g); journal text lives in deletable segments. | Failed append stops dispatch. Crash recovery shows committed items, reconciles or surfaces uncertain writes, and repeats no turn. Fake receivers see receipts before requests. Erasing payloads preserves verification, including v1 chains. |
| **E4** Capability wiring | E4a-E4e landed. Remaining: the comparison below, run in `lab/` on the local model. | Each slice's test, and a comparison of total cost, cache use and time per verified result. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron in the user's time zone, read from the system zone database by June's own TZif reader; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. An approved procedure runs unattended up to the outbox. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold; an unattended run's send waits in the outbox. |
| **E7** Sandbox v0 | Lab 010: VM, recording proxy, mail fake; the four first targets in [alignment.md](docs/alignment.md). | Each target has a run with counts in `lab/private/sandbox-runs/` and a register update. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Screen and eye | egui with egui-wgpu (founder, 2026-12-16), the eye and the styles as our own wgpu shaders. `june-screen` (pure) holds the eye's model, colour, the layout solver and the style catalogue; `crates/june-desk` draws them. Built from the founder's comments of 2026-12-15 and 2026-12-16 and Claude Design rounds 3 to 5 (labs 026 to 030). Frozen in round 4: the eleven states, controls and motion; the glint; the lens spring; the 2 s family cross-fade that waits 1.5 s after a key; tile glaze and grain; pane rules; the logo's motion. Round 5 adds the merge, the iris, the palette, the rail and the moments as data with a reference renderer. Slices: U0a and U0b landed; U0e1, U0d, U0e2 and U0g build the model, U0c the first window, U0f the moments. | The founder approves the look on a real screen; idle CPU is zero when the desk is hidden or settled; the eye never shows a state the task is not in; the solver tiles the grid exactly and keeps every minimum on all fixtures, with the rail on any edge; a layout June changes comes back with one undo; the dependency cost is recorded in [rust.md](docs/rust.md). |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Console: a terminal view of the event stream, cues, receipts and the journal's tail, for debugging June; it reads protocol v1 and needs no engine change. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the console and the period screens uses seven-segment or LCD looks. |
| **U1** Conversation | The desk attaches to or starts the daemon and speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer; a first-run notice and a persistent AI marker (Art. 50(1)); a visible thinking state, since local reasoning models can think for a minute before the first word (qwen3 8B, 2026-12-12). Before E3 lands it runs against recorded event streams. A daemon the desk starts must outlive its parent closing stdout: today a print to a closed pipe panics it (exit 101, found in P1c). | A faux-provider run with tools renders end to end; a reconnect resumes without gaps. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Models and keys, routines list and budgets; Telegram pairing comes with E5. | A new user reaches a first answer without a terminal. |

### Last

Telegram and the desk scene come after everything above (founder, 2026-12-16).

| Slice | Work | Done when |
| --- | --- | --- |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token, which comes later. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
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
- **Approved procedures run unattended up to the outbox** (founder,
  2026-12-16). Once the person approves a procedure, June runs it alone;
  whatever it would send, post, pay or delete outside June waits in the
  outbox for the person.
- **Full capability first, locks from evidence.** Every seam is in the
  [alignment register](docs/alignment.md); locks turn on after sandbox runs.
- **General audience.** Students and young professionals building healthy
  routines around busy agendas. Coding is one skill pack among many.
- **Reusable engine and independent specialist hosts.** June coordinates
  the work. Ludwig and Confustudio supply their own tools, approvals,
  document authority and deterministic workflows. Qualify reuse of the
  pure crates in the lab and keep the client protocol available as a
  separate integration path.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12),
  drawn with egui and egui-wgpu, as in the sister apps (2026-12-16).
- **Colour by default, black for moments** (founder, 2026-12-16). The
  eye, in many colours, is the central element, and the logo's sun is its
  iris. Every screen shares one look in lively palette colour, with some
  terminal or ASCII touches. Night (the black eye), the console for
  debugging June, the split stage and the period screens as share filters
  or a chosen look are moments with a trigger.
- **The eye merges, the iris speaks** (founder, 2026-12-16). The whole eye
  takes the colour of its ground and keeps its texture, shadow and
  realism; housing, blades and rail take any palette colour. Only the
  iris carries colour and state. The old styles (plain, riso, dusk, tiles)
  are out with their colours, and the palette starts fresh; the period
  screens and a few basic terminal displays stay, in their own colours.
  The merge changes colour, never mechanism: the controls, motion,
  housing, seven blades and heptagonal aperture stay and keep working
  down to the rail's 54 px; only below it does the eye become the
  logo's sun (founder, 2026-12-16).
- **June arranges the screen** (founder, 2026-12-16). June places the rail
  on any edge to suit the screen and its content, and changes a layout
  without asking, with a visible cue; one key or tap puts it back.
- **Platform defaults for small UI choices** (founder, 2026-12-16): keys,
  timings, default sides and themes follow common practice until the
  founder's UI studies. Round 5's dawn and dusk sun stays a dark iris, and
  the daytime irises stay dark rings, since a glowing one fails 3:1 there.
- **An accessible palette.** Text keeps WCAG 2.x 4.5:1 against its surface,
  large text and graphics 3:1, in every family, checked by a test (U0d).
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

CI runs on the toolchain pinned in `rust-toolchain.toml`, so local and CI
lints match. A toolchain bump is its own commit. A push runs Linux; pull
requests, the weekly run and `gh workflow run check` add macOS and Windows.
Watch the CI run after every push before calling a slice done, and run all
three by hand after a slice that touches files, locks or processes:
Windows locks are mandatory and stop readers too.

## Open questions for the founder

1. Health wording: "otherwise we should look for chip's medical wording".
   Which product's wording did "chip's" mean?
2. Production loop defaults: choose the turn limit, abort grace, and retry
   policy after measuring fixture rounds and host cancellation. E3 uses
   explicit fixture limits and tests that each actual send has a receipt.
3. The first benchmark: synthetic routines come first (2026-12-14). Later,
   five tasks you actually repeat in life and work, each with how often,
   which apps or data it touches, and what "done" means. Real data stays
   in `lab/private/`; tests use synthetic copies.
4. Instruction graph (`research/harness-workshop/r3-instruction-graph.md`):
   linked Markdown nodes from core to task, model overlays, and tests that
   prune rules a newer model no longer needs. The format is answered
   (2026-12-14: `SKILL.md` plus `node.json`). Who writes library nodes?
5. Mail: may a cloud model ever read mail? Model pulls wait for M1.
6. The ideas of 2026-12-15 (lab 025): the UI items went to Claude Design
   round 3. Two need an answer first. A sentiment and room detector
   conflicts with the decision that health stays non-medical and with the
   EU AI Act limits on emotion recognition. "Western behaviour borders" and
   "loyalty to the owner" need wording and an order against safety. The
   user's clock is engineering and joins E6.

Waiting on the founder, later:

- The Anthropic key (`june key set anthropic`), which closes E1 with a
  real Anthropic turn.
- The Telegram bot token from BotFather, needed at E5.

Brainstorms the founder will lead, later:

- Tools, skills and loading modes.
- Fonts, all together; OFL only (2026-12-16), with round 5's teletext
  font and font review questions.
- The main pages and which personal cell ships first, once June's use of
  the screen shows what it needs (2026-12-16).
- SQLite for recall (frozen until then).
- TLS crypto: ring stays; aws-lc-rs adds post-quantum key exchange
  (X25519MLKEM768) for 8 more packages and 0.5 MB, measured 2026-12-12.
- The business model (lab 003).
