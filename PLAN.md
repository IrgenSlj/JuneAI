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
| Harness | The pure crate holds node manifests and their library, the compiler, the task reducer, scoped tool selection, prompt identity, compaction with source references, an MCP wire codec and a bounded tool scripting VM. `june-runtime` drives tasks with group commit into a JSONL journal, gates each model request on a receipt bound under its conversation's salt, parks a task on a host preview, routes tool calls through a grant check, runs `script` programs and pinned MCP tools, and fits each request to its context limit. The daemon starts, streams (items, live text, cues over SSE) and interrupts tasks compiled from the vault's `skills/`, and persists provider-reported cache counters; `june chat` holds one conversation in the terminal (P1b) and with `--resume` continues the last; tasks write the thread Markdown of their visible turns (P1d). One daemon per vault: an OS lock refuses a second (P1c). |
| Desk | `june-desk` opens one window (U0c1): the stage, the rail's tiles and the eye in a first shader, fed by a recorded protocol v1 stream; attaching to the daemon is U1. Renderer: egui with egui-wgpu (founder, 2026-12-16). Design round 5's complete design file (lab 030) settles the look; [the desk](docs/architecture.md#the-desk) maps it to the loop. `june-screen` holds the eye, colour, palette, iris and rail placement. The desk scene and Telegram come last. |
| Repo | Rust-only since E0 (2026-12-12): nine crates, 330 locked packages since the desk's window stack (84 before U0c1, 473 before E0), privacy check on Node built-ins. Since 2026-12-13: Rust 1.95.0 pinned in `rust-toolchain.toml`, edition 2024, workspace lints with unsafe code forbidden, and `cargo deny check` in CI, which checks duplicate versions against named exceptions in `deny.toml`. The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

**Scheduled tasks.** At, every and numeric cron share the same task owner.
The clock adapter reads named system time zones on Unix. Continue with
E6a3 once shared task preparation can supply each routine's permissions,
pre-check and budget. The daemon still needs a wake loop and a durable
erasure fence before routines can run unattended.

**Continue with P1e** in [Next, in order](#next-in-order). The endpoints
share a conversation reservation. The task path can already continue a
Markdown-only thread or branch on the local chat route. Reconcile
corrections to journal-linked turns next. Then route legacy
`POST /turns` through task preparation with its preview and streaming
frames intact.
The terminal preview is `june chat --vault DIR`. Use `--resume` for the
last conversation and `--thinking default` for the provider's own setting.

**Approved direction, 2026-12-18.** One June, one conversation owner and
one reusable Rust engine. [Agent profiles](docs/harness-development.md#agent-profiles)
are ways to work with June. Keep the requested procedure as the target.
[Context selection](docs/harness-development.md#continuation-and-recovery)
decides which earlier work a model may see. The same task path must serve
chat, routines and specialist requests. Keep the nine crates.

**Current gaps.** HTTP still has two turn paths. Task start supplies empty
tool and check registries, no context limit and an unpriced meter. History
matches the target alone. Profiles, permission-aware continuation and
host commits through the daemon remain planned. See the [integration
contract](docs/harness-development.md#starting-a-task).

Chat comes first, with optional tasks on a thread. Test with synthetic
routines. Ludwig and Confustudio retain their own writers and work with AI
off. Ask before pushing to either repository. U0c2 follows E6a, measured
against the design hues with `--spectrum`. Question 6 stays open.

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
| **G3** Gate time bound | Each CI job has a `timeout-minutes` of about twice its slowest of the last ten green runs (2026-12-16): privacy and deny 1 minute (15 and 18 s), rust 5 minutes (2 m 26 s on Windows), 12 since the desk's window stack (U0c1) until ten runs reset it. |
| **G4** Crate labels | Every crate has a one-line `description` and an agora `layer` in `cargo metadata`; no crate depends on a higher layer: core and protocol 1, llm 2, agent and harness 3, runtime 4, daemon 6 (`kind = "machine"`). Three crates span layers and could split when a user needs one part alone: core holds layer 0 canonical JSON and ids beside its formats; llm holds the stream vocabulary (1) beside its codecs; harness holds node formats (1) and the MCP codec (2) beside the reducer and script VM. |
| **S1** Split the task reducer | `task.rs` became `task/` (types and `step`, data steps, model step with park and checks, resume, tests by topic) and the driver tests one file per slice; every file is under 400 lines. The same 104 test names pass; the moved lines differ only by formatting and `pub(super)`. |
| **E4e** MCP over stdio (2026-12-16) | Against its test binary as an agenda server, a task calls a pinned tool through the driver and records the reply as the server's external data; the write tool beyond the caveats is never offered. A changed schema or unlisted tool is never called; paging, size, id and timeout faults fail typed and end the child; a revoked grant or failed `Dispatched` append leaves the server with zero calls; only variables June holds reach the child. |
| **E3a** Item projection (2026-12-16) | Every prefix of a two-task journal projects to a prefix of the whole, and a client resuming after its last seq holds the same items; a call cut mid-run shows interrupted after `resume`; the format-1 fixture projects to its pinned `v1.events.jsonl`. |
| **E3b** Events over SSE (2026-12-16) | A client dropped mid-task reconnects with its last id and receives each committed event once, in order; a wrong token gets 401 and a foreign Host 403; a torn tail is never read. |
| **E3c** Tasks over HTTP (2026-12-16) | A task started against a held fake upstream shows the request, then the reply; a second start while it runs gets 409; an unknown target gets 400 and writes no journal; the one receipt verifies. |
| **E3d1** Interrupt (2026-12-16) | An interrupt while a fake upstream holds a reply open ends the task with one aborted reply and `Run(Aborted)`, and the next start is accepted within a few milliseconds. |
| **U0a** Eye model (2026-12-16) | `june-screen`, 16 tests: each spring channel within 2% at its settle time without overshoot; gaze peaks at 1.07 to 1.09 at 1 and 16 ms ticks; blinks at least 1.2 s apart over 40 seeds, which fails with the floor removed; every cue maps as tabled. An hour-long servo tick went from 98 ms to 12 µs. |
| **U0b** Colour (2026-12-16) | `june-screen::colour`, 7 tests: the sRGB primaries land on the published OKLab values within 5e-4; 4,096 grid colours round-trip exactly; black and white mix to `#636363`, which an sRGB mix fails; `#767676` passes 4.5:1 on white and `#777777` does not; each lens channel follows the closed-form spring within 1e-9 at 1 and 16 ms ticks with no overshoot; a new surface mid-move moves under 0.02 a frame; reduce motion cuts. |
| **U0e1** Eleven states (2026-12-16) | `june-screen`, 23 eye tests: the eleven states carry round 5's values; every cue and desk input maps as tabled, sleep over privacy over typing over confident over the latest cue; confident gives way to the latest cue's state after 0.9 s, at once to waiting or error, and neither a replay nor a desk input shows it; working counts up to four tools; privacy, sleep and quiet close in their own times; a closed eye never blinks and keeps its own gaze; working beats 90 a minute. Removing any of eight such rules fails a test. |
| **U0d** Palette (2026-12-16) | `june-screen::palette`, 5 tests: all 86 colours within 0.002 of their OKLCH; in each family, ink, secondary ink and the five meaning colours as text, large text and graphics meet 4.5:1 or 3:1 on all 20 surfaces and chips (1,020 pairs); a fixed 0.38 secondary mix fails smoked amber. Neither ink nor paper reads on terracotta 5, which the design puts under the evening family's images, ASCII art and the person's messages, so terracotta 6 stands in until a UI study. Removing any of five rules fails a test. |
| **U0e2** Iris and relief (2026-12-16) | `june-screen::{relief, iris}`, 5 iris tests and 1 eye test: on all 13 grounds the eye may sit on (rail, ground, text and conversation in each family, graphite at night), every ring, and the collar in the four narrow states, keeps 3:1 against the six colours it touches (1,170 pairs, the touching colours equal to the design file's on lino and night ink); no iris colour leaves 47–328° or drops below chroma 0.07 where sRGB has more; the merge keeps the ground's hue exactly and stays in gamut; relief and sun match the ladder at 512, 54, 40, 32, 24 and 20 px; the ring is never under 5.5 px; the eye eases its iris over 0.8 s on a state or setting change. Removing any of eleven rules fails a test. The screensaver's sky grounds come with U0f. |
| **U0g** Rail placement (2026-12-16) | `june-screen::{rail, layout}`, 17 tests. June picks the bottom, the top under bottom controls, and the leading side for content that needs the height; only a side on screens wider than 2:1, only a row on portrait ones. On 5,780 screens from 720 × 432 px up, no edge leaves less than 80 × 24 cells and stage and rail tile the screen. A full row lands on the design file's columns. A short edge drops cells in order and keeps the eye and the layout cell. A screen too small for the edge folds the rail to the eye in that edge's corner. The guard refuses a move without a content change, during input, within 2 minutes, off a pinned edge, or repeating an undone move. A change and its undo restore the layout exactly, and a move's cue shows for 10 s. A catalog-1 `Layout` proposal (`{"rail": edge}`) passes the same rules or is refused with its reason. Width needs no flag, because a row keeps the full width. Removing any of 23 rules fails a test. |
| **U0c1** First window (2026-12-16) | `june-desk`, 8 tests, and 5 more in `june-screen` for black-body light, the eye's boxes and the placer. One window draws the stage in a family, the rail's tiles with the housing's lit and occluded edges, and the eye in a WGSL port of round 5's merge renderer without its blurs and ghosts; the eye glides between its rail cell, the corner and the centre in 450 ms, at most once in 3 s and never within 1.5 s of a key. A v1 recording moves the eye cue by cue; a passed check shows nothing when late or hidden. The shader validates under naga with the relief module's steps. On the founder's Mac, settled, the desk drew no frame for 63 s at 0% CPU; the breathing idle eye took 19% of a core at 120 Hz; the first frame took 151 to 155 ms in release, 394 ms on the first launch after a build. 330 locked packages, 191 to 197 built per target. Hidden is not yet measured. |
| **U0e3** Warm iris (2026-12-17) | `june-screen`, 1 new iris test and the eye test extended: by default every iris colour's hue lies in 47-100° at the design file's lightness, the design file's orange and yellow colours are kept exactly, and only listening, working and error move; the 3:1 ring check passes in both looks on all 13 grounds; without the warm rule the new test fails. `june-desk --spectrum` shows the design file's hues, and the desk now hands its `--family` to the eye, which before stayed in ceramic. |
| **M1** Local model choice (2026-12-17) | Five models through the brief, the loop's live test, lab 018's tool probe at 10 tools and two `june chat` turns (lab 033). qwen3:8b stays the default: the only one whose briefs are faithful, 5 of 6 complete with thinking on. qwen3.5:9b chooses tools best (20 of 20) but narrates actions that never ran and, thinking, runs past the brief's 60 s; qwen3.5:4b invents actions in every brief; llama3.2:3b fails the brief; qwen4 (36 GB) and qwen3-coder:30b exceed the memory; the gemma4 files on disk do not load. |
| **E6a2b** Time zones (2026-12-19) | Cron consumes readings from named Unix TZif zones. Fixtures cover 64-bit transitions, half-hour changes, partial minutes, corrupted tables and future rules. An installed-database probe checked 5,168 readings across 418 zones. Two explicitly unspecified readings were withheld and all 5,166 defined readings agreed with the independent reference. |
| **E6a2a** Cron selection (2026-12-19) | Numeric cron is compiled once and matches only the current local minute. Simulated leap dates, skipped and repeated minutes, and a half-hour offset pass. A cron wake runs the busy brief and the same slot from an elapsed schedule cannot repeat it. |
| **E6a1** Timed slots (2026-12-19) | Simulated at and every select one fresh slot, enforce active hours and skip expired slots. Seven empty agendas produce seven silent outcomes and zero model requests or receipts. The next busy slot produces one request and receipt. An existing journal, including an empty pre-start claim, consumes the slot across reopen. |
| **P1e2** Markdown opening context (2026-12-19) | Local chat tasks carry visible text from Markdown-only conversations and the copied prefix of a branch. The fake provider sees the prefix exactly once on each of two branch turns. The branch saves new turns even when its item numbers match the parent. The parent stays unchanged. |
| **P1e1** Shared turn admission (2026-12-19) | With either endpoint held at a staged provider, the competing endpoint returns 409 and the receipt chain has one attempt. Before the change the task endpoint accepted a second turn while the legacy endpoint was active. |
| **M1b** Thinking switch (2026-12-19) | Existing request bodies retain their fields when unset. HTTP task tests capture `reasoning_effort: "none"` when set on Ollama. Changing it breaks prefix eligibility. The synthetic read-only brief rejects the observed past-tense action claims. On qwen3:8b each setting passed 2 of 2 briefs and recalled the city in 2 of 2 chats. Thinking off took 2.1 s per brief and 1.72–2.00 s per two-turn chat. The provider default took 12.0–16.3 s and 11.80–12.48 s respectively. The CLI defaults to off for that route and model. This small trial does not measure other tasks. |
| **P1a** Conversation history (2026-12-16) | With `"continue": true` a second turn over HTTP sends the first turn and its reply upstream and both receipts verify; ignoring the flag fails it; a task on another node is left out; a malformed flag is a 400. |
| **P1b** Chat preview (2026-12-16) | Against a scripted upstream `june chat` prints the prompt, `· thinking` and the streamed reply, and the second request carries user, assistant, user, which fails with `continue` off. A stop mid-reply ends the task open `Aborted`, which fails with the interrupt removed. Live on qwen3 8B the second turn answered from the first and both receipts verify. |
| **P1c** Vault lock (2026-12-16) | A daemon holds an OS lock on the vault's `.june/daemon.lock`. With two daemons on one vault, in one process or as two, the second is refused in plain words: `june serve` and `june chat` exit with it, and an open gets 409. The first keeps serving. A close, a vault switch or a kill frees the vault, and a missing remembered vault is not recreated. Without the lock three of the four tests fail. |
| **P1d** Readable record (2026-12-16) | After a two-turn `june chat` against a scripted upstream the thread Markdown parses with both turns in order; each turn names its journal item, each reply the hash of the receipt for its request, and with `.june/` deleted the thread and the receipt chain still hold. The owner appends only the turns the thread lacks, so a thread behind after a crash catches up and edited turns keep their edits. `june chat --resume` picks the vault's last conversation: the next request carries user, assistant, user, and the console shows only the new reply. Dropping the receipt link fails the first test; dropping the stream's offset fails the second. A closing daemon stops its tasks and returns once each has written its thread: piped input to `june chat` on qwen3 8B lost the last exchange before. |
| **E3f** Receipts v2 (2026-12-16) | The RFC 4231 cases pass; a salted line continues the format 1 fixture chain to five verified receipts. In the daemon the unsalted hash appears nowhere, the chain verifies with the salt deleted, and a fresh salt does not reproduce the old MAC; dropping the salt write fails the binding test. |
| **E3e** Task cues (2026-12-16) | Over HTTP a client sees thinking after the person's message, the live reply, then idle; an interrupted task ends idle. The projection test orders cues across a two-call batch, a declined preview and failed checks; the pinned events fixture gains 23 cue lines and keeps every other; dropping the end cue fails six tests. |
| **E3h** Passed cue (2026-12-16) | A passing check projects to a `passed` cue and a failing one to none; the pinned events fixture gains that one line and keeps every other; without the projection arm both tests fail. The eye shows confident for 0.9 s on it, and `june chat` prints nothing for it. |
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

Commit and push each green step to main. Follow the [gate](#gate). A slice is one step:
its types and test first, then `cargo check -p` and `cargo test -p <crate>
<name> -q` while building, the gate once at the end, push on green. Read by
address (`grep -n`, then a line range); keep files under about 400 lines and
split one that keeps being re-read.

| Slice | Work | Done when |
| --- | --- | --- |
| **P1e** One turn path | Route legacy requests through task preparation and the conversation owner. Preserve the client contract and remove the second executor. Reconcile readable edits before continuation. | Former turn tests use tasks. Test a Markdown-only thread, a branch, a correction, refusal, interruption and failed receipt. Preview and actual context agree. One receipt per attempt. `chat.rs` under 400 lines. |
| **E3g** Erasure | Fence the conversation against new work, remove its salt, journal, Markdown and derived copies, then record a tombstone without recreating the salt. | Restart at every boundary. No stale text returns through resume, rebuild or client replay. The mixed chain verifies. Salt removal breaks v2 body matching. Existing v1 hashes remain unchanged. |
| **E4f** Capability catalog | Wire a synthetic agenda and checks into normal task start using [one catalog](docs/harness-development.md#starting-a-task). Keep the default vault tool-free. | CLI and direct HTTP exercise the same preparation and owner. Two events yield one checked brief, an empty agenda makes zero model calls, and a revoked grant reaches no tool. |
| **E4g** Model limits | Connect the selected model's measured context, output reservation and price to the compiler and meter. Check destination before sending. | Oversized requests compact or stop. Unknown price cannot pass a hard money limit. A disallowed destination, even for a summary, sees no request. |
| **E4** Cost comparison | Compare the same synthetic brief with and without capability wiring on the local default. Use the [evaluation rules](docs/harness-development.md#lab-to-engineering). | Record trials, failures, false claims, tokens, cache use, cold and warm time and cost per verified result by route. Decide what to keep. |
| **C1** Context records | Record the source scope, task and destination before dispatch. Support compatible default history and safe downgrade. | Existing journal fixtures read unchanged. An older reader refuses a protected history. A crash before commit sends nothing. |
| **C2** Continuation | Select complete permitted exchanges before compaction. Test alternating scopes A, B, A across restart. | The final A can reuse eligible A messages but sees no B data, including summaries. Cover source revocation, corrected and removed turns, legacy records and changed accounts. |
| **P2** Agent profiles | Compile two typed profile fixtures against one morning brief, using C2. Keep the profile separate from the model and procedure. | Same required steps, checks and silent case. A narrower profile loses access. A style edit preserves permissions. A missing required tool stops before inference. |
| **E6a3** Routine start | Wake approved routines through shared task preparation using the system clock adapter and the scheduled slot's owner. Keep grants and budgets current, and fence slot claims against erasure. | A quiet week makes zero model calls through the daemon. A restart cannot start the same slot again. An unattended action stops at the outbox. |

After E6a, resume U0c2. The remaining engine work includes E6 and E7.
Before enabling real writes, prove [approval recovery](docs/harness-development.md#persistence-and-adaptation)
through the daemon with a fake host (X2). Close discovery and readiness
coverage (E3i) before adding network adapters. Before untrusted process access, prove
the sandbox boundaries. Keep the [later options](#when-to-revisit) available.

Before tracking a specialist node, add a host document class to the
closed `data` caveat (X1b). Keep calls serial until measured latency
justifies parallel reads. Measure warm and cold first-token latency in
the lab.

E1 closes with a real Anthropic turn once the founder adds the key.

## Tracks

Engine first; the desk is built in parallel against the same protocol.
Each slice lands with its tests and updates [alignment.md](docs/alignment.md)
for every seam it touches.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama first; Mistral and OpenAI share it) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. In the daemon: HTTPS with rustls and ring, the Anthropic key in the Keychain, and chat through the codecs. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; a real Anthropic turn and a real Ollama turn each leave a verified receipt; daemon tests green. |
| **E2** `june-agent` loop | E2a: entries; `Run::step` with the inputs and effects in [architecture](docs/architecture.md#the-loop-june-agent); call ids June owns; request building; resume; concurrency from declared effects; steering, follow-ups, abort and an optional turn limit; outcomes. E2b: argument validation with our JSON Schema subset. | Faux-provider runs: a call then an answer; adjacent reads can share a batch and results keep model order; a call with effects runs alone; a cut reply runs no tools; the turn limit ends `budget` with no extra call; steering lands after the batch; abort keeps results that report in the grace window. Property tests over random runs: every call has exactly one result, ids are unique, and every prefix of the entries resumes to a provider-valid transcript ending `interrupted`. A live multi-round run against qwen3 8B in Ollama. |
| **E3** `june-runtime` | Landed: R0-R3, E3a-E3f and E3h. Remaining: tombstones (E3g); journal text lives in deletable segments. | Failed append stops dispatch. Crash recovery shows committed items, reconciles or surfaces uncertain writes, and repeats no turn. Fake receivers see receipts before requests. Erasing payloads preserves verification, including v1 chains. |
| **E4** Capability wiring | E4a-E4e landed. E4f and E4g connect the daemon before the comparison. | Each slice's test, and a comparison of total cost, cache use and time per verified result. |
| **C1–C2, P2** Context and profiles | Apply the [profile and history contracts](docs/harness-development.md#agent-profiles) to one task path. | The person can see a single thread while each request contains only authorised evidence. |
| **E3i** Egress coverage | Extend the receipt gate to discovery and readiness. Support attempts outside conversations without creating a conversation or its salt. | Fake endpoints see one durable receipt per attempt and no request on a failed append. |
| **X2** Host decisions | Deliver a decision to a parked task through the owner. Revalidate grants, target, proposal, session and revision. | Restart while parked and after host commit. No stale or duplicate write. Surface unknown outcomes for reconciliation. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron in the user's time zone, read from the system zone database by June's own TZif reader; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. An approved procedure runs unattended up to the outbox. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold; an unattended run's send waits in the outbox. |
| **E7** Sandbox v0 | Use a VM, recording proxy and fake services for the [first sandbox targets](docs/alignment.md#first-sandbox-targets). Exercise file access through `Env`, child network isolation, time and byte limits. | Record scenario counts and update the register. A restricted child cannot send directly or write outside its roots. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Screen and eye | egui with egui-wgpu (founder, 2026-12-16), the eye and the styles as our own wgpu shaders. `june-screen` (pure) holds the eye's model, colour, the layout solver and the style catalogue; `crates/june-desk` draws them. Built from the founder's comments of 2026-12-15 and 2026-12-16 and Claude Design rounds 3 to 5 (labs 026 to 030); round 5's design file holds every value, with a reference renderer. Slices: U0a, U0b, U0e1, U0d, U0e2, U0g and U0c1 landed; U0c2 brings the eye to the reference renderer after the loop slices, U0h the pane solver (the design file's split rules and pane minimums), U0f the moments. | The founder approves the look on a real screen; idle CPU is zero when the desk is hidden or settled; the eye never shows a state the task is not in; the solver tiles the grid exactly and keeps every minimum on all fixtures, with the rail on any edge; a layout June changes comes back with one undo. |
| **U0c2** Eye fidelity | The shader gains round 5's focus and halo blurs and the ghosts. The breathing idle eye draws below the display rate while only tremor, churn and pulse move. The tiles get text once OFL fonts are approved. | At 54 and 512 px on two grounds the shader is within one 8-bit step of the reference renderer, measured in lab; breathing costs half of U0c1's 19% of a core or less; the first frame is under 150 ms in release; hidden, the desk draws no frame over 60 s; the founder sees it on a real screen. |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Console: a terminal view of the event stream, cues, receipts and the journal's tail, for debugging June; it reads protocol v1 and needs no engine change. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the console and the period screens uses seven-segment or LCD looks. |
| **U1** Conversation | The desk attaches to or starts the daemon and speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer; a first-run notice and a persistent AI marker (Art. 50(1)); a visible thinking state, since local reasoning models can think for a minute before the first word (qwen3 8B, 2026-12-12). Until then the desk plays recorded streams (U0c1). A daemon the desk starts must outlive its parent closing stdout: today a print to a closed pipe panics it (exit 101, found in P1c). | A faux-provider run with tools renders end to end; a reconnect resumes without gaps. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Models and keys, routines list and budgets; Telegram pairing comes with E5. | A new user reaches a first answer without a terminal. |

### Last

Telegram and the desk scene come after everything above (founder, 2026-12-16).

| Slice | Work | Done when |
| --- | --- | --- |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token, which comes later. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **U4** Desk scene (parked) | Parked by the founder on 2026-12-13, kept for later: the lab 014 scene around the screen (a room relit by the real sun, the monitor casing, the residents), drawn by `june-desk`. | The founder reopens it; no code before then. |

## When to revisit

These are options beyond the ordered slices. Keep experiments isolated
until a real use case and its acceptance test justify a change.

| Option | Revisit when |
| --- | --- |
| Scoped helpers or parallel reads | Isolation is needed for untrusted input or a private route, or independent reads improve verified results. Compare with one procedure. Reserve budget, pass cancellation and return evidence references. |
| Independent agent identities | A real job needs separate ownership of memory, approvals, deletion and concurrent work. Bring those product choices to the founder first. |
| Profile files and editor | Two fixtures pass P2 and a user needs to edit or exchange settings. Start with versioned data referencing reviewed nodes. |
| Tool discovery, richer extensions and transports | A larger catalog or named integration demonstrates a gap. Compare with fixed scoped tools, first-party Rust adapters and pinned MCP. |
| Model handoff during long jobs | A task boundary cannot serve the use case. Try a checkpoint and a fresh scoped task with compatible evidence. Keep one route per task. |
| Adaptive approval prompts | Repeated safe previews show a usability problem. Compare prompting rules by person, resource and operation. Preserve mandatory releases and denials. |
| More crates or services | A second consumer needs an independent dependency graph, or a measured isolation or deployment need warrants a process boundary. |
| Encrypted replication or remote coordination | A second device requires it and ownership, conflicts and erasure have a tested design. Keep the local vault usable offline. |

The [feature map](docs/features.md#features-map) retains longer-term
product ideas. A timing change does not cancel a feature.

## Invariants

These hold in every slice and are tested where they live.

- **Receipt before send.** Every outbound request is recorded before its
  bytes leave; a failed receipt means no request. The chain verifies.
- **Saved means durable.** Nothing is shown as saved before it is on disk.
  Live text is provisional. Recover committed work without repeating a
  turn or blindly retrying a mutation. Bound lost draft text to one second
  when draft persistence is introduced.
- **The vault is the user's.** Markdown and receipts are authoritative and
  stay readable; existing threads, ids and receipt hashes keep working.
  SQLite and `.june/` can be deleted and rebuilt.
- **No idle burn.** Nothing calls a model without an event or a user action,
  and a pre-check decides first.
- **Keys stay secret.** Never in files, prompts, receipts, logs or process
  arguments.
- **Authority only narrows.** A profile, a skill, a routine or a delegated
  task cannot grant access. Check current permissions for each effect and
  for reuse of prior evidence. A prompt ID is never an access decision.
- **Untrusted stays marked.** Mail, web, messages and imports enter as data
  and keep their provenance through summaries and memory.

## Product decisions

- **One assistant, multiple profiles** (2026-12-18). June owns the
  conversation. A profile can change style and narrow the scope of a
  procedure. The person controls memory and outside actions. See the
  [harness contract](docs/harness-development.md#agent-profiles).
- **Local first.** June runs on the user's Mac without a June account,
  hosted June inference or telemetry. External channels are opt-in.
- **Bring your own models.** A local model or the user's API keys. Official
  provider routes only (lab 007).
- **Background work is allowed only by events and budgets.** Approved routines
  run within pre-checks, budgets and quiet hours.
- **Approved procedures run unattended up to the outbox** (founder,
  2026-12-16). Once the person approves a procedure, June runs it alone;
  whatever it would send, post, pay or delete outside June waits in the
  outbox for the person.
- **Sandbox first for new risks.** Exercise full capabilities with fakes.
  Keep existing checks in force and use the [register](docs/alignment.md)
  to track additional protections before exposing real resources.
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
  iris carries colour and state. Period screens and basic
  terminal displays keep their own colours.
  The merge changes colour, never mechanism: the controls, motion,
  housing, seven blades and heptagonal aperture stay and keep working
  down to the rail's 54 px; only below it does the eye become the
  logo's sun (founder, 2026-12-16).
- **A warm iris by default** (founder, 2026-12-17). The iris keeps to
  orange, yellow and a cream-white, and the states differ by their
  expressions; the design file's green, teal and blue for listening,
  working and error are a look June may choose.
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
- **Development models.** Use `qwen3:8b` for the local baseline (M1).
  Keep other models as comparison and failure cases when they fit the
  machine. The Anthropic key comes later.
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
cargo test --workspace --locked -q
cargo deny check
node --test tools/
node tools/privacy-check.mjs
```

CI runs on the toolchain pinned in `rust-toolchain.toml`, so local and CI
lints match. A toolchain bump is its own commit. A push runs Linux; pull
requests, the weekly run and `gh workflow run check` add macOS and Windows.
Read CI once at the start of the next step. Do not wait on it. Trigger
the three-platform workflow after changes to file I/O, locks or processes.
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
4. Instruction graph (see [node composition](docs/harness-development.md#compile-a-small-prompt-for-the-task)):
   linked Markdown nodes from core to task, model overlays, and tests that
   prune rules a newer model no longer needs. The format is answered
   (2026-12-14: `SKILL.md` plus `node.json`). Who writes library nodes?
5. Mail: may a cloud model ever read mail?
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
