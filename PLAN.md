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
| Repo | Rust only: nine crates, 330 locked packages, Rust 1.95.0 pinned, edition 2024, unsafe code forbidden; `cargo deny` checks duplicate versions against named exceptions in `deny.toml`; a privacy check on Node built-ins. Measured 2026-12-21: full tests 34 s warm, a crate's test relink 7 s, a push's CI 2.5-3 min. The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

**Start with P1e3** in [Next, in order](#next-in-order); the tree was clean
on 2026-12-21. Scheduled tasks (at, every, numeric cron) share the task
owner and read named system time zones. The local chat route continues
Markdown-only threads and branches. Preview: `june chat --vault DIR`, with
`--resume` for the last conversation and `--thinking default` for the
provider's own setting. Landed slices and their proof:
[docs/landed.md](docs/landed.md).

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
off. Ask before pushing to either repository. Question 6 stays open.

### Next, in order

Each slice is one step under the shared rules in [AGENTS.md](AGENTS.md):
types and test first, `cargo test -p <crate> <name> -q` while building,
the [gate](AGENTS.md#gate) once at the end.

| Slice | Work | Done when |
| --- | --- | --- |
| **P1e3** Readable corrections | Reconcile the person's edits to journal-linked turns in the thread Markdown before a task continues it. First split `crates/june-daemon/tests/server/main.rs` (1,235 lines) by responsibility, test names unchanged. | A turn corrected in the Markdown reaches the next request as corrected; preview and actual context agree. The server tests pass under the same names, each file under 1,000 lines. |
| **P1e4** One turn path | Route legacy `POST /turns` through task preparation and the conversation owner, keeping its preview and streaming frames. Remove the second executor. | Former turn tests use tasks. Test a Markdown-only thread, a branch, a correction, refusal, interruption and failed receipt. One receipt per attempt. `chat.rs` under 400 lines. |
| **E3g** Erasure | Fence the conversation against new work, remove its salt, journal, Markdown and derived copies, then record a tombstone without recreating the salt. | Restart at every boundary. No stale text returns through resume, rebuild or client replay. The mixed chain verifies. Salt removal breaks v2 body matching. Existing v1 hashes remain unchanged. |
| **E4f** Capability catalog | Wire a synthetic agenda and checks into normal task start using [one catalog](docs/harness-development.md#starting-a-task). Keep the default vault tool-free. | CLI and direct HTTP exercise the same preparation and owner. Two events yield one checked brief, an empty agenda makes zero model calls, and a revoked grant reaches no tool. |
| **E4g** Model limits | Connect the selected model's measured context, output reservation and price to the compiler and meter. Check destination before sending. | Oversized requests compact or stop. Unknown price cannot pass a hard money limit. A disallowed destination, even for a summary, sees no request. |
| **E4** Cost comparison | Compare the same synthetic brief with and without capability wiring on the local default. Use the [evaluation rules](docs/harness-development.md#lab-to-engineering). | Record trials, failures, false claims, tokens, cache use, cold and warm time and cost per verified result by route. Decide what to keep. |
| **C1** Context records | Record the source scope, task and destination before dispatch. Support compatible default history and safe downgrade. | Existing journal fixtures read unchanged. An older reader refuses a protected history. A crash before commit sends nothing. |
| **C2** Continuation | Select complete permitted exchanges before compaction. Test alternating scopes A, B, A across restart. | The final A can reuse eligible A messages but sees no B data, including summaries. Cover source revocation, corrected and removed turns, legacy records and changed accounts. |
| **P2** Agent profiles | Compile two typed profile fixtures against one morning brief, using C2. Keep the profile separate from the model and procedure. | Same required steps, checks and silent case. A narrower profile loses access. A style edit preserves permissions. A missing required tool stops before inference. |
| **E6a3** Routine start | Add the daemon's wake loop. Wake approved routines through shared task preparation using the system clock adapter and the scheduled slot's owner. Keep grants and budgets current, and fence slot claims against erasure. | A quiet week makes zero model calls through the daemon. A restart cannot start the same slot again. An unattended action stops at the outbox. |

After E6a, resume U0c2, measured against the design hues with `--spectrum`. The remaining engine work includes E6 and E7.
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
| **E1** `june-llm` | Landed (E1a-b): codecs for OpenAI-compatible chat and Anthropic Messages, HTTPS with rustls and ring, Keychain keys. | A real Anthropic turn leaves a verified receipt, once the founder adds the key. |
| **E2** `june-agent` loop | Landed 2026-12-12 (E2a-b): the loop and argument validation; its property tests hold the contract. | Done. |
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
