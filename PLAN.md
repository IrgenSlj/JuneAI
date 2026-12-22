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
| Engine | The daemon streams chat turns from local and remote models through one conversation owner, with a receipt before each request and a durable save. `june-llm` holds the provider codecs, `june-agent` the tool loop, `june-protocol` the client contract. |
| Harness | Tasks compile from the vault's `skills/` under agent profiles and run through `june-runtime`'s journal, with grant checks, `script` and pinned MCP tools, and a context limit. The daemon wakes routines on their slots and on a source's changes. `june chat` holds one conversation; `--resume` continues the last. |
| Desk | `june-desk` holds a live conversation (U1): it finds or starts the daemon, sends, steers, stops, approves or declines a held change, shows which requests left the computer, and tells what routines ended with once June may speak, beside the rail's tiles and the eye at round 5's fidelity; it also plays recorded streams. `june-screen` holds the eye, colour, palette, iris and placement. Renderer: egui with egui-wgpu (founder, 2026-12-16). |
| Repo | Rust only: nine crates, 330 locked packages, Rust 1.95.0 pinned, edition 2024, unsafe code forbidden; `cargo deny` checks duplicate versions against named exceptions in `deny.toml`; a privacy check on Node built-ins. Measured 2026-12-21: the gate's tests 57 s with `cargo test`, 16 s with nextest, a crate's test relink 7 s, a push's CI 67-77 s with the build cache (151-204 s before). The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

**Start with U3** in [Next, in order](#next-in-order).
The morning brief is the job every next slice carries end to end. The console and
both HTTP adapters run through one conversation owner. Local chat can
continue Markdown-only threads, branches and corrected exchanges. A task
reuses only exchanges made under its own route, key and agent profile, and
says how many it left out. A profile narrows a task's tools, sources and
budget and adds one style line.
Routines wake in the daemon on their slots through the same owner; a
proposed change waits in the outbox.
Try the desk with `cargo build --release -p june-daemon -p june-desk`, then
`target/release/june-desk`; or `june chat --vault DIR`, with `--resume` for the last conversation or
`--thinking default` for the provider setting. [Landed slices and
evidence](docs/landed.md).

**Approved direction, 2026-12-18.** One June, one conversation owner and
one reusable Rust engine. [Agent profiles](docs/harness-development.md#agent-profiles)
are ways to work with June. Keep the requested procedure as the target.
[Context selection](docs/harness-development.md#continuation-and-recovery)
decides which earlier work a model may see. The same task path must serve
chat, routines and specialist requests. Keep the nine crates.

**Current gaps.** Task start's tool catalog and routines are empty outside tests.
Prices are an indicative table checked by hand, and a remote model
outside it is refused. A model neither listed in this run nor in the
table has no context limit. History
matches the target and scope; a withdrawn source is not rechecked yet.
The outbox commits through fake writers only. See the [integration
contract](docs/harness-development.md#starting-a-task).

Chat comes first, with optional tasks on a thread. Test with synthetic
routines. Ludwig and Confustudio retain their own writers and work with AI
off. Ask before pushing to either repository.

### Next, in order

Each slice is one step under the shared rules in [AGENTS.md](AGENTS.md):
types and test first, `cargo test -p <crate> <name> -q` while building,
the [gate](AGENTS.md#gate) once at the end. When a slice closes, its
evidence moves to [landed.md](docs/landed.md) and its row leaves this
file. Speed is measured then, once, with the machine's load under 4.

In order ([tracks](#engine) hold each slice's work):

1. U3, setup in the window: a new user reaches a first answer without a
   terminal.
2. U2, memory, skills and the usage meter in the window.
3. The daily-life phase, which begins with habits the person types in. The
   founder plans it with the agent first.

Keep the [later options](#when-to-revisit) available.

Before tracking a specialist node, add a host document class to the
closed `data` caveat (X1b). Keep calls serial until measured latency
justifies parallel reads. Measure warm and cold first-token latency in
the lab.

## Tracks

Engine first; the desk is built in parallel against the same protocol.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E1** `june-llm` | Landed (E1a-b): codecs for OpenAI-compatible chat and Anthropic Messages, HTTPS with rustls and ring, Keychain keys. | A real Anthropic turn leaves a verified receipt, once the founder adds the key. |
| **E2** `june-agent` loop | Landed 2026-12-12 (E2a-b): the loop and argument validation; its property tests hold the contract. | Done. |
| **E3** `june-runtime` | Landed: R0-R3 and E3a-E3i, with conversation erasure from preview to confirmed cleanup (E3g). | Failed append stops dispatch. Crash recovery shows committed items, reconciles or surfaces uncertain writes, and repeats no turn. Fake receivers see receipts before requests. Erasing payloads preserves verification, including v1 chains. |
| **E4** Capability wiring | E4a-E4g landed; the cost comparison keeps the brief as one procedure (2026-12-21). | Done. |
| **C1–C2, P2** Context and profiles | Landed (C1, C2, P2a-b) on the task path: continuation by route, key and profile; profiles compile after the target and bind sources at the adapter. Summaries must carry scope once compaction joins the path. | The person can see a single thread while each request contains only authorised evidence. |
| **E6** Routines | Landed (E6a1-a3): the scheduler on a simulated clock (at, every, cron in the user's time zone through June's own TZif reader; jitter, expiry, no catch-up), the deterministic pre-check, typed outcomes and the daemon's wake loop; a previewed change parks. An approved procedure runs unattended up to the outbox, where the person releases it (X2). A source's change wakes a routine, and what it ends with waits until June may speak (E6b). `june background on` keeps the daemon and its wake loop running with the window closed (E6c). | Done; a real routine waits for the catalog. |
| **E7** Sandbox v0 | Landed: on macOS a program June did not write runs confined, with its pipes as the only way out (E7a). What a tool would do outside June waits for the person, held by the kernel (E7b); three of the four [first sandbox targets](docs/alignment.md#first-sandbox-targets) pass with fakes. | Done; the stranger on Telegram waits for the bot, and a VM with a recording proxy for the first connector that uses the network. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Screen and eye | egui with egui-wgpu (founder, 2026-12-16), the eye and the styles as our own wgpu shaders. `june-screen` (pure) holds the eye's model, colour, the layout solver and the style catalogue; `crates/june-desk` draws them. Built from the founder's comments of 2026-12-15 and 2026-12-16 and Claude Design rounds 3 to 5 (labs 026 to 030); round 5's design file holds every value, with a reference renderer. Slices: U0a, U0b, U0e1, U0d, U0e2, U0g, U0c1, U0c2 and U0h landed; U0f brings the moments. | The founder approves the look on a real screen; idle CPU is zero when the desk is hidden or settled; the eye never shows a state the task is not in; the solver tiles the grid exactly and keeps every minimum on all fixtures, with the rail on any edge; a layout June changes comes back with one undo. |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Console: a terminal view of the event stream, cues, receipts and the journal's tail, for debugging June; it reads protocol v1 and needs no engine change. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the console and the period screens uses seven-segment or LCD looks. |
| **U1** Conversation | Landed: U1a, the link to the daemon; U1b1, the conversation on the stage; U1b2, talking in it, with a notice and a mark that June is an AI (Art. 50(1)); U1c1, steering; U1c2, the receipts drawer; U1d, the news and the way back from it. The design round decides the final look. | Done. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Landed: the models drawer, where the person chooses what answers (U3a). Next: a provider's key typed in the window (U3b), then the local model fetched from there (U3c). The routines list and budgets wait for the first real routine; Telegram pairing comes with E5. | A new user reaches a first answer without a terminal. |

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
| Withdrawing a source | A person can withdraw an authorised source. Recheck the task's sources at each call, as tool grants are, and mark summaries that used it stale. |
| Tool discovery, richer extensions and transports | A larger catalog or named integration demonstrates a gap. Compare with fixed scoped tools, first-party Rust adapters and pinned MCP. |
| Model handoff during long jobs | A task boundary cannot serve the use case. Try a checkpoint and a fresh scoped task with compatible evidence. Keep one route per task. |
| Adaptive approval prompts | Repeated safe previews show a usability problem. Compare prompting rules by person, resource and operation. Preserve mandatory releases and denials. |
| Routine file | A person approves a routine outside tests. Name a reviewed procedure, its trigger and zone, route and profile; read the system zone. Variables such as `today` must follow the slot: today they are fixed when the routine is registered. A routine that waits for a change needs one for what it has already seen. The person also sets how often June may speak first and the quiet hours; research supports about three times a day. |
| Token estimate per route | Runs end `oversized` well before a provider's window. Measure bytes per token on each route and replace the three-byte estimate. |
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
- **One spine job** (owner, 2026-12-22). The synthetic morning brief is
  carried end to end by each next slice: X2 releases its outbox send, U1
  shows it, E6b wakes it on an event, E6c runs it with the window closed.
  This is a test of the engine, not a release.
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
- **June speaks of itself as a machine** (founder, 2026-12-22). June's CPU,
  model, memory and journal, never its heart, brain or feelings.
- **The room moves the screen, a mood never does** (founder, 2026-12-22).
  The screen may react to the person's words, the time, how bright or loud
  the room is, and June's own state. Sensors are off until the person
  switches them on, show that they are on, work on the device and keep no
  recording. June guesses no emotion from a face, a voice or a pulse.
- **Safety, then truth, then the person** (founder, 2026-12-22). In a
  conflict, avoiding harm and keeping the law come first. Next, June tells
  the truth, even when it is unwelcome. Then come the person's wishes,
  above anyone else's: no ads, no hidden interests, and their data goes to
  no one else without their approval.
- **Mail is read on the device** (founder, 2026-12-22). June may ask to send
  a named message to a cloud model, and shows exactly what would leave.
- **June speaks first at most three times a day**, and never between 22:00
  and 08:00 (founder, 2026-12-22). The person can change both.
- **Habits come first in daily life** (founder, 2026-12-22): the person
  types them in, June keeps count and reminds. No connector is needed.
- **Default tools, skill packs and loading modes** are chosen with the
  founder. The engine can exercise its mechanisms with synthetic tools,
  explicit skills and a bounded host before picking what ships.

## Open questions for the founder

1. Production loop defaults: choose the turn limit, abort grace, and retry
   policy after measuring fixture rounds and host cancellation. E3 uses
   explicit fixture limits and tests that each actual send has a receipt.
2. The first benchmark: synthetic routines come first (2026-12-14). Later,
   five tasks you actually repeat in life and work, each with how often,
   which apps or data it touches, and what "done" means. Real data stays
   in `lab/private/`; tests use synthetic copies.
3. The core voice: approve or edit the draft in `lab/017-node-library/`,
   with the wording for curiosity within "western behaviour borders". The
   agent drafts every node that ships, with its tests; the founder approves
   it (2026-12-22).

Waiting on the founder, later:

- The look: the eye on a real screen, its breathing rate (`BREATHING_HZ`)
  and design round 6's items.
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
