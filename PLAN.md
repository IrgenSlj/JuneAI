# June: plan of record

June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation
([features](docs/features.md)). This file is the order of work. The design
is in [architecture](docs/architecture.md), the finished work in
[landed.md](docs/landed.md), the safety checks in the
[alignment register](docs/alignment.md), experiments in `lab/`.

## Status

| Track | State |
| --- | --- |
| Engine | The daemon streams chat turns from local and remote models through one conversation owner, with a receipt before each request and a durable save. `june-llm` holds the provider codecs, `june-agent` the tool loop, `june-protocol` the client contract. |
| Harness | Tasks compile from the vault's `skills/` under agent profiles and run through `june-runtime`'s journal, with grant checks, `script` and pinned MCP tools, and a context limit. The daemon wakes routines on their slots and on a source's changes. `june chat` holds one conversation; `--resume` continues the last. |
| Desk | `june-desk` holds a live conversation (U1): it finds or starts the daemon, sends, steers, stops, approves or declines a held change, shows which requests left the computer, and tells what routines ended with once June may speak, beside the rail's tiles and the eye at round 5's fidelity; it also plays recorded streams. `june-screen` holds the eye, colour, palette, iris and placement. Renderer: egui with egui-wgpu (founder, 2026-12-16). |
| Repo | Rust only: nine crates, 330 locked packages, Rust 1.95.0 pinned, edition 2024, unsafe code forbidden; `cargo deny` checks duplicate versions against named exceptions in `deny.toml`; a privacy check on Node built-ins. Measured 2026-12-21: the gate's tests 57 s with `cargo test`, 16 s with nextest, a crate's test relink 7 s, a push's CI 67-77 s with the build cache (151-204 s before). The last TypeScript and Tauri build is tag `workspace-final`. |

### Handoff

**Start with the talk about the harness's segments** ([open
questions](#open-questions-for-the-founder)), then F5 in [Next, in order](#next-in-order); F11b3 comes first when the
founder is at their Mac. Try the desk with
`cargo build --release -p june-daemon -p june-desk`, then
`target/release/june-desk`; or `june chat --vault DIR`, with `--resume` for
the last conversation.

One June, one conversation owner, one reusable engine, nine crates (founder,
2026-12-18). Chat, routines and specialist requests share
[one task path](docs/harness-development.md#starting-a-task);
[agent profiles](docs/harness-development.md#agent-profiles) are ways to work
with June, and [scope](docs/harness-development.md#continuation-and-recovery)
decides which earlier work a model may see.

**Gaps today.**

- The shipped catalog has habits, notes and reminders and no routine; tests supply synthetic
  ones. The outbox commits through fake writers only.
- With the window closed, June in the background keeps a reminder's time, but
  the person sees it only when they open the window (F11b3). June asks to run
  there at the vault's first reminder only; a vault that had one before shows
  the switch in the list of models, and so does one whose first reminder was set
  in `june chat`. The new card and that switch have not been looked at on a
  screen yet, nor tried against the real launchd from the window. After an
  update, a June in the background stays the old one until the next login or
  until it is switched off and on; the window does not say so. A reminder cannot
  repeat.
- June's tools only add. Asked to change, move or delete something saved, June
  says that the person can: "Undo", a tick, or the file in the vault. A tool
  for it is a choice (Open questions).
- After an undo the conversation still says "Saved", and the model reads that.
- June misses quiet words of danger, such as "I can't see the point in going
  on" (F15), and ends many plain talks with an offer to save a note.
- The local model can still save a number nobody said. The window shows each
  saved line, and the person can correct the files. June's checks on what the
  model claims and saves read English only.
- Prices are an indicative table checked by hand, and a remote model outside
  it is refused. A model in neither the listing nor the table has no context
  limit.
- A source withdrawn later is not rechecked, and compaction between runs is
  not on the task path yet; its summaries must carry scope.
- "Am I walking more than last week?" can get a wrong comparison: the local
  model picks the dates itself. June does not know how much a local model reads
  at once, and says so.
- **Ollama can shrink its context without a word.** June sends no size and does
  not look. On 2026-12-23 a start on a busy computer found no graphics card in
  its 30 s and gave every model 4,096 tokens where it gives 32,768. Recommended,
  as an entry in the readiness list: once the model is loaded, read
  `context_length` from Ollama's `/api/ps`; use it as the task's context limit,
  and below what June's own request needs, say so and offer to start Ollama
  again. It also answers "how much can you read at once?".
- Only macOS confines a program June did not write.
- The desk lacks Markdown in replies, a list of conversations, times of day
  (they need the system's time zone) and screen readers (they need more
  `eframe` packages).
- `june chat` cannot steer, and is refused while another June serves its vault.

### Next, in order

Each slice is one step under the shared rules in [AGENTS.md](AGENTS.md):
types and test first, the [gate](AGENTS.md#gate) once at the end. When a slice
closes, its evidence goes in the commit message, one line goes in
[landed.md](docs/landed.md) and its row leaves this file. Speed is measured
then, once, with the machine's load under 4.

Engineering first: steps that need the founder's eyes wait until they have
time (founder, 2026-12-22).

1. **F11b3** The Mac notification. *Done when* a reminder reaches the person
   with the window closed. It needs an app bundle: a small one made with
   `osacompile` is the idea, and whether a click on it opens June needs one
   try on the founder's Mac, only while they are there (founder, 2026-12-23).
   June's words at the first reminder then lose "I cannot send a notification
   yet".
2. **F5** Getting to know the person ([below](#getting-to-know-the-person)).
   *Done when* 48 synthetic messages file every stated fact and nothing from a
   quoted, translated or invented text, and Forget leaves no trace in `me/`.
3. **F6** Own skills ([below](#tools-and-skills)). *Done when* a skill folder
   dropped into the vault works in the next message, and a broken one is named
   in the window while chat goes on.
4. **F7** June adjusts itself, within the three classes below. *Done when*
   "answer shorter from now on" works and can be undone, and a request inside
   an untrusted document changes nothing.
5. **F8** Own tools: a local MCP server the person adds. *Done when* a sample
   server is added, reviewed, used and removed without editing a file of June's.
6. **U3** The local model fetched from the window (U3c).

Waiting for the founder's time: the test of the window, the back panel
([U5](#desk)), the eye's path (U6), and the look of U2. Then the rest of daily
life, planned with the founder first: the day page, food, a calendar as the
first outside connection, health, recall, consolidation and a model router.

**At the very end**, before anyone but the founder uses June (founder,
2026-12-23): **F15**, a fixed help line. *Done when* a message with signs of
danger to someone gets a line from June's code that names 112 or the person's
local emergency number, beside the answer and also without a model; June never
says that it called anyone; and "I am so tired today" gets none. The number is
decided; the signs and the words are not.

Before a step the person can see closes, run the first-day trial by hand.

### Readiness

An assistant that cannot do its job must say so before it disappoints (founder,
2026-12-22). One list in the daemon holds every minimum June needs. Each entry
answers: does it work, what is wrong in one sentence, and which step repairs it.

- **Three levels.** Stopped: June cannot answer. Limited: June answers, but
  something it offers does not work. Ready.
- **One list, many readers:** the window, `june doctor`, the facts told to the
  model, and later the lamps of the back panel. No reader keeps its own check.
- **Every new feature adds its minimum here** as part of its done-when: habits,
  a file it can write; a skill, the tools it asks for; an own tool, a server
  that starts.
- **June says it itself** (founder, 2026-12-22). A person who suddenly has no
  tools says so and asks for help; so does June, in the conversation and in the
  first person: what it lost, what it can still do, and the one thing it needs.
  "I cannot answer: Ollama does not run, and I think with it. Can you open it?
  Your message is safe." Without a model, June's code speaks these words; with
  one, the facts of the request carry what is missing. The eye shows it too.
- **Once.** June tells a problem once and takes it back when it is solved. It is
  no notification and spends no model request.

### June's own tools

One contract for every tool, June's or not, so June fits what others use:

- **The shape is MCP's** (2026-07-28): a name, a description, a JSON Schema for
  what goes in and one for what comes out. Names use lower case and `_` alone,
  which MCP and every provider accept. June adds what MCP leaves out: the effect,
  whether a repeat is safe, how to undo it, and its need in the readiness list.
- **The data are open files** in the vault: Markdown with ISO dates, one line per
  entry. Any editor opens them. Reminders can leave as iCalendar once a calendar
  is connected.
- **Few and small.** Two tools a family, one to write and one to read, with flat
  arguments. The local model must choose right among all of them.
- **Tried before it ships.** Each tool has a card with sentences that must call
  it and sentences that must not. The bench (`/bench`, in the ignored folder
  `bench/`) tries the card on the local model. "I saved it" without a call
  counts as the worst fault. A tool's step closes with its cases in the bench
  and every guard for safety holding.
- **Said only by the result.** The window shows June's code confirming the write,
  so the person never relies on the model's word.

### Tools and skills

A **skill** is text: how to do something. A **tool** is code: it does it. A
skill can ask for a tool; it can never grant one.

| | Built in | The person's own |
| --- | --- | --- |
| Skill | A reviewed node with `SKILL.md` and `node.json` | A folder in the vault's `skills/`. `SKILL.md` alone is enough: without `node.json` it gets the narrowest limits, no tools and no authority |
| Tool | A Rust adapter in the daemon's catalog, for what June does itself | A local MCP server, the one way in for outside code. June shows its tools and what each may do; the person approves, and June pins that version |

- **Loading.** A request carries each skill's name and one-line description.
  June opens the full text when the task needs it, through one read-only tool.
- **A broken skill stops only itself.** Today one bad folder refuses the whole
  library, and with it every chat.
- **Own tools start confined:** no network, only the folders named, macOS only.
  A server that needs the network waits for a reviewed egress path.
- **No store.** Skills and tools come from files the person placed.

### June knows itself

The facts in every request stay short. For more, June has one read-only tool
about itself, `about_june` (founder, 2026-12-22;
[how it works](docs/architecture.md)). It tells the model, the tools, where
files are, what leaves the computer and the rule behind a refusal. Skills join
it with F6 and settings with F7; routines and short chapters on how June works
come when there is something to tell. It never returns keys, tokens, account
ids or other conversations.

June may also change its own settings, on the person's word or to suit a task:

| Class (proposed) | Examples | How |
| --- | --- | --- |
| Free | Reply length, look, layout, thinking on or off, a local model already in use | June does it, says so, and one key undoes it. A change made for a task ends with the task |
| Asks first | A cloud model, a new tool or folder, more money or time, quiet hours, a routine | Held for the person, with the old and the new value |
| Never | Keys, receipts, the safety rules, June's own permissions | June says where the person can change it |

Only the person's own words can ask for a change: never a web page, a mail, a
file or a tool's result.

### Getting to know the person

On by default for June's own person, and for nobody else (founder, 2026-12-22,
who also approved this design and what waits for Keep). A hello under a minute on day
one; later at most one question a day, tied to what the person just said. Every
note is shown as it is made, with Keep, Fix and Forget. Interests and routines
file themselves; people, names and age wait for Keep; June never asks about
health, money, faith, politics or sexuality. The notes are plain files in `me/`,
each with the person's own words and the date. Facts about other people stay
out of requests to a cloud model unless the person allows it.

## Tracks

### Engine

Every slice so far has landed. Still open from them:

- E1 closes when a real Anthropic turn leaves a verified receipt, once the
  founder adds the key.
- A real routine waits for the catalog.
- The first connector that uses the network needs a VM with a recording proxy;
  the stranger on Telegram, the last of the
  [first sandbox targets](docs/alignment.md#first-sandbox-targets), needs the bot.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Screen and eye | Landed but for U0f. | The founder approves the look on a real screen. |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the back panel and the period screens uses seven-segment or LCD looks. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U5** Back panel | "Unscrew the back" of June (founder, 2026-12-22): a terminal-style view of every step as it happens, what June was offered, what it picked and what a rule refused, each request that left the computer, and a lamp per part. June's own commands work there; it is no system shell. A model's written thoughts are labelled as such, never as the proven reason. | A fault shown in the panel names itself and offers the command that repairs it; the panel shows no key. |
| **U6** The eye's path | The eye moves only up and down between the windows, changing size, never side to side; it takes the centre at its largest when June is idle, when June speaks first and when the person calls it (founder, 2026-12-22). It grows step by step into June's mark. | A recorded stream moves the eye with no sideways travel. |
| **U3** Setup | The local model fetched from the window (U3c). The routines list and budgets wait for the first real routine; Telegram pairing comes with E5. | A new user reaches a first answer without a terminal. |

### Last

Telegram and the desk scene come after everything above (founder, 2026-12-16),
and so does a wider command line (founder, 2026-12-22).

| Slice | Work | Done when |
| --- | --- | --- |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **C1** Command line | Commands for the features that have settled, starting with `june ask`: one question in, one answer out, as text or JSON. | A script asks June a question with no window open. |
| **U4** Desk scene (parked) | The lab 014 scene around the screen (a room relit by the real sun, the monitor casing, the residents), drawn by `june-desk`. | The founder reopens it; no code before then. |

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
- **One spine job** (owner, 2026-12-22). Each next slice carries the synthetic
  morning brief end to end. It tests the engine; it is not a release.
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
  separate integration path. Ask before pushing to either repository.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12),
  drawn with egui and egui-wgpu, as in the sister apps (2026-12-16).
- **The look** (founder, 2026-12-16 and 17; values in
  [the desk](docs/architecture.md#the-desk)). Lively colour every day, black and
  terminal looks as moments. The whole eye takes the colour of its ground and
  only the iris carries colour and state, warm by default. The merge changes
  colour, never mechanism: controls, housing, seven blades and heptagonal
  aperture keep working down to 54 px, and below that the eye becomes the logo's
  sun. Period screens and basic terminal displays keep their own colours. The
  dawn and dusk sun stays a dark iris, and daytime irises stay dark rings, since
  a glowing one fails 3:1 there. Text keeps WCAG 4.5:1, large text and graphics
  3:1, checked by a test.
- **June arranges the screen** (founder, 2026-12-16). It places the rail and
  changes a layout without asking, with a visible cue; one key or tap puts it
  back.
- **Platform defaults for small UI choices** (founder, 2026-12-16): keys,
  timings, default sides and themes follow common practice until the founder's
  UI studies.
- **HTTPS with rustls and ring** (2026-12-12).
- **Development models.** Use `qwen3:8b` for the local baseline (M1).
  Keep other models as comparison and failure cases when they fit the
  machine. The Anthropic key comes later.
- **No SDK** (founder, 2026-12-22). Other apps use the client protocol.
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
  and 08:00 (founder, 2026-12-22). The person can change both. A reminder the
  person set for a time rings at that time, also at night, and does not count
  among the three (founder, 2026-12-22).
- **June may open Ollama** (founder, 2026-12-22), only when the person presses
  "Open Ollama", never by itself. It is the one program June starts that it does
  not own.
- **Habits come first in daily life** (founder, 2026-12-22): the person
  types them in, June keeps count and reminds. No connector is needed. Notes
  and reminders follow, before connections (founder, 2026-12-22).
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

4. From the second look of 2026-12-23, each with the agent's recommendation:
   - May June change, move and take out what is saved, when asked, with "Undo"
     beside it? Yes, before F5: people will ask for it at once.
   - Should the background June's log go with "off", and have a size limit? Yes.
   - Should the window say that the background June is an older build, and
     start it again? Yes, with F11b3.

Waiting on the founder, later:

- The look: the eye on a real screen, its breathing rate (`BREATHING_HZ`)
  and design round 6's items.
- The Anthropic key (`june key set anthropic`), which closes E1 with a
  real Anthropic turn.
- The Telegram bot token from BotFather, needed at E5.

Brainstorms the founder will lead, later:

- Which tools and skill packs ship with June.
- **First, next session:** does the harness have clear segments for the agent
  loop, context, tools, memory, permissions and verification (2026-12-23)? The
  loop and tools do; context and permissions are spread over several modules;
  verification is thin and memory is not built. Only to think about: no code
  before the founder decides. Memory's edges come before F5.
- Fonts, all together; OFL only (2026-12-16), with round 5's teletext
  font and font review questions.
- The main pages and which personal cell ships first, once June's use of
  the screen shows what it needs (2026-12-16).
- SQLite for recall (frozen until then).
- TLS crypto: ring stays; aws-lc-rs adds post-quantum key exchange
  (X25519MLKEM768) for 8 more packages and 0.5 MB, measured 2026-12-12.
- The business model (lab 003).
