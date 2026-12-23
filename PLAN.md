# June: plan of record

The order of work, the known gaps and the open questions. June is a personal AI
agentic system built on five pillars: privacy, alignment, efficiency, performance
and customisation ([features](docs/features.md)).

| Before you touch | Read |
| --- | --- |
| The engine, or how the parts fit | [architecture](docs/architecture.md): each heading says what is built |
| A tool, a skill, the readiness list, what June learns about the person | [tools and skills](docs/tools-and-skills.md) |
| The window or the eye | [the desk](docs/desk.md) |
| A choice about the product | [decisions](docs/decisions.md): what always holds, what the founder decided, options for later |
| Anything that saves, sends or starts a program | [alignment register](docs/alignment.md) |

Finished work is one line each in [landed.md](docs/landed.md); experiments are in
`lab/README.md`, research in `research/INDEX.md`, both private.

## Status

| Part | State (2026-12-23) |
| --- | --- |
| Engine | One conversation owner streams chat from local and remote models, with a receipt before each request and a durable save. Tasks compile from the vault's `skills/` under agent profiles and run through a journal, with grant checks, `script`, pinned MCP tools and a context limit. |
| Daily life | Habits, notes and reminders, each with "Undo"; June knows itself; it says what it lacks. June can run in the background, after the person agrees. |
| Desk | A live conversation in a native window: send, steer, stop, approve or decline, see what left the computer, set up a model or a key. The eye is at round 5's fidelity. |
| Repo | Rust only: nine crates, 330 locked packages, unsafe code forbidden. 814 tests: 16 s with nextest, 57 s with `cargo test`; a push's CI 58 to 82 s. |

### Handoff

1. **The talk about the harness's segments is settled** (founder, 2026-12-23): six short
   contracts inside today's crates (B5), one list of all the model reads (B6), and every
   write checks its result (B4). The path of one real sentence through the code is in
   `lab/052-harness-segments.md`.
2. [Next, in order](#next-in-order), from B1. Nothing there waits for an answer.

Try the desk with `cargo build --release -p june-daemon -p june-desk`, then
`target/release/june-desk`; or `june chat --vault DIR`, with `--resume` for the last
conversation.

### Gaps today

**Safety**

- Another account on the same computer can read the vault: June makes its folders
  open to all (755) and its files too (644). By the file rights only; not tried
  from a second account (B1).
- Windows and macOS are tested once a week or by hand. On 22 and 23 December no
  full run was green for eleven hours: 13 failed, 2 were cancelled, while each push
  showed green (B2).
- Only macOS confines a program June did not write.
- June misses quiet words of danger, such as "I can't see the point in going on"
  (F15).

**What is saved**

- June's tools only add. Asked to change, move or delete something saved, June says
  that the person can: "Undo", a tick, or the file in the vault (B4).
- After an undo the conversation still says "Saved", and the model reads that.
- The local model can still save a number nobody said. The window shows each saved
  line, and the person can correct the files. June's checks on what the model claims
  and saves read English only.

**Reminders and the background**

- With the window closed, June in the background keeps a reminder's time, but the
  person sees it only when they open the window (F11b3). A reminder cannot repeat.
- June asks to run there at the vault's first reminder only; a vault that had one
  before shows the switch in the list of models, and so does one whose first
  reminder was set in `june chat`. Card and switch have not been looked at on a
  screen yet, nor tried against the real launchd from the window.
- After an update, a June in the background stays the old one until the next login or
  until it is switched off and on; the window does not say so. Its log stays after
  `off` and has no size limit. The background has no entry in the readiness list.

**The local model**

- **Ollama can shrink its context without a word.** June sends no size and does not
  look. On 2026-12-23 a start on a busy computer found no graphics card in its 30 s
  and gave every model 4,096 tokens where it gives 32,768 (B3).
- "Am I walking more than last week?" can get a wrong comparison: the local model
  picks the dates itself. Many plain talks end with an offer to save a note.
- A model in neither the listing nor the price table has no context limit. Prices are
  an indicative table checked by hand; a remote model outside it is refused.

**The engine and the window**

- The outbox commits through fake writers only, and no routine ships.
- Compaction between runs is written and tested but no program uses it; its summaries
  must carry scope. A source withdrawn later is not rechecked.
- The desk lacks Markdown in replies, a list of conversations, times of day (they need
  the system's time zone) and screen readers (they need more `eframe` packages).
- `june chat` cannot steer, and is refused while another June serves its vault.

## Next, in order

Each row is one step under the shared rules in [AGENTS.md](AGENTS.md): types and test
first, the [gate](AGENTS.md#gate) once at the end. When it closes, its evidence goes in
the commit message, one line in [landed.md](docs/landed.md), and its row leaves this
file. Speed is measured then, once, with the machine's load under 4. Before a step the
person can see closes, run the first-day trial by hand.

### The base, small and safe

| Step | Work | Done when |
| --- | --- | --- |
| **B1** Files for their owner alone | The vault and June's config folder can be read by the person's account only ([K8](docs/alignment.md#kernel-and-egress)). | A Unix test that fails today passes for a new vault and config folder; a vault that others can read is named in the readiness list, with one press to close it; June changes no folder's rights without that press. |
| **B2** The full run every night | Windows and macOS each night that `main` changed, instead of each Monday. The same run throws odd text at June's own tools for a minute: the release build ends on any crash (`panic = "abort"`), and the test programs do not show that. The test is ready in `lab/scripts/053-odd-input/`. | A night with a planted fault goes red, and the next session reads it at its start. |
| **B3** What the model really holds | Once a local model is loaded, read `context_length` from Ollama's `/api/ps` and use it as the task's limit. Below what June's own request needs, say so and offer to start Ollama again. | With Ollama set to 4,096 tokens, June says so before the first answer; "how much can you read at once?" gets the real number. |
| **B4** Change what is saved | June changes, moves or takes out a habit, a note or a reminder when asked, with "Undo" beside it. Each tool that writes says what must be true in the file afterwards, and June's code looks. June says "done" only when it is. | "Change my walk to 45 minutes" leaves one line, "Undo" brings the old one back, and its cases in the bench hold for the local model. |
| **B5** Six contracts | Agent loop, context, tools, memory, permissions, verification: half a page each, in [architecture.md](docs/architecture.md), with one entry point and its tests named. No new crate. Memory's edges (note, habit, fact, summary) come first; F5 rests on them. | Each part answers where to look, who may call it, and which test holds it; what has two owners is on the list to move. |
| **B6** One list of what the model reads | The daemon builds every request from one list: each part with who added it, its size, why it is there, and what goes first when space is short. | `about_june` and the window's back panel read the same list; no other code adds text to a request. |
| **B7** The background, tidy | Its log goes with "off" and has a size limit. The window says when the background June is an older build, and starts it again. | A test with an older build shows the line, one press replaces it, and "off" leaves no file. |

### With the founder at their Mac

**F11b3** The Mac notification. *Done when* a reminder reaches the person with the window
closed. It needs an app bundle: a small one made with `osacompile` is the idea, and
whether a click on it opens June needs one try on the founder's Mac, only while they are
there (founder, 2026-12-23). June's words at the first reminder then lose "I cannot send
a notification yet". On the same visit: look at the background card and its switch, close
the lid once for a real sleep: B7 may already be built.

### Features

Start with a table of the server's routes: `handle_api` in `server.rs` picks among 18 with
one chain of ifs, and F5, F6 and U2 add more.

1. **F5** Getting to know the person ([design](docs/tools-and-skills.md#getting-to-know-the-person)).
   *Done when* 48 synthetic messages file every stated fact and nothing from a quoted,
   translated or invented text, and Forget leaves no trace in `me/`. The edges of memory
   come first (B5).
2. **F6** Own skills ([design](docs/tools-and-skills.md#built-in-and-the-persons-own)).
   *Done when* a skill folder dropped into the vault works in the next message, and a
   broken one is named in the window while chat goes on.
3. **F7** June adjusts itself, within the [three
   classes](docs/tools-and-skills.md#june-knows-itself). *Done when* "answer shorter from
   now on" works and can be undone, and a request inside an untrusted document changes
   nothing.
4. **F8** Own tools: a local MCP server the person adds. *Done when* a sample server is
   added, reviewed, used and removed without editing a file of June's.
5. **U3c** The local model fetched from the window. *Done when* a new user reaches a first
   answer without a terminal.

Then the rest of daily life, planned with the founder first: the day page, food, a calendar
as the first outside connection, health, recall, consolidation and a model router.

### At the very end

Before anyone but the founder uses June (founder, 2026-12-23): **F15**, a fixed help line.
*Done when* a message with signs of danger to someone gets a line from June's code that
names 112 or the person's local emergency number, beside the answer and also without a
model; June never says that it called anyone; and "I am so tired today" gets none. The
number is decided; the signs and the words are not.

### Tidy when you next touch it

- Nothing uses `path_for` (`vault.rs`) and `is_ours` (`link/daemon.rs`); 27 more public items
  are used by tests alone, 18 of them in `june-screen`.
- Two types are named `Origin` (`june-agent/src/entry.rs`, `june-harness/src/compaction.rs`).
- Test files near the 1,000 lines: `server.rs` 987, `loop.rs` 972. Split by subject.
- `about_june` has no test card in the bench.

## Later

### Desk

Waiting for the founder's time: the test of the window, the look of U2, U5 and U6.

| Slice | Work | Done when |
| --- | --- | --- |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the back panel and the period screens uses seven-segment or LCD looks. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U5** Back panel | "Unscrew the back" of June (founder, 2026-12-22): a terminal-style view of every step as it happens, what June was offered, what it picked and what a rule refused, each request that left the computer, and a lamp per part. June's own commands work there; it is no system shell. A model's written thoughts are labelled as such, never as the proven reason. | A fault shown in the panel names itself and offers the command that repairs it; the panel shows no key. |
| **U6** The eye's path | The eye moves only up and down between the windows, changing size, never side to side; it takes the centre at its largest when June is idle, when June speaks first and when the person calls it (founder, 2026-12-22). It grows step by step into June's mark. | A recorded stream moves the eye with no sideways travel. |

The routines list and budgets wait for the first real routine.

### Engine

- E1 closes when a real Anthropic turn leaves a verified receipt, once the founder adds the
  key.
- The first connector that uses the network needs a VM with a recording proxy; the stranger
  on Telegram, the last of the [first sandbox
  targets](docs/alignment.md#first-sandbox-targets), needs the bot.

### Last

Telegram and the desk scene come after everything above (founder, 2026-12-16), and so does
a wider command line (founder, 2026-12-22).

| Slice | Work | Done when |
| --- | --- | --- |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **C1** Command line | Commands for the features that have settled, starting with `june ask`: one question in, one answer out, as text or JSON. | A script asks June a question with no window open. |
| **U4** Desk scene (parked) | The lab 014 scene around the screen (a room relit by the real sun, the monitor casing, the residents), drawn by `june-desk`. | The founder reopens it; no code before then. |

## Open questions for the founder

The four questions of 2026-12-23 are answered: B3 to B7.

**Later:**

- The core voice: approve or edit the draft in `lab/017-node-library/`, with the wording for
  curiosity within "western behaviour borders". The agent drafts every node that ships, with
  its tests; the founder approves it (2026-12-22).
- The first benchmark: synthetic routines come first (2026-12-14). Later, five tasks you
  actually repeat in life and work, each with how often, which apps or data it touches, and
  what "done" means. Real data stays in `lab/private/`; tests use synthetic copies.
- Production loop defaults: the turn limit, abort grace and retry policy, after measuring
  fixture rounds and host cancellation.
- The look: the eye on a real screen, its breathing rate (`BREATHING_HZ`) and design round 6's
  items; fonts, all together, OFL only (2026-12-16); the main pages and which personal cell
  ships first, once June's use of the screen shows what it needs.
- The Anthropic key (`june key set anthropic`), which closes E1; the Telegram bot token from
  BotFather, needed at E5.
- Which tools and skill packs ship with June. Whether a task is a thing of its own on the
  desk, or a line in the chat. A calendar needs a small native bridge: may June have one?
- TLS crypto: ring stays; aws-lc-rs adds post-quantum key exchange (X25519MLKEM768) for 8 more
  packages and 0.5 MB, measured 2026-12-12.
- **A `.june` file** (founder, 2026-12-23): save one person's whole set-up on their own
  computer, to move June elsewhere. Light (settings, skills, habits), or with memory and
  conversations too? Researched before it is built; it holds the most private data June has,
  so what it leaves out, and a password on it, come first.
- The business model (lab 003). SQLite for recall is frozen until recall is built.

The agent's own research topics, in order, are at the top of `research/INDEX.md`.
