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
| The `.june` file, or moving June to another computer | [june-file](docs/june-file.md) |
| Anything that saves, sends or starts a program | [alignment register](docs/alignment.md) |

Finished work is one line each in [landed.md](docs/landed.md); experiments are in
`lab/README.md`, research in `research/INDEX.md`, both private.

## Status

| Part | State (2026-12-25) |
| --- | --- |
| Engine | One conversation owner streams chat from local and remote models, with a receipt before each request and a durable save. Tasks compile from the vault's `skills/` under agent profiles and run through a journal, with grant checks, `script`, pinned MCP tools and a context limit. |
| Daily life | Habits, notes and reminders, each with "Undo"; June knows itself; it says what it lacks. June can run in the background, after the person agrees. |
| Desk | A live conversation in a native window: send, steer, stop, approve or decline, see what left the computer, set up a model or a key. The eye is at round 5's fidelity. |
| Repo | Rust only: nine crates, 330 locked packages, unsafe code forbidden. 921 tests: 24 s with nextest, 57 s with `cargo test`; a push's CI 58 to 82 s. |

### Handoff

1. **The founder has begun to try the build** (2026-12-25: one question in the window). Still
   to try: a fact about themselves, and the settings, where nobody has pressed each button in
   a window yet. What they find comes before any new feature.
2. Then [Next, in order](#next-in-order): U5a, once they have explored its design. F11b3 has had its first try: shown by the
   Mac's own log, not seen by the founder.

Try the desk with `cargo build --release -p june-daemon -p june-desk`, then
`target/release/june-desk`; or `june chat --vault DIR`, with `--resume` for the last
conversation.

### Gaps today

**Safety**

- A push tests Linux only. Windows and macOS follow each night that `main` changed,
  so a session reads last night's run at its start.
- On Windows nobody has looked at who else can read the vault, and June does not know the
  local date there: it notes no facts and refuses a habit.
- Only macOS confines a program June did not write.
- June misses quiet words of danger, such as "I can't see the point in going on"
  (F15).

**What is saved**

- June can still note a fact on health, money, faith, politics or sexuality that sounds
  like a routine ("I sing at Mass every Sunday"); it is shown with Forget. On sentences
  nobody tuned on, Gemma 4 E4B let 1 of 22 private ones through and qwen3:8b 3 of 22.
- June changes a note only while it has one line, and takes out one thing at a time.
- After an undo the conversation still says "Saved", and the model reads that.
- The local model can still save a number nobody said. The window shows each saved
  line, and the person can correct the files. June's checks on what the model claims
  and saves read English only.

**Reminders and the background**

- With the window closed, June in the background keeps a reminder's time, but the
  person sees it only when they open the window (F11b3). A reminder cannot repeat.
- June asks to run there at the vault's first reminder only; a vault that had one
  before shows the switch in the settings, and so does one whose first
  reminder was set in `june chat`. Card and switch have not been looked at on a
  screen yet, nor tried against the real launchd from the window.
- The background has no entry in the readiness list.

**The local model**

- June asks once more, without tools, when a small model refuses a question (M2f). That adds
  about 2 s where June truly cannot do a thing, and to about a fifth of the good answers,
  which hesitate in their first sentence. It knows English refusals only. In the real
  program 3 of 10 easy questions still got a vague answer ("it depends on a few things").
- June asks Ollama how much the loaded model holds before it answers a message, and sums
  up in time; a routine does not ask yet. Its own first request takes about 1,310 tokens
  (measured 2026-12-23), so also Ollama's smallest usual size, 4,096, carries a short talk.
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

### With the founder at their Mac

**F11b3** The Mac notification. *Done when* a reminder reaches the person with the window
closed. It needs an app bundle: a small one made with `osacompile` is the idea, and
whether a click on it opens June needs one try on the founder's Mac, only while they are
there (founder, 2026-12-23). June's words at the first reminder then lose "I cannot send
a notification yet". On the same visit: look at the background card and its switch, close
the lid once for a real sleep, and update June once to see an older one replaced (B7).

### Features

1. **U5a** Look behind the cover, first version (founder, 2026-12-25: build it next): the live
   steps of one request, read only: what was offered, what June picked, what came back, what
   a rule refused, each request that left the computer. No commands yet. *Done when* a
   recorded stream shows each step in order, a refusal names its rule, thoughts are labelled
   as the model's own words, no key can appear, and it is looked at in three sizes.
2. **F5e** The hello of day one, and at most one question a day, asked by code: the last part of
   [getting to know the person](docs/tools-and-skills.md#getting-to-know-the-person). *Done
   when*, on a test's clock, a new vault gets one hello and never a second; a day has one
   question at most, tied to what the person just said; none touches health, money, faith,
   politics or sexuality; and none comes with the switch off or while a task runs.
3. **J3** Memories and conversations in the [`.june` file](docs/june-file.md#steps) under a
   pass phrase. *Done when* its line on that page holds.
4. **F6** Own skills ([design](docs/tools-and-skills.md#built-in-and-the-persons-own)).
   *Done when* a skill folder dropped into the vault works in the next message. A broken
   one is named while chat goes on already (F6a).
5. **F7** June adjusts itself, within the [three
   classes](docs/tools-and-skills.md#june-knows-itself). *Done when* "answer shorter from
   now on" works and can be undone, and a request inside an untrusted document changes
   nothing.
6. **F8** Own tools: a local MCP server the person adds. *Done when* a sample server is
   added, reviewed, used and removed without editing a file of June's.
7. **U3e** The colours in the settings: by the time of day, or one family always, and still
   or moving. Today the window opens in the day's colours at every hour. *Done when* the
   window changes by the clock on a test's time, and a choice holds after it closes.
8. **U3f** A held change can be edited before it is approved: Approve, Change, Decline
   (founder, 2026-12-24); the fact card gets its "Fix" with it, until then the person edits
   the file. *Done when* the words the person changed are the ones saved, and
   the receipt shows both.
9. **U3c** The local model fetched from the window. *Done when* a new user reaches a first
   answer without a terminal.
10. **M2g** Ollama's models that run on its own computers, offered and clearly marked (founder,
   2026-12-24). Until then June leaves them out of the list and refuses one asked for by name.
   *Done when* they stand in a group of their own that says where the words go, the same rules
   hold for them as for every other route that leaves the computer, a routine never picks one by
   itself, and Ollama's own models here still say that nothing is sent anywhere.
11. **F9** A door for another AI on this Mac, over MCP (founder, 2026-12-25: planned, not
   built). Off until the person switches it on, with a sign while someone is connected. The
   visitor may do all that June may, through the same dispatcher, rules, receipts and Undo,
   so that a larger model can stand in for June's own in tests. *Done when* a visitor sets,
   finds and undoes a note in a test vault, a rule refuses it what it refuses June, and
   nothing answers with the switch off.

Then the rest of daily life, planned with the founder first: the day page, food, a calendar
as the first outside connection, health, recall, consolidation and a model router.

### At the very end

Before anyone but the founder uses June (founder, 2026-12-23): **F15**, a fixed help line.
*Done when* a message with signs of danger to someone gets a line from June's code that
names 112 or the person's local emergency number, beside the answer and also without a
model; June never contacts anyone, nor says that it did; and "I am so tired today" gets none. The
number is decided; the signs and the words are not. One plain line at most: June is a tool,
not a doctor (founder, 2026-12-24). The small-talk wording waits with it.

### Tidy when you next touch it

- About 27 public items are used by tests alone, 18 of them in `june-screen` (counted
  2026-12-23).
- Two types are named `Origin` (`june-agent/src/entry.rs`, `june-harness/src/compaction.rs`).
- Files near the 1,000 lines: `loop.rs` 918, `providers.rs` 915, `talk.rs` 905. Split by
  subject.

## Later

### Desk

Waiting for the founder's time: the test of the window, the look of the settings, U2, U5
and U6. The settings are plain until then (founder, 2026-12-24).

| Slice | Work | Done when |
| --- | --- | --- |
| **U0f** Moments | Colour is the everyday look; the others are moments with a trigger. Everyday: the three families, with braille and ASCII touches. Screensaver: the centre eye on the family's sky. Night: the black eye in dark glass for quiet hours, sleep and late night. Multitask: the split stage while several outputs run. Share and customise: the ten period screens as filters on an exported still, or pinned as the person's look. | Each moment enters on its trigger in a recorded stream and leaves on its end; nothing but the back panel and the period screens uses seven-segment or LCD looks. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U5** Back panel, after U5a | "Unscrew the back" of June (founder, 2026-12-22): a terminal-style view of every step as it happens, what June was offered, what it picked and what a rule refused, each request that left the computer, and a lamp per part. June's own commands work there; it is no system shell. A model's written thoughts are labelled as such, never as the proven reason. | A fault shown in the panel names itself and offers the command that repairs it; the panel shows no key. |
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

None holds up the next step. Later:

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
- The business model (lab 003). SQLite for recall is frozen until recall is built.

The agent's own research topics, in order, are at the top of `research/INDEX.md`.
