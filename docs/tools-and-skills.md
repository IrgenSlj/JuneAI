# Tools and skills

How June gets a tool, a skill or a feature, and what each must bring. What comes next is in the
[plan](../PLAN.md#next-in-order).

## June's own tools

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

## What June ships

First-party Rust adapters supply core tools: `own.rs` in the daemon lists
what June ships, and `own/` holds one file for each family.

- **Who allows a tool.** The catalog grants what June ships; the vault's core
  names what a task may use; a skill can only ask for less. A new vault's core
  names June's own tools, one by one. No wildcard: a tool from a later source
  must never become allowed by an old file.
- **Older vaults.** When a vault opens, a `core/node.json` that equals, byte
  for byte, one June wrote earlier is replaced by today's, because nobody chose
  it. An edited one is the person's and stays; they add a tool's name to its
  `tools.allow`, and its effect to `caveats.effects`, to use it.
- **What a tool says.** The result tells the model; a short line from the same
  code tells the person in the window.
- **Habits** are lines such as `- 2026-12-22 walk: 30 minutes` in
  `habits/2026.md`. June appends, changes a line only when asked, and reads the
  files anew for each question. Code does what a small model gets wrong: it adds up, finds the
  date of "Sunday" and of "last week", and refuses a day to come.
- **Notes** are one file each, `notes/2026-12-22-boiler-code.md`, with the
  title as the heading. A repeat makes a second note; June writes over one only
  when asked to change it, and only while it has one line. June searches every Markdown file in `notes/` and the folders in it,
  also the person's own; a word that few notes hold decides which comes first.
- **Changing and taking out** (`own/change.rs`, `own/out.rs`). When the person's
  own words ask for a change, the tool that saves such a thing puts the new line
  where the old one was; what they left out stays. A correction that holds both
  numbers ("3 coffees, not 2") and fits one newest entry is done by June's code
  before the model reads the message. `take_out` removes one entry,
  reminder or note, or ticks a reminder. June's code picks the old line; when more
  than one fits, or none, nothing changes and June asks. Every write is read back
  from the file before June says that it is done, and a claim to have changed
  something with no such call is caught like a claimed save.
- **Undo.** What June saved carries its undo in the result's `details.undo`: the
  file with the line, or with a note's SHA-256. The window shows "Undo", and
  `POST /api/undo` takes out that one line, or the note's file, or puts back how it
  was before (`details.undo.was`), while it still reads as June left it; otherwise nothing changes and the person is told.
  Only `habits/`, `notes/` and `reminders/` can be named. The conversation keeps
  the call, so June may still say that it saved it.
- **June looks first.** Asked "What was the boiler code?", a small model says
  that it does not know and offers to look; other words in the prompt did not
  change that. So when a question, or "look up …", shares a telling word with a
  note, June's code makes the `find_notes` call before the model reads it
  (`Run::opening`). It is journaled and shown like any call, with no tokens
  counted, since no model wrote it. Two limits: only for a model on this
  computer, since another company's gets a note only when it asks for one, and
  not for a question about a saved habit.
- **June knows itself.** `about_june` answers from what the running task was
  given (`own::Moment`): the model and what it reads at once, the tools
  offered, where files are, what leaves the computer, and why a call in the
  answer before did not go through. That reason comes from the history this
  task may read, so none crosses a scope. A remote model gets the vault's name
  and not its path. For a plain question about June, its code makes the call
  first, as for the notes.
- **What June says is what June did.** A small model at times writes "I've saved
  it" with no call. June's code (`own/claims.rs`) looks at each reply that
  would end a chat turn. If it claims a save or a reminder and no tool wrote
  anything, a line under it says so, in the window, in `june chat` and in the
  conversation's file. The model is then asked once more, without that reply
  (`Run::refute`); a second false claim gets the line and ends the turn. The
  cause is that a model copies its own sentences: after four saves it claimed
  the fifth. So in later requests a short "I saved…" reads `Done.`, while the
  call and its result stay. English only. A question about the past, thanks and
  a text the person wants written are left alone: the claim can be true there.
- **A refusal is asked for once more.** Offered tools, a small model takes "How
  long do I boil an egg?" for a task that lacks one, and says so. When a chat
  reply on this computer refuses in its first sentence and no tool was tried,
  June withdraws it and asks once more, with no tools and its words for a talk
  without them (`own/refusals.rs`, `Run::bare`). The second reply stands, so
  "I cannot send messages" is still said. The person never sees the first: June
  keeps a sentence that begins like a refusal until it ends. The journal keeps
  both. English only.
- **A time of day is no amount.** The model saves "slept at 1am" as one hour.
  When the number it gives stands in the person's message only as a time,
  June's code writes it as they said it: `sleep: at 1am`. A zero nobody said
  is left out.
- **A past day they named is kept.** The model leaves "yesterday" out, and the
  entry would count for today. June's code then takes the one past day from the
  message, but not from "since Sunday" or "more than yesterday".
- **Saved only when it is theirs.** After a few saves the model also saves "my
  sister has a new job". Each tool of June's own knows the person's message.
  `save_note` refuses when they did not ask to keep something, and has June
  ask; "yes", or up to three words in any language, answers that.
  `save_habit` refuses what another person did, and a sentence about something
  else unless it has a number or the habit is a usual one or was saved before.
  Words for a change inside a longer sentence make June ask.
- **A reminder is a task in a file**, `- [ ] 2026-12-24 09:00 call my mother`, by
  the computer's clock. The model hands over the person's words for the time
  and June's code reads them; what it cannot read, June asks. A message that asks
  for a reminder and names no day or time sets none, whatever the model filled in.
  The wake loop tells each once, also in quiet hours, and the window shows it until it is ticked.
  `rung.json` holds which were told, so a restart repeats none; one more
  than five minutes late says so.

## Built in, and the person's own

A **skill** is text: how to do something. A **tool** is code: it does it. A
skill can ask for a tool; it can never grant one.

| | Built in | The person's own |
| --- | --- | --- |
| Skill | A reviewed node with `SKILL.md` and `node.json` | A folder in the vault's `skills/`. `SKILL.md` alone is enough: without `node.json` it gets the narrowest limits, no tools and no authority |
| Tool | A Rust adapter in the daemon's catalog, for what June does itself | A local MCP server, the one way in for outside code. June shows its tools and what each may do; the person adds it, and June pins that version ([how](#a-persons-own-tools)) |

- **Loading** (`own/skills.rs`). A skill is read when the message is sent, so a
  folder dropped into `skills/` works in the next one. Its text goes to the model
  only when it is opened, through the read-only `read_skill`, and the window shows that.
  - *A model elsewhere* gets the list, each skill's name and what it is for (30 at
    most, 200 letters each), and opens the one that fits.
  - *A model on this computer* gets no list. June's code opens the skill whose name
    the message says, or two telling words of its name and description, when the
    message asks for something and not about the past. "Skill" beside the name always
    does. English only, but for that last one. Why: with the list before it, a small
    model answered "How long do I boil an egg?" with "there is no specific skill for
    that". With June choosing, 22 of 24 were right on `qwen3.5:4b` and 24 of 24 on
    `qwen3:8b` (2026-12-30: eight messages three times, four of them with a skill).
  - Opening one neither adds a tool to the chat nor takes one away. A skill with
    `steps` is run as a task and not read. Other files in the folder are not read yet.
  - A core that the person has edited needs `read_skill` in its `tools.allow`.
- **A broken skill stops only itself.** June leaves its folder aside, names it
  in the readiness list with what is wrong, and works with the rest. Only the
  core and the chat node must load; where the vault has none, June's own stand in.
- **No store.** Skills and tools come from files the person placed.

## A person's own tools

The person names a program that speaks MCP over its input and output, and, if it
should work on something, one folder, in the settings under "Tools of your own". Code:
`added.rs`, `server/tools.rs`; in the window `talk/tools.rs`, `stage/tools.rs`.

- **Look, then add.** `POST /api/tools/look` starts the program behind walls, asks for
  its tools and keeps nothing. The answer is all that the model would read: each tool's
  words and inputs, without letters that nobody can see, and the folders it reads. Its
  `seal` stands for the whole. `POST /api/tools/add` looks again and adds only what has
  that seal. `GET /api/tools` lists them, `POST /api/tools/remove` takes one away; both
  count from the next message, and a removed tool is refused at once.
- **June looks first.** Where a question on this computer shares a telling word with a tool that only
  reads and needs no input, June's code makes that call before the model reads the question
  (`own/programs.rs`): a small model says that it cannot know. Between two that fit alike it makes none.
- **The walls** (`env::Confined`, macOS only): no network, no other program, and to read
  only its own folder, its parts and the folder it was given. A program that fetches or
  starts another (`npx`, `uvx`) is refused with words.
- **The internet, through June** (`added/way.rs`; founder, 2026-12-31: ask once per address).
  The walls have no door. A tool names its addresses in `_meta` as `june/addresses` (4 at most,
  public names only), which the person reads in the look. In a call it sends June the request
  `june/fetch` with a `url`; she answers with `status` and `body`. She asks by GET over https,
  adds no key and follows no redirect, 8 pages a call, 128 KB and 10 seconds each. The receipt
  (`tool.fetch`: the program, the host, a hash that binds the address) is written first. Before
  the first request to an address nothing goes: the person reads the whole address that would be
  asked. After their yes June makes the same call again, and that address is asked unseen from
  then on. "Ask me again" in the settings takes it back; a new look does too.
- **What was read there may give orders.** Once an answer has read something from the internet, a
  further call goes out unseen only if each word and number in it stands in the person's own
  message; any other waits for them. Later turns do not read the page again. A tool that changes
  something cannot name an address yet: that, keys and sending more than an address come later.
- **What it may change.** A tool that its program calls read-only runs unasked, and then
  the folder it was given cannot be written: the claim is held, not believed. Every other
  call waits for the person, who can change it first (as with any held change), and only
  that one call can write there. If it then fails, June says that she cannot tell what it
  did.
- **Pinned.** June keeps the hash of the program, of its script and of what each tool
  takes. If one differs, she does not start it and says so; the person looks again. Files
  beside the script are read by the program and not hashed: the walls hold for them too.
- **Only in the person's own chat.** No routine, visitor or vault can call an added tool:
  the list stands in `tools.json` beside June's settings, does not travel in a `.june`
  file, and a vault that names such a tool gets nothing.
- **Bounds.** 8 tools a program, 16 in all; 300 letters of words a tool; 15 seconds to
  look, 30 for a call; 8,000 letters of an answer. An answer is marked as external data.
- **A sample to try:** [`plants.pl`](examples/plants.pl). Put it in a folder of its own
  with a folder `data` that holds `plants.txt`, one plant a line. The line is
  `perl ~/plants/plants.pl ~/plants/data` and the folder `~/plants/data`. One that asks the
  internet: [`weather.pl`](examples/weather.pl), which needs no folder.

## Searching the web

Off until the person switches it on, in the settings under "Skills and tools" (F17, founder,
2026-12-31). Code: `search.rs` (the requests), `own/web.rs` (the tool, and the words a message
asks for), `tasks/outbox.rs` (after the yes).

- **Asked for.** On a model on this computer June's code reads the wish ("search the web for
  ...", "look up ... online") and takes the words out of it; a small model offers a search too
  often. A larger model may ask by itself. A routine, a visitor and a vault cannot.
- **Shown.** The call waits like any held change. The person reads the exact words and whom they
  go to, and may change them first. Nothing has left yet.
- **Sent.** After the yes, one request each goes to Wikipedia (English) and to Marginalia, an
  open-source search engine with an index of its own. Neither needs an account or a key of the
  person's. A request holds the words, how many pages June wants, and June's name and version. Each
  leaves a receipt first (`web.search`: the host, and a hash that binds the words). If neither
  answers, the search still waits.
- **Read alone.** The client then sends one fixed line, and June's code hands the model what came
  back: at most 8 pages, 900 letters of each, marked as external data. In that turn there is no other
  tool, so a page that gives an order can start nothing. Later turns leave the pages out and keep
  the answer. June opens no page itself, and lists the addresses under the call.
- **Terms.** Wikipedia's texts are CC BY-SA 4.0. Marginalia's shared key and its results are for
  non-commercial use (CC BY-NC-SA 4.0): a paid service would need a key of its own. It keeps
  addresses in its logs for up to a day.
- **Changeable.** `Places` holds both addresses, so another engine can take a place.

## The door for other programs

Another AI program on this computer can use June's tools (`june mcp`, over MCP on standard
input and output). It is closed until the person opens it in the settings.

- **The visitor sits where the model sits.** Each call is a task in a conversation of its
  own, "Visit from …": the core's list of tools, the grants, the journal and the tools' own
  checks are those of June's model (`tasks/visit.rs`). The person reads there what it did
  and can undo it.
- **The person's words come with each call**, in `said`. A tool that saves only what was asked
  for holds the call against them. A program that lies there is not stopped by this: the rule
  is against a model's mistakes, the switch and the sign are against a program.
- **It counts as elsewhere.** June cannot see where a visitor takes what it reads, so each
  result leaves a receipt before it goes, and what June knows of the person is not told.
- **The sign.** A program is in for as long as it holds a stream open; no call runs without
  one. The window shows who is in, with the button that closes the door, and that ends the
  stream at once.
- **What the switch does not do.** A program that runs as the person can read their files with
  or without June. The switch decides what June does for it.

## June knows itself

The facts in every request stay short. For more, June has one read-only tool
about itself, `about_june` (founder, 2026-12-22;
[how it works](#what-june-ships)). It tells the model, the tools, where
files are, what leaves the computer, the person's skills and the rule behind a
refusal. Routines and short chapters on how June works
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

**Built: how long the answers are** (`answers` in the settings: short, normal, long). June's
code, not the model, reads the wish ("answer shorter from now on"), and only in the person's own
sentences: nothing after a colon, a quotation mark or a line break, and no sentence that is
about someone else or about one answer. It then calls `set_answers` itself, which reads the
message once more. The tool is offered in no other message, to no routine and to no visitor. The
call shows with Undo, the settings have the same three choices, and a `.june` file carries it.
Each message of the person's then has one line about it among the facts of now. The colours are chosen
in the settings. Thinking and the local model stay in the person's hands until they ask for more.

## Getting to know the person

On by default for June's own person, and for nobody else (founder, 2026-12-22,
who also approved this design and what waits for Keep). A hello under a minute on day
one; later at most one question a day, tied to what the person just said. Every
note is shown as it is made, with Keep, Fix and Forget. Interests and routines
file themselves; people, names and age wait for Keep; June never asks about
health, money, faith, politics or sexuality. The notes are plain files in `me/`,
each with the person's own words and the date. No request to a model elsewhere
carries any of them; one about another person never will unless the person allows it.

How it works: once June has answered, code cuts the message to the person's own
sentences, so nothing quoted, pasted, translated or invented is left. If one speaks
of "I" or "we", the same model on this computer names the facts in it, and code
keeps those whose words were said and that last: no plan, wish, mood or single day.
Then June asks that model, once for each fact, which kind it is. Only a clear answer
of a light kind (work, home, hobby and the like) lets it be filed or shown; health,
money, faith, politics, sexuality, trouble, any other answer and none leave it out. A
few plain words, such as "diabetic", leave it out whatever the model says. A model can
be wrong; the plan holds the counts. June can save such a thing as a note when asked. A filed fact shows until the next message, a
waiting one until it is answered. It needs a model on this computer that is not
under strain, and a task that may save.

A message that her closing or a crash cut off stands in `unheard/` and is heard at the next start,
which may load its model unasked (founder, 2026-12-31): `resume` in `tasks/listen.rs`. A new message
goes first; one that no model answers waits on, for 7 days at most.

June tells the model what it knows: the newest 15 facts of each file in `me/`, and any
line the person wrote there, only for the person's own message, a model on this
computer and a task that may save. "Stop getting to know me" in the settings ends the
noting, the using and the asking; the files stay.

June asks by code, never by a model. A new vault gets one hello: a name, a first wish and where
the words go. Later June asks one question a day at most, about a pastime the person just told of,
and only where each word they said is on a list of harmless ones (`own/asks.rs`): "I play chess"
gets one, "I play chess with my husband" none. So June asks about no other person either. "Answer"
begins a message in the field, which the person finishes and June listens to as to any; "Not now"
and the next message end the question. None is asked while a task runs.

## Readiness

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

`POST /api/readiness` tells what June needs and whether it has it, for the model
the body names or the one last used: one list, read by the window and by
`june doctor`. A feature adds its own minimum to `readiness.rs`.
`POST /api/providers/ollama/open` starts Ollama and answers once it listens. The
window calls it at a press and nothing else does; Ollama goes on after June ends.
`POST /api/providers/ollama/fetch` has Ollama get a model from its own library, again only
at a press, and only one that June offers on this computer; it leaves a receipt. One at a time.
`GET` on the same address tells how much is here, and `…/fetch/stop` ends it; Ollama keeps what
is here for the next try. It ends with June, too. A window that lacked a model goes on with the
new one, for the person pressed for it.
A model on this computer that gave no answer stops June once: the next look says
that it could not run and offers another, and the look after that tries it again.
Ollama also hands requests on to its own computers, for models whose tag ends in `cloud`. They
are a route of their own, `ollama-cloud`, marked as outside this computer: June offers those
whose price she knows, asks through the Ollama here, and holds them to the rules of every route
that leaves. The person signs in to Ollama, not to June, so June cannot see which account it is
and counts them all as one. On the route `ollama` she still refuses such a model, for there she
says that nothing is sent anywhere; so a routine for this computer never reaches one.

Each unmet need speaks as June: what is wrong, and one thing asked of the
person. The window shows these words after the conversation as June's own turn,
which is never saved and never sent to a model; a need that leaves June able to
answer is told once, and it is among the facts of each request, so the model can
say it when it matters. A message that brought nothing because June was stopped
is kept in the window. After the repair it goes by itself, but only to the model
the person sent it to; for another model it returns to the field. A task that
asks it again leaves the failed try out of its history, so a model reads the
message once. If a word or a tool call came of it, June does not ask again.
