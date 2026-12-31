# Landed slices

One line per finished slice: what it proved, and the numbers worth
keeping. The tests are the evidence, and most slices were also checked by
removing their rules one at a time. The commit message holds the detail; for
the slices up to E7b it is in `git show 5d3eff7:docs/landed.md`. The order of
work is in [PLAN.md](../PLAN.md#next-in-order), the rules in the
[harness contracts](harness-development.md).

## Harness and loop

- **H1** Node library: loads in any file order; every graph, step and
  template error has a vector; a 20,000-node chain needs no recursion.
- **H2** Compile: load order leaves the prompt ID alone and a rule edit
  changes it; a tool beyond the caveats is never offered.
- **H3** Task reducer: an empty calendar ends `silent` with no model step; a
  failed check leaves the task open.
- **S1** Reducer split by topic, every file under 400 lines, the same tests.
- **E4a** Tool dispatch: a failed `Dispatched` commit runs no call, and a
  grant withdrawn after compile is refused before the tool runs.
- **E4b** Usage and budget: tokens, money and wall time each end a task; a
  missing count ends `unmetered`; a waiting preview outlasts the wall time.
- **E4c** Script tool: a program returns what direct calls give; fuel, call
  cap, write tool, lost grant and oversized value each stop it.
- **E4d** Compaction within a run: old results are cleared first, then
  summarised; the person's messages stay whole; the record rebuilds the request.
- **E4e** MCP over stdio: only pinned tools run; a changed schema, a bad reply
  or a revoked grant ends typed, with no call.
- **E4f** Capability catalog: one catalog feeds compile, dispatch and checks
  for HTTP and `june chat`. The shipped one is empty.
- **E4g1** Destination: a node kept on the device gets 403 on a remote route.
- **E4g2** Context window: a request past the model's window is not sent.
- **E4g3** Price: a dated table of first-party prices meters each task; a
  remote model outside it is refused; a new vault allows one dollar.
- **P2a** Profile compile: a profile only narrows; a style edit changes only
  the prompt.
- **P2b** Profiles on the task path: study's requests hold no personal event,
  and each profile continues only its own exchanges.
- **C1** Context records: a remote task records its route and key id before
  the model call; each saved key gets a new random id.
- **C2** Continuation by scope: an exchange is reused only under its own
  route, key and profile, and the count left out is told.
- **X1a** Approval park: `Parked` commits before the preview shows, and
  `Decided` before the host commits.
- **X1b** Specialist replays: Ludwig and Confustudio previews run through the
  driver with no change to June's types.
- **X2** Host decisions: an approved change is applied once through a restart
  or a crash on either side of the write; an unknown outcome is told, never
  guessed.
- **F1** True facts: June's own code tells the model the date, what June
  cannot do and where the words go, in every request. First-day trial,
  qwen3:8b, 20 answers: false claims 16 before, 1 after (June
  offered to ask again when the time comes).
- **F2** Readiness: one list of what June needs (folder, skills, model, date),
  each with what is wrong and the repair. The window shows it before the first
  message and after a failed answer, and goes on by itself once repaired;
  `june doctor` prints it.
- **F9** June asks for help itself: what it lacks, in the first person, as its
  own turn in the conversation; a message it could not answer is answered after
  the repair without being typed again, and a model reads it once.
- **F3** Habits: `save_habit` and `read_habits`, over one Markdown file a year
  that the person may correct. The window shows what June's code saved; a new
  vault's core allows June's own tools, and an older core nobody edited follows.
- **F10** Notes: `save_note` makes one Markdown file for each note and never
  writes over one; `find_notes` searches them by word, with the person's own
  files and folders among them. For a question that a note may answer, June's
  code searches before a model on this computer speaks.
- **F13** What June says is what June did: a reply that claims a save no tool
  made gets a line that says so and is asked for once more without it, and
  "slept at 1am" is saved as a time, not as one hour.
- **F14** Only what is theirs: June keeps a note only when asked, and otherwise
  asks; another person's news is no habit; and it answers from what it knows,
  such as how a boiler works.
- **F11a** Reminders while June runs: "remind me tomorrow at 9" is a line in the
  person's file, told once in the window, through a restart, and late if the
  computer slept.
- **F12** Open Ollama: when it is closed, one button starts it, as an app or as
  Homebrew's command, and June answers the message it kept. Only a press starts
  it, and two presses start one.
- **F16** Tool pick-up in the shipped program: "my brother slept ten hours" is no
  habit of the person's, "look up what the plumber charges" searches the notes,
  and a model that this computer cannot run is said, with another offered.
- **F17** June searches the web, off until switched on: the person reads the exact words and
  says yes, then they go to Wikipedia and Marginalia, each with a receipt first. The turn that
  reads the pages has no other tool, and later turns leave the pages out
  ([how](tools-and-skills.md#searching-the-web)). Tested on made-up pages.
- **F4** June knows itself: which model it is, what it can do, where files are,
  what leaves the computer and why something was not done, from the running task.
- **F11b1** "Undo" beside each line June saved takes that line, or the note, out
  of its file, and leaves what the person has changed since.
- **F11b2** June asks at the first reminder to run in the background; one press
  switches it on, another in the list of models off again.
- **B4** June changes, moves and takes out a habit, a note or a reminder when
  asked, reads each write back before it says "done", and "Undo" brings the old
  one back; 28 of 28 in the bench's `change` set on qwen3:8b.
- **B4a** A reminder needs a day or a time in the person's own message. The model
  made one up in 6 of 6 tries; June's code now sets nothing and asks when.
- **B4b** "Yesterday I ran 5 km" counts for yesterday when the model leaves the day
  out, as it did in 2 of 2 tries.
- **F13a** "I'll remember that" with nothing saved counts as a false claim too.
- **F0** The server's 32 routes stand in one table (`server/routes.rs`), and four
  that only said "not available yet" are gone.
- **B4c** A day may be written out, "Thursday, 24 December 2026", as gemma4:e2b
  hands it over; a weekday that does not fit its date is refused.
- **J1** `june export` and `june import`: set-up and skills in one [`.june`
  file](june-file.md), without keys or paths of the computer. Skills arrive
  switched off.
- **J2** The same in the window: make a file, drop one on it, see what it would
  do, open it, take it back; read a skill and switch it on or off.
- **J3a** `june export --lock`: the whole file under a pass phrase, in the public age format,
  with our own scrypt. All 78 public test files that apply open or are refused as they say.
- **J3b** `--parts memories`: facts, notes, habits and reminders in a locked file, each once,
  beside what is there. A fact from a file waits for the person's word before June uses it.
- **J3c** `--parts conversations`: whole, or with `--compact` only title and days. A longer one
  replaces its beginning, one that parted ways comes in beside it, and what was erased stays so.
- **J3d** The same in the window: private parts ticked in, a pass phrase typed twice, a locked file
  opened with it and taken back.
- **M2a** A busy Ollama is waited for, up to 5 s instead of 0.8: June called it
  absent, or sent a request without knowing how much the model holds.
- **M2b** One task at a time uses a model on this computer, a routine gives way
  to the person's message, and June frees the model she loaded before another.
  A message stopped before its request sends none; one in five did.
- **M2d** June loads no model that does not fit in memory and says so; a routine waits
  while a Mac is hot, short of memory or below half its battery; short of memory, June
  frees her model after each answer. The numbers are in `computer.rs`.
- **M2c** June names up to three free models that leave the computer half its memory, with
  size and one line why, best first by her own tests, and starts with the best one there.
- **M2e** A routine that found no calm moment says so in one line, with the reason, "Run now"
  and "Leave it".
- **M2f** Gemma refused easy questions ("How long do I boil an egg?", "I do not have a tool for
  that") when tools were offered: 9 of 22, and 0 of 22 without them. June withdraws such a
  refusal and asks once more without tools: 57 of 78 right becomes 73, on the 20 questions
  not read before 14 and 19; 22 of 22 things June cannot do are still said. Two
  clearer wordings of the first request made no sure difference.
- **Own words first** A day the person calls today stays today: after midnight the model made "this
  morning at 9" into tomorrow. One word of a short note now answers an open question ("Where
  should I put the fern?"). Both had failed once with Gemma 4 E4B; 3 of 3 right after.
- **F5a** to **F5c** June hears facts: code cuts a message to the person's own words, the
  local model names facts, code keeps those said and lasting. Gemma 4 E4B: 78 of 79 facts
  and 0 of 64 traps by the final rules, tuned on these sets; in the real program 20 of 25
  and 0 of 20 on the last set, 2 of the 5 missed being health, left out on purpose.
  Forget leaves no line. The next answer waits no longer.
- **F5g** The model names the kind of each fact, and only a light one is noted: a list of
  words had let "I can't eat shellfish" through. Unread sentences: Gemma 4 E4B 1 of 22
  private ones let through, 2 of 24 light ones held back; qwen3:8b 3 of 22 and 0 of 24.
- **F5d** June uses what it knows where it fits, on a model on this computer only, and one
  switch in the settings stops both noting and using. Gemma 4 E4B: 69 of 78 by the trial's
  rules, which let a refusal pass; in none of the 36 where a fact had no place was one named.
- **F5e** A new vault gets one hello, and a day one question at most, asked by code about a
  pastime they just told of; an answer begins in the message field.
- **F6a** A skill that does not load stops only itself; June names it and
  goes on. Before, one such folder in `skills/` stopped every chat.
- **F6** A skill folder dropped into the vault works in the next message, also with a
  `SKILL.md` alone. A model elsewhere picks from a list; for one on this computer
  June's code picks: 22 of 24 right on `qwen3.5:4b`, 24 of 24 on `qwen3:8b`.
- **B5** Six contracts: where to look, who may call and which test holds, for the
  loop, context, tools, memory, permissions and verification.
- **B6** One list of what the model reads: who wrote each part, why, its size and
  what goes first. `about_june` and the label read it; a sentence added past it
  fails a test against the bytes sent. June no longer says that it sums up a long
  conversation: old results go first, the words stay, and what does not fit is
  not sent.
- **B7** After an update the window says that the June in the background is the
  old one, and one press replaces it.

- **C2** A summary for what a long conversation grows out of: written after the
  answer, made void by an edit, erased with the conversation, and cut short for the next
  message. With one `qwen3:8b` answered 12 of 12 questions about the left-out half, without 2.
- **L5** No empty and no false answer about a change that waits (2026-12-30, `qwen3:8b`): a
  call to a tool that is gone came back as nothing, and June asks once more; "Did you note
  it?" while the change waits was a false yes in 8 of 8, and with the fact before the
  preview in none; after a decline 16 of 16 say so.
- **L4** An ordinary day with `qwen3:8b` (2026-12-30): "it was 3 coffees, not 2" is put right by
  June's code before the model reads it (two such messages, three times each: 0 of 6 before, 6 of
  6 after, in 1 s instead of 3 to 5); "add to that note" adds to it instead of making a second
  one; asked which of two, June takes "the one about Piet" for an answer; no "Done." for nothing.
- **F9 door** Another program may visit: `june mcp` against a running June saves, finds and
  undoes a note; a save nobody asked for is refused as for June's model; closed, it says
  nothing on its standard output; closing it ends the visit (four tests of the daemon, one of the window).

## Journal, daemon and receipts

- **R0** Driver: group commit takes five syncs for the brief and three for a
  quiet day; a failed commit runs nothing.
- **R1** Journal file: 43 fixture lines pin format 1; a cut at any byte keeps
  every earlier group; a damaged line fails closed.
- **R2** Receipt gate: journal, receipt, refusal and provider failures are
  four distinct results.
- **R3** Daemon owner: one owner per conversation; a process killed in a model
  call resumes `interrupted` and runs no tool again.
- **E3a** Items: every prefix of a journal projects to a prefix of the whole.
- **E3b** Events over SSE: a dropped client gets each committed event once, in
  order.
- **E3c** Tasks over HTTP: a second start while one runs gets 409.
- **E3d1** Interrupt: ends a held reply at once with one aborted answer.
- **E3d2** Live text: live events then the record hold the same items as the
  record alone.
- **E3e**, **E3h** Cues: thinking, working, waiting, idle; a passed check gives
  `passed`.
- **E3f** Receipts v2: a salted hash continues the format 1 chain, and the
  chain verifies with the salt deleted.
- **E3g1** to **E3g3b** Erasure: preview, fence, recovery at each of four
  boundaries, and confirmation; receipts keep their hashes and gain one
  tombstone.
- **E3i** Egress coverage: model listings and local probes leave a receipt too.
- **P1a** to **P1e4** One turn path: HTTP turns and `june chat` share the node,
  the owner and the journal; the thread's Markdown and the receipts stand
  with `.june/` deleted; edited turns keep their edits.
- **P1c** Vault lock: a second daemon on a vault is refused.

## Routines, background and sandbox

- **E6a1** to **E6a3** Scheduler: `at`, `every` and cron in the person's zone,
  no catch-up; seven empty days make no model request. The zone reader agreed
  with a reference on 5,166 readings in 418 zones.
- **E6b1** Changes wake a routine: one change starts at most one task, through
  restarts, closed hours and refusals.
- **E6b2** Attention: news waits for the allowance and the quiet hours, and a
  restart gives no second allowance.
- **E6c** In the background: launchd restarts a killed June within the minute,
  and `off` leaves only the log. Passed on a CI Mac and on the founder's.
- **E7a** Confined children (macOS): of 25 things a child tries, the 18 that
  lead out fail. A start takes 22 ms against 4 ms.
- **E7b** What acts outside waits: a call that sends, spends, deletes or
  declares nothing is held for the person, whatever the node or model says.

## Desk

- **U0a**, **U0e1** Eye: eleven states with round 5's values, springs within 2%
  at their settle time, blinks at least 1.2 s apart.
- **U0b**, **U0d** Colour and palette: text at 4.5:1 and graphics at 3:1 on every
  surface. Terracotta 6 stands in for 5, which no ink reads on, until a UI study.
- **U0e2**, **U0e3** Iris: the ring keeps 3:1 on all 13 grounds, warm by
  default; `--spectrum` shows the design file's hues.
- **U0g** Rail and **U0h** panes: one guard and one undo; panes cover the stage
  exactly and keep their least size.
- **U0c1**, **U0c2** Window: all 44 stills within one 8-bit step of the design's
  renderer; 5.4 to 8.5% of a core while breathing, no frame when settled or
  minimised; first frame 143 ms (median), nearly all of it the window toolkit's.
- **U1a** Link: finds or starts the daemon, and resumes after a cut stream or a
  restart on another port.
- **U1b1**, **U1b2** Conversation: a frame's layout takes 0.05 ms with 5,000
  blocks; a refused message stays in the window with the reason.
- **U1c1** Steering: words sent while June works join the running task, or come
  back to the field.
- **U1c2** Receipts drawer: opens in 0.45 s on 36,000 receipts.
- **U1d** News: a routine's result shows once June may tell it.
- **U3a** Models drawer: the person chooses what answers, with its place and
  price. (Its commit says 28 rules were broken in the check; about 21 is right.)
- **U3b** Keys in the window: a provider's key is typed, tried at once and
  removed in the models drawer, through `june key` on standard input.
- **U3c** A model for this computer fetched from the window: a new person presses once, sees how
  much is here, can stop it, and gets a first answer with it; no terminal and no web page.
- **U3e** The colours in the settings: as the computer is, one of five that stays, or by the hour
  (ceramic from 6, smoked amber from 18, observatory from 22), and moving or still. The window opens
  in them, and a `.june` file carries them.
- **M2g** The models that Ollama runs on its own computers stand in a group of their own, outside
  this computer: eleven with a known price, asked through the Ollama here, under every rule for
  what leaves; signed out, June says how to sign in
- **F8** A tool of the person's own: a program is looked at behind walls, read on a card,
  added as it was seen, used by June, kept over a restart and removed, all in the window. It
  has no network; a call that changes something waits for the person (macOS only so far).
- **U3f** A held change can be changed before it is approved: its words stand in fields, the changed
  ones are sent, and the journal and the conversation keep both (a receipt holds hashes only). The
  fact card has "Fix": the person's own words are filed in place of what June noted.
- **F7** June adjusts herself: "answer shorter from now on" sets how long her answers are, shows
  Undo and stands in the settings; a text the person brings cannot ask for it.
- **U3d** Settings: one button at the foot leads to every choice in the window; how much of
  June's work shows (little, some, all) now does what it says.
- **C1** A long conversation goes on: past what the model can read, June leaves out the oldest
  exchanges whole and says so, instead of stopping.
- **U3h** White in the computer's bright mode and charcoal in its dark one, by default;
  `--family` still opens the window in one of the colours.
- **U3g** Replies drawn as written: bold, slanted, headings, lists and code, read by
  `june-screen/src/reply.rs`, also while they still come.
- **U5a** Look behind the cover: the steps of one message in order, what was offered and
  picked, which rule refused, and what left the computer; no key shows.

## Measurements behind a decision

- **M1** Local model (2026-12-17, lab 033): qwen3:8b stays the default, the only
  one with faithful briefs (5 of 6 complete, thinking on). qwen3.5:9b picks
  tools best (20 of 20) but narrates actions that never ran.
- **M1b** Thinking off (2026-12-19): 2.1 s a brief against 12 to 16 s, with the
  same 2 of 2 passes; off is the default for that route and model.
- **E4** Procedure or tools (2026-12-21, lab 039): success ties (22 and 26 of
  30); the procedure needs about half the prompt tokens and 40% of the model
  time, so it stays. Given only the date and city, the tools arm invented a
  brief 3 of 3.
- **G1**, **G2** Dependencies: own code replaced four crates; a second version of
  a crate fails `cargo deny`.
- **G3** CI time bound: about twice the slowest of ten green runs; 12 minutes
  for the Rust job until ten runs with the window stack reset it.
- **G4** Crate labels: every crate has a description and a layer. `core`, `llm`
  and `harness` span layers and could split if a user needs one part alone.
