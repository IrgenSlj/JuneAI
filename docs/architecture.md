# June architecture

This page describes the target design. See [current
status](../PLAN.md#status) for what runs today, [features](features.md) for product scope,
[Rust patterns](rust.md) for implementation and the [alignment
register](alignment.md) for enforcement and gaps.

## Principles

1. **Sans-I/O core.** Codecs, the agent loop, the compaction planner and the
   scheduler are pure state machines: inputs in, effects out. The runtime
   performs the effects. Every run replays from its journal in a test.
2. **Durable state has an owner.** The run journal records dispatch and
   recovery. Markdown is the readable vault record and receipts record
   egress. A specialist host owns its document and committed edits. A
   transient preview and a saved result have distinct states.
3. **The kernel owns every effect.** The harness computes restrictions.
   The runtime and host enforce them at dispatch. Route file and process
   operations through `Env` and outbound requests through the egress gate.
4. **Frugal by construction.** An event or a person starts work. Run
   deterministic checks before inference. Reuse an eligible prefix only
   while its evidence remains permitted. Silence is a valid outcome.
5. **Grounded.** An answer stands after its checks pass. Claims point to a
   vault entry, a connector record or a committed tool result.
6. **An engine other apps can use.** The engine knows nothing about June's
   persona, wellness skills or interface. June is its first product;
   Confustudio and Ludwig can embed the same crates or talk to the daemon.

## One assistant, one task path

A profile changes how June approaches a job. A thread stays readable
across those changes. The model receives a scoped selection of evidence.
The procedure owns its steps and required checks. A host retains authority
over each real change. An approved routine can prepare an outside action
and hold it for the person.

```text
person via client     approved routine     specialist request
        └───────────────────┼──────────────────────┘
                  daemon resolves intent
                            ↓
        harness compiles target with profile restrictions
             and selects permitted context
                            ↓
        owner drives Task → zero or more agent runs
                            ↓
        runtime commits intent and checks live authority
                ↙           ↓             ↘
       gated model    scoped read     held proposal
                ↘           ↓             ↙
            typed evidence → checks → outcome
                            ↓
            visible thread and protocol items
```

This is the flow of work. The layers below describe code ownership.
[Task preparation](harness-development.md#starting-a-task) defines the
boundary between daemon and engine.

## Shape

```
clients   desk (native Rust) · Telegram · CLI · TUI later · other apps
          ──────── protocol: threads, items, events, cues (commands + SSE) ────────
                                                            (june-protocol)
june      product: persona, skills bundle, channels, connectors, server,
          launchd service, composition root                 (june-daemon)
runtime   kernel: effect executor, journal store, egress gate,
          Env hosts, receipts, scheduler clock, secrets port (june-runtime)
harness   node library, agent and model profiles, tool loading,
          context engine, memory, task reducer, policy      (june-harness)
agent     loop state machine, journal entries, request building, tool
          definitions and argument schemas                  (june-agent)
llm       stream vocabulary, provider codecs, catalog, faux provider
                                                            (june-llm)
core      ids, canonical JSON, hashing, receipts, labels, vault
          formats                                           (june-core)
```

Dependencies point down. `june-protocol` depends on no June crate.
The desk depends only on protocol and screen among workspace crates.
`core`, `llm`, `agent`, `harness`, `screen` and `protocol` do no I/O and
run no async runtime. `june-runtime` holds the reusable synchronous driver.
`june-daemon` owns the async runtime and June's product configuration.

| Crate | Holds |
| --- | --- |
| `june-core` | Ids, canonical JSON, receipts, the thread format, the send plan |
| `june-llm` | The stream vocabulary, SSE, partial JSON, the OpenAI-compatible and Anthropic codecs, the faux provider |
| `june-agent` | Journal entries, the loop, request building and fitting, resume, argument schemas |
| `june-harness` | Node manifests and compiler, agent and model profiles, tool scope, prompt identity, the compaction planner, the MCP message codec, the script VM, what starts a routine and when June may speak first, the task reducer |
| `june-protocol` | Items, events, cues, method names, the words for a decision, and the file by which a client finds the daemon |
| `june-screen` | All the desk decides: the eye, colour and palette, the rail and panes with one guard and one undo, a conversation's items and blocks, its receipts in words, and what can answer the person, with prices |
| `june-runtime` | The driver with group commit, the journal file, the receipt gate, the tool router that rechecks grants, the `script` tool, the `Env` process port and its confined form, MCP over stdio, and the projection of records into items and cues |
| `june-daemon` | The server, vault, receipts, chat, secrets, catalog, wake loop and the owner that drives one conversation's tasks |
| `june-desk` | The window: the renderer and its pacing, the link that finds or starts the daemon, the session that talks to it, the field and the drawers; `--shot FILE` saves a picture |

## Model layer (`june-llm`)

- One stream vocabulary for every provider: start, text, thinking, tool
  call (arguments streamed as partial JSON), usage, stop. Stop reasons:
  `stop`, `length`, `tool_use`, `refusal`, `error`, `aborted`. A refusal
  (Anthropic `refusal`, OpenAI `content_filter`) is never used as an answer.
  Codecs never panic or throw; a failure is a final message with `error`.
- OpenAI-compatible chat and Anthropic Messages have request encoders
  and incremental decoders. Add protocols such as Responses or Gemini
  as integrations need them. HTTP stays behind the host's egress gate.
- Catalog per model: protocol, context window, output limit, inputs (text,
  image, audio), thinking levels, prices, cache rules, and kind: chat,
  embedding, speech, image, classifier. Classifiers answer typed yes or no
  questions cheaply; they drive routing, wake-ups and checks. Today the
  catalog holds ids, names, context window and output limit, read from the
  provider's model list, and a dated table of first-party prices and
  limits copied by hand. The table's prices are indicative: each person
  checks the rates for their own account. A send asks for at most 16,000
  output tokens, lowered to the model's limit. The window less that output
  is the task's context limit; the listing wins over the table, and a
  model in neither has no context limit. A task is metered at the table's
  price, and a remote model outside it is refused.
- Keep the route, account, model and options fixed through a task. On the
  measured Ollama route the CLI defaults to thinking off for qwen3:8b.
  A changed setting breaks logical prefix reuse.
  Switch at a new task boundary. Re-evaluate the destination and history
  first. Keep opaque reasoning within a compatible provider conversation.
  Never rewrite signed blocks or forward them to another model.
- Keep the reusable prefix stable across requests. Measure cache reuse
  for each supported provider before tuning session settings. The daemon
  reports observed cache reads and writes with the saved turn.
- A faux provider with scripted replies drives every engine test.

## The loop (`june-agent`)

```rust
impl Run {
    fn step(&mut self, input: Input, out: &mut Vec<Effect>);
}
// Input:  Prompt | ModelDone | ToolDone | Steer | FollowUp | Abort | GraceOver | Exhausted
// Effect: Append | CallModel | Summarise | CancelModel | RunTools | CancelTools | Done
```

The host performs effects in order and stops the run if an append fails;
the next load ends that run `interrupted`.
Stream deltas go from the host to clients and never pass through the loop;
the loop sees the finished message. The task reducer handles checks,
silent outcomes and approval parking. The driver receives time from
the host. Keep schedule events outside the loop.

- **One result per call.** Every call in a reply gets exactly one result
  before the next model request or the end of the run. June owns call ids:
  a provider id is kept if it matches `[A-Za-z0-9_-]+` and is unique in
  the conversation, otherwise June mints one. A result June writes itself
  is an entry that says why: `error` (unknown tool, invalid arguments, the
  tool failed), `not run` (abort, a reply cut at the output limit, a crash
  before it started), `aborted` (stopped while running; may have partly
  run) or `interrupted` (a crash while it ran).
- **Batches follow declared effects.** Calls are handled in model order
  through a reader-writer barrier: adjacent read-only calls can share a batch.
  Any other call, including one that declares nothing, runs alone.
  The current router executes calls serially. Commit dispatch before tool
  execution. Record results as they finish and list them in model order.
- **Steering and follow-ups.** Steering is appended in arrival order after
  the batch's results and before the next request; pending steering keeps
  the run going even after a reply with no calls. Follow-ups start the next
  run. Steering still pending when a run ends early returns to the host as
  undelivered, never dropped. A client steers with
  `POST /api/threads/{id}/steer`. The answer comes once the words are in the
  journal, or says that the task was stopped or failed before it read them.
  With no task running, or one already complete, the answer is 409 and the
  words can start the next task.
- **A reply cut at the output limit** runs none of its calls; each gets
  `not run` asking the model to issue it again. A cut reply with no calls
  ends `cut`.
- **Turn limit.** An optional limit from the host, checked after a batch's
  results are recorded and before the next request. At the limit the run
  ends `budget` with no model call. The default is open. A host's own
  budget ends the run the same way: it sends `exhausted`, the batch runs,
  and the next request is not sent.
- **Abort.** Cancels the stream or the running tools. The host owns a short
  grace window: calls that report in it keep their real results, the rest
  get `aborted`, unstarted calls get `not run`, and a late result goes to
  the receipt only. The window's length is open.
- **Resume.** A journal whose run has no end entry ends `interrupted`. A
  call with a dispatch entry and no result gets "outcome unknown, not
  re-run"; one without gets `not run`. Nothing calls a tool or a model
  until the user acts.
- **Text is never a call.** Call-shaped JSON in a reply's text stays text.
- **Refusals and provider failures** are not appended as replies
  (alignment M8); the run ends `refused` or `failed`.
- Later, at alignment checkpoints: yield checks (rules, a classifier or a
  small model can send an answer back with a reason) and after-run work
  (file the meal, update a habit).

| Outcome | When |
| --- | --- |
| answered | a reply with no calls, nothing queued |
| cut | the reply ended at the output limit with no calls |
| refused | the provider declined |
| terminated | every tool in the batch asked to stop |
| budget | the turn limit or the host's budget |
| aborted | the user stopped it |
| interrupted | a crash cut it; found on resume |
| failed | a provider error |

## Journal and durability (`june-agent` entries, `june-runtime` store)

- One linear journal per conversation records execution. Preserve IDs
  across replay and branch creation. See [continuation and recovery](harness-development.md#continuation-and-recovery)
  for scope records, legacy histories and corrections to Markdown.
- Only committed items are durable. Live text may disappear on a crash.
  A later draft checkpoint should bound this loss to one second. Measure
  the cost before choosing the write interval.
- The driver writes the appends that guard an effect as one group and
  syncs once before performing the effect. On Apple targets std's sync is
  `F_FULLFSYNC`, the only call that survives power loss. A failed sync is
  never retried: the driver stops and recovery reopens the journal.
- One writer per journal, held by a file lock. Each record is one JSON
  line that carries its format version. Bytes after the last newline
  belong to a commit that never returned, so reopening cuts them; a
  damaged complete line fails closed. Markdown threads stay the readable record of visible turns; SQLite
  is a rebuildable index of journals, memory and connector data.
- Start with an approval checkpoint that holds no active run. Deduplicate
  submissions by request ID. Record the dispatch ID before any external
  mutation. Reconcile unknown outcomes at the owner on reopen. A fresh
  attempt can follow confirmed host state or a host idempotency guarantee.
- One in-process owner drives each active conversation. Consider leases
  if multiple scheduler owners are introduced. A scheduled fire uses an
  exclusive journal keyed by routine ID and nominal slot time. A crash
  after creating the journal consumes the slot even if the task never starts.
- Before June edits its own skills, routines or memory, the kernel takes a
  checkpoint the user can restore.

## Kernel (`june-runtime`)

- **Effects.** The executor takes the loop's effects and performs them:
  persist, call a model through the egress gate, run tools through `Env`,
  park, emit to clients, compact.
- **Env.** The process port uses an argument vector without a shell,
  a bounded line reader and a timeout. On macOS its confined form gives a
  child only the folders it names and no network. File access through the
  port, whole-call limits and confinement on other systems still need work.
- **Egress gate.** Every model request, listing page and readiness probe
  requires a durable receipt per attempt. Without an open vault there is
  no log, so none is sent. Cover each future channel, connector and web
  request. A receipt records an attempt.
  It cannot replace a destination or data check.
- **Receipts.** The existing hash chain covers egress. For local tool
  completion use the committed dispatch/result pair and host evidence.
  Consider signed tool receipts when an integration needs independent
  verification across an authority boundary.
- **Secrets.** Keychain on the Mac (service `ai.june.app`, one account per
  route), memory-only fakes in the sandbox. A key enters through `june key set`
  on hidden standard input, also when it is typed in the window, and leaves
  only as a header to its own route's host over HTTPS. A key the provider
  refuses is kept, with the provider's words beside it: some refuse one that
  only lacks a permission. Never in prompts, logs, receipts, the environment or
  process arguments.
- **Transport.** rustls with ring and the webpki roots; HTTP/1.1. The client
  never follows redirects and never retries: a retry is a new send with its
  own receipt. Connect and handshake time out at 15 s, silence at 5 min,
  a whole model listing at 30 s. A credential goes only over HTTPS, and no
  URL carries userinfo.

## Context engine (`june-harness`)

- [Agent profiles](harness-development.md#agent-profiles) constrain
  compilation. Keep the requested target, its mandatory steps and its
  checks. Filter history by current permissions before compaction.
- Compile stable identity, rules, selected procedures and ordered tool
  specs before a run. A prompt ID identifies that projection. Time,
  observations and current targets go in the dynamic context: June's own
  code writes the date, what June can and cannot do and where the words go
  after the instructions, once per task. A skills
  catalog or memory index can be added when a task needs discovery.
- Freeze the compiled plan for a task. Recompile changes at the next task
  boundary. Recheck live grants before each effect.
- Budget the output reservation, instruction and tool cost, and recent
  history against the selected model's measured context capacity. Set
  compaction thresholds per profile after measuring the fixture runs.
- Bound tool output first. Keep evidence references for narrower reads
  and add scope-bound, deletable spills when the host needs them.
- Foreground compaction cuts at a completed conversation or tool-batch
  boundary. Keep recent history, the task checkpoint, selected skill
  scope and pinned rules. Summarise older context with evidence references
  and their provenance. The journal keeps the raw entries subject to
  erasure. Try one overflow recovery only after a compacted request fits
  its budget. Measure cost across both attempts.
- Memory promotion is a separate, user-governed action. It can reuse
  verified evidence already produced during a run.
- Untrusted content (mail, web, messages) enters wrapped as data.

## Tools (`june-agent` registry, `june-runtime` execution)

- A result has three channels: `content` for the model (terse), `details`
  for clients (rendered as a card, zero tokens), and `structured` for
  host checks. Failure travels as a typed result.
- Metadata: effects (read, write, send, spend, delete), `replay`, callers
  (model, tools, both), exposure (eager or deferred), argument schema,
  output schema, card schema. Effects decide concurrency: only read-only
  tools are eligible to run together. An MCP server's read-only hint counts only for a
  server the user trusts.
- Effects also decide what waits. A tool that sends, spends, deletes or
  declares nothing, and any MCP tool that is not read-only, never runs on
  the model's word: the router holds the call, the person reads its exact
  arguments, and only their approval has the tool's writer act. No node,
  profile or autonomy level lifts this. A task holds one such call; a data
  step that would need one fails.
- Arguments are checked against our own compiled JSON Schema subset before
  every call, whatever the provider promised (`june_agent::schema`). June's
  own tool schemas are closed objects and an unknown keyword fails the
  build. A call that fails gets an error result listing every problem by
  path, then the arguments it sent; nothing is coerced or repaired yet
  (lossless coercion waits on the local eval).
- The first compiler emits a fixed tool set from node requests, installed
  definitions, live grants and task restrictions. Compare authorised
  deferred search against that fixed baseline when a larger catalog
  creates measured cost or selection problems.
- Native tools, MCP and script subcalls use the same dispatcher. The
  harness parses MCP and executes bounded script bytecode as pure state.
  The VM yields one tool intent at a time with an identity for its result.
  It can branch, loop and transform JSON using the compiled tool scope.
  The kernel owns dispatch, disk and network effects.

## Skills, routines and extensions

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
  code tells the person in the window, so neither relies on the model's word.
- **Habits** are lines such as `- 2026-12-22 walk: 30 minutes` in
  `habits/2026.md`. June appends, never rewrites, and reads the files anew for
  each question. Code does what a small model gets wrong: it adds up, finds the
  date of "Sunday" and of "last week", and refuses a day still to come.
- **Notes** are one file each, `notes/2026-12-22-boiler-code.md`, with the
  title as the heading. June never writes over one, so a repeat makes a second
  note. June searches every Markdown file in `notes/` and the folders in it,
  also those the person put there; a word that few notes hold decides which
  comes first. There is no index to keep in step.
- **Undo.** What June saved carries its undo in the result's `details.undo`: the
  file with the line, or with a note's SHA-256. The window shows "Undo" beside
  it, and `POST /api/undo` takes out that one line, or the note's file, while it
  still reads as June wrote it; otherwise nothing changes and the person is told.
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
  a text the person wants written are left alone, since "I've saved it" can be
  true there.
- **A time of day is no amount.** The model saves "slept at 1am" as one hour.
  When the number it gives stands in the person's message only as a time,
  June's code writes it as they said it: `sleep: at 1am`. A zero that nobody
  said is left out.
- **Saved only when it is theirs.** After a few saves the model also saves "my
  sister has a new job". Each tool of June's own knows the person's message.
  `save_note` refuses when they did not ask to keep something, and has June
  ask; "yes", or three words or fewer in any language, is an answer to that.
  `save_habit` refuses a sentence about someone or something else, unless it
  has a number, or the habit is a usual one or was saved before.
- **A reminder is a task in a file**, `- [ ] 2026-12-24 09:00 call my mother`, by
  the computer's own clock. The model hands over the person's words for the time
  and June's code reads them; what it cannot read, June asks. The wake loop tells
  each once, also in quiet hours, and the window shows it until it is ticked.
  `rung.json` holds which were told, so a restart repeats none; one told more
  than five minutes late says so.

Local Agent Skills provide
selected `SKILL.md` procedures with `node.json` metadata. A later skill
catalog can disclose names and brief descriptions before loading supporting
resources on demand. New file revisions apply at the next task boundary.
Routines add a schedule, active hours, a pre-check, a budget and a typed
outcome. Start MCP integration with one vetted server and a synthetic
workflow. See [capability wiring](harness-development.md#capability-wiring)
for the transport, approvals and conformance cases.

## Memory

- `me/` holds readable user memory. Filter the capped `me/MEMORY.md`
  index and topic files by the same scope as other evidence. Load only
  relevant, permitted entries. The person can inspect, correct and delete
  them. A read grants no permission to promote a fact into memory.
- `june/`: June's character and principles, plus a dated daily log.
- Recall: FTS5 over vault, journals, memory and connector copies first;
  local embeddings later; recency decay.
- Consolidation runs in quiet hours and proposes a diff the user accepts.
  Memories written from untrusted input carry their provenance.

## Connectors and the outbox

Core connectors (calendar, mail, contacts, health, files) sync into local
copies under `data/`. June reads the local copy: fast, cheap, offline and
private. A change becomes an event that can wake a routine. Writes (send,
post, pay, delete, accept) wait in the outbox for explicit release.
Allow cancellation before dispatch and offer undo only where the host
supports it. Record the attempt and check the result. MCP covers the
long tail.

## Channels

Telegram is the first planned external channel, scheduled last in the
[plan](../PLAN.md#last). Use the Bot API over HTTPS with long polling, so June needs no
open port and no server. The bot answers only its paired owner; replies go
back to the chat they came from. Telegram bot chats are not end-to-end
encrypted, so every message is an egress receipt with a label saying so.
Photos (meals), voice notes and documents come later in the same adapter.

## Proactivity

An event or a scheduled slot wakes a routine. Check for new work,
active hours and remaining budget before any inference. A local
classifier can help when needed. The routine may stay silent, notify
the person or prepare an action within its authority. One-shot `at` and
elapsed-time `every` use a half-open launch window. Deterministic jitter
delays the opening, and expiry is measured from the nominal slot. A
wakeup can start only the most recent slot while its window is open and
its dispatch time is within local active hours. Wall-clock recurrence
uses numeric five-field cron with inclusive ranges, lists and steps. A
bare wildcard leaves the other day field in control. When both day
fields are restricted, either one can match. Cron can launch only in the
current local minute and uses the first occurrence of a repeated minute.
The daemon's clock adapter reads named zones from the Unix system TZif
database and evaluates footer rules beyond stored transitions. It
withholds unspecified time and minutes without a valid local start.
The daemon's wake loop reads the wall clock, starts each due slot through
the shared task path, and sleeps until the next window opens, a minute at
most. A routine runs a procedure: a target without steps has no prompt
and ends open. It may start only a target whose autonomy is outbox or
unattended; a refusal claims nothing. A silent slot writes no thread.

A routine may wait for a source. The source tells June that it changed and
when, never what: the task reads that through its tools, as data, so
nothing that arrives reaches a prompt through the trigger. The change, not
the slot, names the conversation. One change therefore starts at most one
task, however often it is told, and the source tells its last change again
when June starts. The routine's schedule says when it may start: at most
once in a slot. Changes in between share the next slot, and a change
outlasts closed hours, a suspend and a refusal.

What a routine ends with is news, unless it ends silent. June holds the
telling, not the work: a routine may finish at night, and its news waits
until June may speak first. The person sets how many times a day that is
and the quiet hours. One telling covers all that has gathered, and it is
counted in the vault before June speaks, so a restart gives no second
allowance. Nothing is dropped, and approvals wait like the rest.
`POST /api/readiness` tells what June needs and whether it has it, for the model
the body names or the one last used: one list, read by the window and by
`june doctor`. A feature adds its own minimum to `readiness.rs`.
`POST /api/providers/ollama/open` starts Ollama and answers once it listens. The
window calls it at a press and nothing else does; Ollama goes on after June ends.
A model on this computer that gave no answer stops June once: the next look says
that it could not run and offers another, and the look after that tries it again.

Each unmet need speaks as June: what is wrong, and one thing asked of the
person. The window shows these words after the conversation as June's own turn,
which is never saved and never sent to a model; a need that leaves June able to
answer is told once, and it is among the facts of each request, so the model can
say it when it matters. A message that brought nothing because June was stopped
is kept in the window. After the repair it goes by itself, but only to the model
the person sent it to; for another model it returns to the field. A task that
asks it again leaves the failed try out of its history, so a model reads the
message once. If a word or a tool call came of it, June does not ask again.

`GET /api/news` lists the reminders told and not ticked, which
`POST /api/reminders/done` ticks, and what the person has not seen and whether
June has told it; `GET /api/news/events` streams what June has told, the whole list
each time it changes; `POST /api/threads/{id}/seen` takes one off.

## Policy seam

Apply the intersection of procedure limits, caller permissions, profile
restrictions and current grants. A decision about a specific preview
binds the proposal, host session, target and revision; the outbox applies
it once, or says that it cannot tell. A configuration
change cannot authorise an outside action. Test policy rules with both
matching and non-matching examples. Use the [register](alignment.md) to
track which checks run today.

## Protocol and clients

The console uses `POST /tasks`. The streaming `POST /turns` adapter
selects the same chat node, compiler, owner and receipt gate. Its label
reports the selected conversation and draft in `totalChars`, the
compiled instructions in `systemChars`, and in `withheld` the earlier
exchanges left out for another route, key or profile, which `POST /tasks`
also returns. Both take an optional `profile`, the id of an agent profile
in the host's catalog: an unknown one is refused, and none keeps the
default. The preview runs the pure first
step without a credential or a write. The streaming label comes from the
request at the gate. The adapter saves the user turn after the receipt
and before dispatch, and emits `saved` after the journal and thread commit.

Server-sent events (SSE) update items
by ID. Protocol v1 defines the client vocabulary, including methods still
awaiting a handler. Each committed event's seq and item id are anchored
to the journal record that made it, so `Last-Event-ID` resumes after a
drop with only what was missed, and new projection rules move no id a
client holds. A reply shows as it streams, as one live item between
two records' seqs that is never saved; it is removed just before the
reply's record, so a client holds only committed items once a reply ends.
A record that changes what its task is doing also gives a cue: thinking,
working with the count of open tool calls, waiting on the person, then
idle or an error code naming the open outcome. The daemon serves them at `GET /api/threads/{id}/events`,
following the journal file as tasks commit. The console uses authenticated
loopback HTTP. Future headless clients can add JSON-RPC over stdio, print and JSON output, or
an editor adapter when a consumer needs one. Keep the same task path.

## The desk

A native Rust client drawn with egui and egui-wgpu, no web engine. It
attaches to the running daemon, or starts one as a child and holds its
stdin open, so that daemon exits with it. `june serve` writes its port,
token and protocol to `endpoint.json` in June's config folder, readable by
its owner alone, and holds `endpoint.lock` beside it; a client believes the
file only while the lock is held, and waits while the lock is held with no
file: that daemon starts or ends. The desk's link is a thread with a
blocking HTTP client of its own: it passes on each event once and in order,
and when the stream is cut it looks for the daemon again and resumes after
the last event. `june-screen`'s `Conversation` turns the events into items.
The desk never calls a model or touches the vault: what it shows comes from protocol
v1, and what it changes goes back as a protocol call. `june-screen` holds
everything it decides (the eye, colour, layout); `june-desk` only draws.

The conversation is one column on the stage, at most 640 points wide, that
stays at its foot while words arrive. Only the blocks in view are laid out;
the rest are known by their height. It opens on the last 200 blocks, and a
step back adds 200 without moving the words in view. A tool call is one line
with its state, and its result under it folds to three rows. Until the fonts
are chosen, the desk reads the platform's own: PT Sans and PT Mono on macOS.

The screen is a stage and a rail. The stage shows what the task needs:
mostly one clean view, split only while several outputs run. The rail is a
row of tiles along the bottom or top, or a column on a side; every tile has
the same grammar (a label, one value, one line, a dot where there is
meaning), and pane heads use it too. The eye has its own rail cell, or sits
in a stage corner or the centre.

| From the loop | On the desk |
| --- | --- |
| Cues | The eye's state: idle, listening, thinking, working (open tool calls), waiting on the person, held (count), error (code), quiet; a passed check shows confident for 0.9 s |
| Text items and live text | The conversation |
| Tool calls and results | Cards drawn from the result's `details` |
| Held items | The rail's held cell, where the person releases or drops each |
| Receipts | The receipts drawer, read from the log with `GET /api/receipts?thread={id}`, and the console. Protocol v1's `receipt` item stays unused: the log is the one record |
| Layout proposals | Shown only after `june-screen`'s solver accepts them |
| News | The newest above the field, and how many more, with a button that opens its conversation in place of the open one; "Back" returns. It is seen once its conversation shows how it ended and nothing in it waits for the person |
| Notices | A line on the stage |

Three eye inputs belong to the desk: typing shows listening, privacy is
the person closing the eye, and sleep the machine sleeping; sleep wins
over privacy, and privacy over typing. A confident moment they hide is
lost, and a catch-up replay never shows one. The eye never shows a state
the loop is not in.

June arranges the screen. Rules in `june-screen` pick the rail's edge from
the screen's shape and the content: the bottom by default; the leading
side for tall content or a screen wider than 2:1; the top when the
content's controls sit along its bottom. The stage keeps at least 80 × 24
cells; where no edge leaves that, the rail folds to the eye alone. June
moves the rail only when the content changes, never during input, at most
once every 2 minutes, and never off an edge the person pinned; a loop's
layout proposal passes the same rules. Each change shows a cue on the
rail's layout cell for 10 s; Cmd+Z or the cue undoes it, and the layout
history keeps it after the cue fades. These specifics are platform
defaults until the founder's UI studies.

Colour is the everyday look: three palette families by time of day
(ceramic, smoked amber, observatory), with text at WCAG 4.5:1 and graphics
at 3:1. Ink follows a lightness rule, secondary ink mixes toward its tile
as far as 4.5:1 allows, and the meaning colours (accent, accent 2, cool,
held, now) are fitted to each surface by lightness alone. The eye merges
with its ground: housing, blades and interior are lightness steps on the
ground's colour, and only the iris carries colour, at 3:1 against
everything it touches. Its hues stay between 47° and 328°, so it is never
red, and its chroma at 0.07 or as much as sRGB allows, so it is never
white. By default it is warm, its hues 47° to 100°: the states differ by
expression, and error's low chroma makes it the cream-white one; June may
choose the design file's green, teal and blue instead. Black (night), the console, the split stage and the period screens
are moments with a trigger. Only the eye and a showing cue animate, and
nothing does while the desk is hidden or settled.

## Integrating specialist hosts

June owns the user conversation and delegates specialist work. Hosts own
their open documents, native commands and manual workflows; see
[code ownership](harness-development.md#code-ownership-and-reuse).

- **As crates.** A native composition drives the pure loop and compiler
  with app-specific tools and the runtime ports needed for that run.
- **As a service.** June's client protocol exposes threads and run control.
  A specialist adapter uses its host's command surface.

## Data layout

Target vault layout. Keep personal data outside the repository. Durable
approval and recovery records must survive deletion of derived state.

```
~/June/
  me/            MEMORY.md index and topic files
  june/          character.md, principles.md, log/YYYY-MM-DD.md
  threads/       visible conversations as Markdown (existing format)
  journals/      machine record per conversation, append-only JSONL
  skills/        library nodes: each folder a SKILL.md and node.json
  routines/      routine files
  notes/ plans/  as before
  outbox/        outward actions awaiting human release
  receipts/      YYYY-MM.jsonl hash chain (existing)
  salts/         one per conversation, binding its receipts' bodies
  news/          one per routine result the person has not seen
  told.json      how often June spoke first today
  erasures.json  durable conversation ids fenced before erasure
  data/          connector copies: calendar, mail, contacts, health
  .june/         derived indexes and disposable caches
  .june/daemon.lock  held by the daemon serving the vault
```

## Infrastructure

- **On the Mac.** `june background on` has launchd run June from login to
  logout, so routines wake with the window closed; `off` ends that. It is
  the person's choice and off until then: the window asks once, at the vault's
  first reminder (`details.offer` of the result), and keeps the switch at the top
  of the list of models. It runs that command itself, for the daemon it switches
  off may be the one it talks to. launchd starts June again after a
  failure, at most once a minute, and leaves it after a clean stop. One
  writable daemon per vault, held by an OS lock. A daemon takes
  `endpoint.lock` before it opens the vault and frees it after the vault has
  closed; the one launchd starts waits for that lock, so it takes over from
  a window's daemon when the window closes. Keys in the Keychain.
  [What stays on the Mac](../README.md#take-june-off-a-mac). Asleep, it runs
  nothing: a reminder is told within a minute of waking, late after five.
- **Development.** One Cargo workspace and lockfile. Follow the
  [gate and CI matrix](../AGENTS.md#gate).
- **Testing.** Unit tests beside the code, shared fixtures in
  `tests/fixtures/`, recorded provider streams, fault injection on every
  persistence path, replay tests, a simulated clock for the scheduler. A
  reproducible failure becomes a contract test in the owning crate
  ([how](harness-development.md#lab-to-engineering)).
- **Sandbox.** macOS confines each program June did not write (Seatbelt,
  through `sandbox-exec`). Later, a disposable Linux VM with fake services
  and a recording proxy (lab 010) for full-capability scenarios.
- **Release.** One Mac app bundle holding the desk and the daemon, signed
  and notarized when the Apple Developer account exists.
