# June architecture

The design of June. A line in italics under each heading says how much of it is
built (2026-12-24); a step that builds more changes that line. See also: [plan and
status](../PLAN.md#status), [tools and skills](tools-and-skills.md), [the
desk](desk.md), [decisions and invariants](decisions.md), [Rust
patterns](rust.md), and the [alignment register](alignment.md) for safety checks
and their gaps.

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

*Built. No routine ships yet; a held proposal reaches a person's added tool, an address one asks,
or the web search.*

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

*Built, except Telegram, the terminal screen and other apps as clients.*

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
| `june-desk` | The window: the renderer and its pacing, the link that finds or starts the daemon, the session that talks to it, the field and the drawers; `--shot FILE` draws it without a window, saves a picture and prints what stands there |

Inside `june-daemon`, modules use each other downward only; Cargo checks this between crates, not inside one.
Small words that many need have a module of their own: `route` (where words go), `need` (what a feature needs),
`disk` (files written whole), `part`, `frames`, `skills`.

## Six contracts

*Loop, tools and context within a run are built. Permissions and context for a task are built with
more than one author. Verification is thin, and of memory only its edges are set.*

Each part has one place to look first, a rule for who may call it, and tests that hold it. A
contract is no crate. `daemon` stands for `crates/june-daemon/src`; a test is named by its first words.

**Agent loop.** What happens next in a run.
- Look: `Run::step`, with the host's side in `crates/june-agent/src/lib.rs`.
- Called by: the task reducer (`june-harness/src/task`), which only the driver steps. Nothing else
  starts a run.
- Promises: one result for each call; the record before the effect; an end for every run.
- Held by: `random_runs_keep_the_rules`, and `tests/agent/loop.rs` beside it.

**Context.** What the model reads, and what goes when space is short.
- Look: `compile` in `june-harness/src/node/compile.rs` for the instructions; within a run
  `june-agent/src/run.rs`, which clears and sums up before it sends.
- Called by: `resolve` in `daemon/tasks/prepare.rs`, for chat, routines and hosts alike.
- Promises: nothing from another scope; the latest results and the person's words stay whole; a
  request that still does not fit is not sent.
- Held by: `an_over_limit_request_clears_the_oldest…`, `the_prompt_id_follows_content…`.
- One list: every part of a first request goes through `Reads` in `daemon/tasks/reads.rs`, with who
  wrote it, why, its size and what becomes of it when space is short. `about_june` answers from it and
  the label carries it as `reads`. Held by `the_list_of_what_the_model_reads…`, against the bytes sent.

**Tools.** How a call becomes an effect.
- Look: `Tools::run` in `june-runtime/src/tools.rs`; what June ships is `own::tools`.
- Called by: the task owner alone. `script` sends its calls back through the same door.
- Promises: arguments checked before the tool sees them; the grant looked up again at the call;
  what acts outside waits for the person.
- Held by: `a_withdrawn_grant_refuses…`, `a_held_call_waits_with_its_exact_arguments…`.

**Memory.** What June still has tomorrow. Four kinds, and each thing has one home:

| Kind | Is | Home | Written | Gone when |
| --- | --- | --- | --- | --- |
| Saved thing | What the person asked to keep, or did on a day: note, habit, reminder | `notes/`, `habits/`, `reminders/` | By its own tool, from this message | They say so (`take_out`), undo it or edit the file |
| Fact | What stays true of the person from day to day | `me/` | By June's code, from the person's own words, shown as it is made | Forget, or an edit of the file |
| Conversation | What was said | `threads/`, `journals/` | By the owner, after each task | Erased with its branches |
| Summary | A shorter reading of one run, for the model | Its journal | By the loop, within a run | With its conversation |

- Look: `own::tools` for saved things, `daemon/erasure.rs` for conversations; `own/heard.rs` (what may be a fact) and
  `own/me.rs` (its files) for facts.
- Called by: a tool, for the message in hand, or the person in the window. A routine writes no fact.
- Promises: a summary, a tool's result, a quoted, pasted or translated text is never the source of a
  fact. A fact names its day and its conversation, so Forget can offer that conversation too: it takes
  the fact out of `me/`, and the words said stay where they were said until that is erased.
- Memory finds; context decides whether what it found enters a request.
- Held by: `one_thing_is_taken_out_at_their_word…`, `confirmed_erasure_refuses…`; facts by
  `a_fact_stands_in_the_persons_words…`, `a_close_fact_waits_for_keep`.

**Permissions.** May this happen? The answer is the smallest of all that apply, given where the
effect is, so no single place can be talked round.

| Asked | Where |
| --- | --- |
| May this task use the tool at all? | `select_tools`, `june-harness/src/scope.rs` |
| May these words leave, may a routine ask, is the price known? | `Start::compile`, `daemon/tasks/prepare.rs` |
| May this model read that exchange? | `select`, `daemon/transcript.rs` |
| Is the grant still there; must the person agree? | `Tools::run`, `june-runtime/src/tools.rs` |
| Is there a receipt? | `Gate`, `june-runtime/src/gate.rs` |
| May this child reach that folder or the network? | `june-runtime/src/env/confined.rs` |

- Called by: each at its own step; a new effect joins a row or adds one.
- Promises: a skill, a profile or a model can only narrow. A refusal says its reason, which `about_june` can tell.
- Held by: `a_profile_cannot_widen…`, `a_withdrawn_grant_refuses…`, the [register](alignment.md).
- Not a permission: a rule of the product, such as "one thing at a time", lives in its tool.

**Verification.** Is it true?
- Look: a write is read back by `is_held` in `daemon/own/undo.rs`; a reply is looked at by
  `own::refute`; a task's named checks are run by the owner, from the catalog.
- Called by: each tool that writes, before it says "done"; the loop, before a reply ends a chat turn.
- Promises: June says "done" only of what the file holds; a claim that no tool backs gets a line under it.
- Held by: `a_change_leaves_one_line…`, `a_save_that_did_not_happen…`.
- To move: the claim check becomes a named check of the catalog like any other, once a second one
  exists. It reads English only.

## Model layer (`june-llm`)

*Built. A real Anthropic turn is still to be tried (E1).*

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
  measured Ollama route June answers a person with thinking off on the models
  she tested (`local.rs`), unless the client says otherwise.
  A changed setting breaks logical prefix reuse.
  Switch at a new task boundary. Re-evaluate the destination and history
  first. Keep opaque reasoning within a compatible provider conversation.
  Never rewrite signed blocks or forward them to another model.
- Keep the reusable prefix stable across requests. Measure cache reuse
  for each supported provider before tuning session settings. The daemon
  reports observed cache reads and writes with the saved turn.
- A faux provider with scripted replies drives every engine test.

## The loop (`june-agent`)

*Built.*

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

*Built, except the draft checkpoint, the SQLite index, and the restore point before June edits its own files.*

- One linear journal per conversation records execution. Preserve IDs
  across replay and branch creation. See [continuation and recovery](harness-development.md#continuation-and-recovery)
  for scope records, legacy histories and corrections to Markdown.
- Only committed items are durable. Live text may disappear on a crash.
  A later draft checkpoint should bound this loss to one second. Measure
  the cost before choosing the write interval.
- The driver writes the appends that guard an effect as one group and
  syncs once before performing the effect. On Apple targets std's sync is
  `F_FULLFSYNC`, the only call that survives power loss. A failed sync is
  never retried: the driver stops and recovery reopens the journal
  ([research](https://www.usenix.org/conference/atc20/presentation/rebello)).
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

*Built, except file access through `Env`, limits for a whole call, and confinement outside macOS.*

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

*Partly built: within a run, and a long conversation goes on without its oldest exchanges. Not yet: a memory index, spills to disk.*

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
- A conversation past the limit goes on (`june-agent`, `cut`): the results of
  earlier exchanges are cleared first, then the oldest exchanges are left out
  whole, a quarter of the limit at a time so that requests keep one beginning.
  Within the run old results are cleared, then replies are summed up. Model and
  person are told; the vault keeps every word. On this computer June sums up what
  the next message may push out (`june-harness`, `compaction`; `tasks/sum.rs`). She
  writes the summary once the answer is out, on that turn of the computer, and gives way to
  whoever waits for it. Later requests carry it in place of what they leave out. It
  holds the mark of the words it was made from, so an edit, an erasure or another scope
  makes it void. Only a message that is too long
  together with what June read for it ends a run `oversized`.
- Bound tool output first. Keep evidence references for narrower reads
  and add scope-bound, deletable spills when the host needs them.
- Compaction within a run cuts at a completed tool-batch
  boundary. Keep recent history, the task checkpoint, selected skill
  scope and pinned rules. Summarise older context with evidence references
  and their provenance. The journal keeps the raw entries subject to
  erasure. Try one overflow recovery only after a compacted request fits
  its budget. Measure cost across both attempts.
- Memory promotion is a separate, user-governed action. It can reuse
  verified evidence already produced during a run.
- Untrusted content (mail, web, messages) enters wrapped as data.

## Tools (`june-agent` registry, `june-runtime` execution)

*Built, except deferred search.*

- A result has three channels: `content` for the model (terse), `details`
  for clients (rendered as a card, zero tokens), and `structured` for
  host checks. Failure travels as a typed result.
- Metadata: effects (read, write, send, spend, delete), `replay`, callers
  (model, tools, both), exposure (eager or deferred), argument schema,
  output schema, card schema. Effects decide concurrency: only read-only
  tools are eligible to run together. An added program's read-only hint is held, not
  believed: such a call runs where nothing can be written.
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

*Partly built: June's own tools and the machinery for routines and MCP. Not yet: a shipped routine.*

June's own tools, what each does and who allows it are in
[tools and skills](tools-and-skills.md#what-june-ships).

Local Agent Skills provide
selected `SKILL.md` procedures with `node.json` metadata. A later skill
catalog can disclose names and brief descriptions before loading supporting
resources on demand. New file revisions apply at the next task boundary.
Routines add a schedule, active hours, a pre-check, a budget and a typed
outcome. Start MCP integration with one vetted server and a synthetic
workflow. See [capability wiring](harness-development.md#capability-wiring)
for the transport, approvals and conformance cases.

## Memory

*Not built. F5 is its first part.*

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

*The outbox is built and tested with fake writers. No connector is built.*

Core connectors (calendar, mail, contacts, health, files) sync into local
copies under `data/`. June reads the local copy: fast, cheap, offline and
private. A change becomes an event that can wake a routine. Writes (send,
post, pay, delete, accept) wait in the outbox for explicit release. The
person may change the arguments first: they are checked against the tool's
schema again, the journal keeps both, and the approval binds the changed ones.
Allow cancellation before dispatch and offer undo only where the host
supports it. Record the attempt and check the result. MCP covers the
long tail.

## Channels

*Not built (E5).*

Telegram is the first planned external channel, scheduled last in the
[plan](../PLAN.md#last). Use the Bot API over HTTPS with long polling, so June needs no
open port and no server. The bot answers only its paired owner; replies go
back to the chat they came from. Telegram bot chats are not end-to-end
encrypted, so every message is an egress receipt with a label saying so.
Photos (meals), voice notes and documents come later in the same adapter.

## Proactivity

*Built, except the local classifier and budgets for a routine and a day.*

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
database and evaluates footer rules beyond stored transitions. On Windows
it reads the computer's own zone from the registry, and no named one. It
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
What June needs before it can answer, and how it says that something is
missing, is in [readiness](tools-and-skills.md#readiness).

`GET /api/news` lists the reminders told and not ticked, which
`POST /api/reminders/done` ticks, and what the person has not seen and whether
June has told it; `GET /api/news/events` streams what June has told, the whole list
each time it changes; `POST /api/threads/{id}/seen` takes one off.
`GET /api/today` is the day for the window's bar: `ahead` the open reminders of the next
seven days and those that passed, `done` the habits of the last seven, `agents` who is at
work, visits or comes next, `waiting` each conversation with changes to decide.
With the setting `calendar` on, the appointments of the computer's own calendar stand in `ahead`
too, marked `"calendar": true` and with `until`. June keeps them in memory only and gives none to
a model. `coming` says a reading is under way; a string in `calendar` says why there are none. A
helper of its own reads them (`helpers/calendar/`), opened as an app beside the program `june`:
macOS gives the right to read a calendar to one app by what it is made of, and June changes with
each build.
A scheduled routine that found no calm moment before its slot closed is news too,
with the reason. `POST /api/threads/{id}/run` starts it in that slot's conversation,
so it runs once at most, with the same rights and whatever strains the computer. Its next
start, or its next skipped slot, replaces the line. A restart forgets a wait.
A fact June heard of the person is in the same list, beside the talk, and spends no
telling: `{heard, line, fact, words, waits}`. `POST /api/facts` with `heard`, `line` and
`keep` answers it. So is what June asks: `{hello}` in a new vault, or `{question, begin}` with the
words an answer may begin with. `POST /api/asked/done` ends it, and so does any task that starts.

## Policy seam

*Built for grants, profiles and approvals. No rules by person, amount or command yet.*

Apply the intersection of procedure limits, caller permissions, profile
restrictions and current grants. A decision about a specific preview
binds the proposal, host session, target and revision; the outbox applies
it once, or says that it cannot tell. A configuration
change cannot authorise an outside action. Test policy rules with both
matching and non-matching examples. Use the [register](alignment.md) to
track which checks run today.

## Protocol and clients

*Built for the window and the console.*

The console uses `POST /tasks`. The streaming `POST /turns` adapter
selects the same chat node, compiler, owner and receipt gate. Its label
reports the selected conversation and draft in `totalChars`, the
compiled instructions in `systemChars`, every part of the request in
`reads`, in `withheld` the earlier exchanges left out for another route,
key or profile, and in `shortened` the oldest ones left out because the
model cannot read them all. `POST /tasks` also returns both counts. Both take an optional `profile`, the id of an agent profile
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

## Integrating specialist hosts

*Tried in tests against both writers. No app is connected.*

June owns the user conversation and delegates specialist work. Hosts own
their open documents, native commands and manual workflows; see
[code ownership](harness-development.md#code-ownership-and-reuse).

- **As crates.** A native composition drives the pure loop and compiler
  with app-specific tools and the runtime ports needed for that run.
- **As a service.** June's client protocol exposes threads and run control.
  A specialist adapter uses its host's command surface.

## Data layout

*Partly built: the lines marked (planned) do not exist yet.*

Keep personal data outside the repository. Durable
approval and recovery records must survive deletion of derived state.

```
~/June/
  me/            what June knows of the person: about.md, people.md, interests.md
  june/          character.md, principles.md, log/YYYY-MM-DD.md (planned)
  threads/       visible conversations as Markdown (existing format)
  journals/      machine record per conversation, append-only JSONL
  skills/        library nodes: each folder a SKILL.md and node.json
  skills-off/    skills switched off: where those from a .june file arrive
  routines/      routine files (planned)
  notes/         one Markdown file per note
  habits/        one Markdown file per year, a line per entry
  reminders/     one Markdown file per year; rung.json holds which were told
  receipts/      YYYY-MM.jsonl hash chain (existing)
  salts/         one per conversation, binding its receipts' bodies
  news/          one per routine result the person has not seen
  summaries/     one per long conversation: what its oldest part said, in short
  heard/         one per conversation with facts the person has not answered
  unheard/       one per conversation June answered and has not listened to yet
  told.json      how often June spoke first today
  asked.json     the day June last asked something, and what is open
  erasures.json  durable conversation ids fenced before erasure
  data/          connector copies: calendar, mail, contacts, health (planned)
  .june/         derived indexes and disposable caches
  .june/daemon.lock  held by the daemon serving the vault
```

## Infrastructure

*Built, except the virtual machine and the release.*

- **On the Mac.** `june background on` has launchd run June from login to
  logout, so routines wake with the window closed; `off` ends that. It is
  the person's choice and off until then: the window asks once, at the vault's
  first reminder (`details.offer` of the result), and keeps the switch at the top
  of the settings. It runs that command itself, for the daemon it switches
  off may be the one it talks to. launchd starts June again after a
  failure, at most once a minute, and leaves it after a clean stop. One
  writable daemon per vault, held by an OS lock. A daemon takes
  `endpoint.lock` before it opens the vault and frees it after the vault has
  closed; the one launchd starts waits for that lock, so it takes over from
  a window's daemon when the window closes. `endpoint.json` says when the
  program that serves was last changed (`built`), so `june background` can tell a
  June that runs since before an update; the window then says so, once and in the
  settings, and one press replaces it. Keys in the Keychain.
  [What stays on the Mac](../README.md#take-june-off-a-mac).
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
- **Release.** One Mac app bundle holds the desk, the daemon and the
  calendar's helper (`helpers/app/`). It is signed for the Mac that made it;
  signed and notarized for others when the Apple Developer account exists.
