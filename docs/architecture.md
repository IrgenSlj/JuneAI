# June architecture

Accepted 2026-12-12. Evidence: harness studies (labs 008 and 009) and the
sandbox (lab 010). What June does is in
[features.md](features.md); how the Rust is written is in [rust.md](rust.md);
where safety locks attach is in [alignment.md](alignment.md); the order of
work is in [PLAN.md](../PLAN.md).

## Principles

1. **Sans-I/O core.** Codecs, the agent loop, the compaction planner and the
   scheduler are pure state machines: inputs in, effects out. The runtime
   performs the effects. Every run replays from its journal in a test.
2. **Durable state has an owner.** The run journal records dispatch and
   recovery. Markdown is the readable vault record and receipts record
   egress. A specialist host owns its document and committed edits. A
   transient preview and a saved result have distinct states.
3. **The kernel owns every effect.** The loop only asks. A small kernel
   performs, leases turns, writes receipts and owns policy. Files and
   processes go through one `Env` port, network through one egress gate.
   Both start permissive and record everything; safety locks attach there
   later ([alignment.md](alignment.md)).
4. **Frugal by construction.** No model call without a reason. Events wake
   June, deterministic checks and small local models decide, the cached
   prompt prefix is never rewritten, and silence is a valid outcome.
5. **Grounded.** An answer stands after its checks pass. Claims point to a
   vault entry, a connector record or a tool receipt.
6. **An engine other apps can use.** The engine knows nothing about June's
   persona, wellness skills or interface. June is its first product;
   Confustudio and Ludwig can embed the same crates or talk to the daemon.

## Shape

```
clients   desk (native Rust) · Telegram · CLI · TUI later · other apps
          ──────── protocol: threads, items, events, cues (JSON-RPC + SSE) ────────
                                                            (june-protocol)
june      product: persona, skills bundle, channels, connectors, server,
          launchd service, composition root                 (june-daemon)
runtime   kernel: effect executor, turn leases, journal store, egress gate,
          Env hosts, receipts, scheduler clock, secrets port (june-runtime)
harness   node library (skills), model profiles and tool loading,
          context engine, memory, task reducer, policy      (june-harness)
agent     loop state machine, journal entries, request building, tool
          definitions and argument schemas                  (june-agent)
llm       stream vocabulary, provider codecs, catalog, faux provider
                                                            (june-llm)
core      ids, canonical JSON, hashing, receipts, labels, vault
          formats                                           (june-core)
```

Dependencies point down; `june-protocol` depends on no June crate, so
clients stay light. `core`, `llm`, `agent`, `harness` and `protocol` do no
I/O and run no async runtime, so any host can drive them. `runtime` is the reusable async
kernel. `june-daemon` is the only crate that knows it is June.

| Crate | State |
| --- | --- |
| `june-core` | Exists: ids, canonical JSON, receipts, thread format, turn send plan |
| `june-llm` | Exists: stream vocabulary, SSE, partial JSON, OpenAI-compatible and Anthropic codecs, faux provider |
| `june-agent` | Exists: entries, the loop, request building, fitting requests to the context, resume, argument schemas; the daemon runs it through a task |
| `june-harness` | Skill front matter, model profiles, tool scope, prompt identity, compaction planner, MCP message codec, tool scripting VM, node manifests and compiler, and the task reducer |
| `june-protocol` | Exists: thread items, events, cues, method names; JSON-RPC framing comes next |
| `june-screen` | Exists: the eye's model (controls, springs, gaze servo, pulse, blinks, focus hunt, states keyed by protocol cues), OKLab colour, WCAG contrast, the lens colour spring, the palette with its families' role colours, the merge's relief and size ladder, the iris's bands and colour sets, the rail's placement with its guard and undo history, the eye's boxes, and the placer's dwell and key hold; gains the pane solver in U0 |
| `june-runtime` | Exists: the effect driver with group commit over a journal port and a receipt gate port, in-memory journal and receipts, the JSONL journal file with its record codec, a tool router that rechecks grants at dispatch, the `script` tool, whose subcalls go through that router, and the `Env` process port, which starts a child from an argv with no shell and only the environment it is given and reads its lines with a byte bound and a timeout, and MCP servers over stdio through that port, each tool bound to a reviewed pin and granted into the router. A projection turns a conversation's committed records into protocol items and cues, and the reply streaming after them into one live item. The daemon's task owner (`june-daemon/src/owner.rs`) drives one conversation's tasks with its journal in the vault and the vault's receipt log behind the gate. |
| `june-daemon` | Exists: server, vault, receipts, chat, tasks started over HTTP from the vault's skill library and interrupted mid-reply, each writing its visible turns to the thread Markdown, and a conversation's events over SSE with the reply's text as it streams; becomes the composition root |
| `june-desk` | Exists: one window with the stage, the rail's tiles and the eye in our WGSL port of round 5's renderer, fed by a recorded protocol v1 stream, and pacing that stops drawing when hidden or settled; attaches to the daemon in U1 |

## Model layer (`june-llm`)

- One stream vocabulary for every provider: start, text, thinking, tool
  call (arguments streamed as partial JSON), usage, stop. Stop reasons:
  `stop`, `length`, `tool_use`, `refusal`, `error`, `aborted`. A refusal
  (Anthropic `refusal`, OpenAI `content_filter`) is never used as an answer.
  Codecs never panic or throw; a failure is a final message with `error`.
- A codec per wire protocol (OpenAI-compatible chat for Ollama, Mistral and
  OpenAI; Anthropic Messages; OpenAI Responses; Gemini): builds request
  bytes, parses response bytes incrementally. No HTTP inside; the runtime
  moves bytes through the egress gate.
- Catalog per model: protocol, context window, output limit, inputs (text,
  image, audio), thinking levels, prices, cache rules, and kind: chat,
  embedding, speech, image, classifier. Classifiers answer typed yes or no
  questions cheaply; they drive routing, wake-ups and checks. Today the
  catalog holds ids, names, context window and output limit, read from the
  provider's model list. A send asks for at most 16,000 output tokens,
  lowered to the model's limit once that model has been listed. A model
  never listed in this run gets the full ceiling (the gap closes at E4).
- Cross-model handoff: a conversation can switch models mid-run. Thinking
  from another model is dropped; text and tool calls pass through. Within
  one model, thinking blocks are replayed unchanged and history stays
  append-only: Anthropic accepts a thinking block only in the conversation
  that produced it, so compaction must not rewrite the prefix it replays.
- Keep the reusable prefix stable across requests. Measure cache reuse
  for each supported provider before tuning session settings. The daemon
  reports observed cache reads and writes with the saved turn.
- A faux provider with scripted replies drives every engine test.

## The loop (`june-agent`)

```rust
impl Run {
    fn step(&mut self, input: Input, out: &mut Vec<Effect>);
}
// Input:  Prompt | ModelDone | ToolDone | Steer | FollowUp | Abort | GraceOver
// Effect: Append | CallModel | Summarise | CancelModel | RunTools | CancelTools | Done
```

The host performs effects in order and stops the run if an append fails;
the next load ends that run `interrupted`.
Stream deltas go from the host to clients and never pass through the loop;
the loop sees the finished message. Approval, signals, ticks, parking and
compaction join the interface with the slices that need them (E3, E4, E6).
The rules below come from provider contracts and five harnesses
(`research/agent-loop/`, lab 013).

- **One result per call.** Every call in a reply gets exactly one result
  before the next model request or the end of the run. June owns call ids:
  a provider id is kept if it matches `[A-Za-z0-9_-]+` and is unique in
  the conversation, otherwise June mints one. A result June writes itself
  is an entry that says why: `error` (unknown tool, invalid arguments, the
  tool failed), `not run` (abort, a reply cut at the output limit, a crash
  before it started), `aborted` (stopped while running; may have partly
  run) or `interrupted` (a crash while it ran).
- **Batches follow declared effects.** Calls are handled in model order
  through a reader-writer barrier: adjacent read-only calls run together;
  any other call, including one that declares nothing, runs alone. A
  dispatch entry is appended before tools run. Results are appended as
  they finish, and requests list them in model order.
- **Steering and follow-ups.** Steering is appended in arrival order after
  the batch's results and before the next request; pending steering keeps
  the run going even after a reply with no calls. Follow-ups start the next
  run. Steering still pending when a run ends early returns to the host as
  undelivered, never dropped.
- **A reply cut at the output limit** runs none of its calls; each gets
  `not run` asking the model to issue it again. A cut reply with no calls
  ends `cut`. (Anthropic suggests retrying with a higher limit instead;
  output limits belong to E4.)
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
| silent, parked | later: a routine with nothing to say (E6); waiting on a time, a signal or a person (E6) |

## Journal and durability (`june-agent` entries, `june-runtime` store)

- Start with a linear append-only journal per conversation. Record an entry
  ID and parent ID, the run’s prompt identity and model, and enough state
  to restore committed items and task checkpoints. A first branch can later
  point at an earlier entry without changing existing IDs.
- Commit before show. Partial text and tool output commit about every 100
  ms and reach disk within about 1 s; a crash loses at most that window.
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
  when the durable scheduler needs them. A scheduled fire’s ID derives
  from the routine and its time slot.
- Before June edits her own skills, routines or memory, the kernel takes a
  checkpoint the user can restore.

## Kernel (`june-runtime`)

- **Effects.** The executor takes the loop's effects and performs them:
  persist, call a model through the egress gate, run tools through `Env`,
  park, emit to clients, compact.
- **Env.** Files, processes and local resources. Processes run from an argv
  with no shell unless asked, with output tagged by stream, a timeout and a
  byte budget. The local host and lab VM use the same conformance suite.
- **Egress gate.** Every outbound request passes one gate that records a
  receipt before sending. E3 migrates inference, model discovery and
  readiness probes first. Telegram, connectors and web use this port when
  added. The existing receipt path is active for chat.
- **Receipts.** The existing hash chain covers egress. For local tool
  completion use the committed dispatch/result pair and host evidence.
  Consider signed tool receipts when an integration needs independent
  verification across an authority boundary.
- **Secrets.** Keychain on the Mac (service `ai.june.app`, one account per
  route), a file store in the sandbox. A key enters through `june key set`
  on hidden standard input and leaves only as a header to its own route's
  host over HTTPS. Never in prompts, logs, receipts, the environment or
  process arguments.
- **Transport.** rustls with ring and the webpki roots; HTTP/1.1. The client
  never follows redirects and never retries: a retry is a new send with its
  own receipt. Connect and handshake time out at 15 s, silence at 5 min,
  a whole model listing at 30 s. A credential goes only over HTTPS, and no
  URL carries userinfo.

## Context engine (`june-harness`)

- [Harness development](harness-development.md) defines the first
  compiler slice: June mode, host procedure, deliverable and a scoped
  tool set compiled before the loop starts.
- Compile stable identity, rules, selected procedures and ordered tool
  specs before a run. A prompt ID identifies that projection. Time,
  observations and current targets go in the dynamic context. A skills
  catalog or memory index can be added when a task needs discovery.
- Freeze the compiled plan during a run. Journal a new prompt ID when
  instructions or offered tools change at the next run boundary.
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
  tools run together. An MCP server's read-only hint counts only for a
  server the user trusts.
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

First-party Rust adapters supply core tools. Local Agent Skills provide
selected `SKILL.md` procedures with `node.json` metadata. A later skill
catalog can disclose names and brief descriptions before loading supporting
resources on demand. New file revisions apply at the next run boundary.
Routines add a schedule, active hours, a pre-check, a budget and a typed
outcome. Start MCP integration with one vetted server and a synthetic
workflow. See [capability wiring](harness-development.md#capability-wiring)
for the transport, approvals and conformance cases.

## Memory

- `me/`: Markdown about the user, written by both. `me/MEMORY.md` is a
  capped index that always loads; typed topic files (who, preferences,
  health, people, projects) load on demand. The user can read, correct and
  delete anything.
- `june/`: June's character and principles, plus a dated daily log.
- Recall: FTS5 over vault, journals, memory and connector copies first;
  local embeddings later; recency decay.
- Consolidation runs in quiet hours and proposes a diff the user accepts.
  Memories written from untrusted input carry their provenance.

## Connectors and the outbox

Core connectors (calendar, mail, contacts, health, files) sync into local
copies under `data/`. June reads the local copy: fast, cheap, offline and
private. A change becomes an event that can wake a routine. Writes (send,
post, pay, delete, accept) go through the outbox with an undo window and a
receipt, because checkpoints cannot undo the outside world. MCP covers the
long tail.

## Channels

Telegram first: the Bot API over HTTPS with long polling, so June needs no
open port and no server. The bot answers only its paired owner; replies go
back to the chat they came from. Telegram bot chats are not end-to-end
encrypted, so every message is an egress receipt with a label saying so.
Photos (meals), voice notes and documents come later in the same adapter.

## Proactivity

Events and schedules, never polls. A routine fires, runs a deterministic
pre-check (anything new, within active hours, budget left), and only then
calls a model, starting with a local classifier. Its outcome is typed:
nothing, notify or act. Schedules: at, every, cron with time zone; jitter,
expiry, and no catch-up storms after sleep. An attention budget caps
interruptions per day and quiet hours hold.

## Policy seam

An approval mode (auto now; ask and smart later) and rules evaluated deny,
ask, allow, first match wins. Rule subjects are people, accounts and data
classes (health, money), not paths. Rules are data that carry their own
match and no-match examples, run as tests. Empty until the sandbox shows
what they must stop. Every seam is listed in [alignment.md](alignment.md).

## Protocol and clients

Threads, turns and items. Calls are JSON-RPC (start, steer, interrupt,
fork, compact, configure); events stream over SSE as upserts by item id
with extensible enums. Each committed event's seq and item id are anchored
to the journal record that made it, so `Last-Event-ID` resumes after a
drop with only what was missed, and new projection rules move no id a
client holds. A reply shows as it streams, as one live item between
two records' seqs that is never saved; it is removed just before the
reply's record, so a client holds only committed items once a reply ends.
A record that changes what its task is doing also gives a cue: thinking,
working with the count of open tool calls, waiting on the person, then
idle or an error code naming the open outcome. The daemon serves them at `GET /api/threads/{id}/events`,
following the journal file as tasks commit. The desk uses loopback HTTP with
the existing per-launch token and Host check; the CLI and headless hosts use
the same JSON-RPC over stdio. Print and JSON modes on the CLI. An ACP
adapter only if an editor client appears.

## The desk

A native Rust client drawn with egui and egui-wgpu, no web engine. It
attaches to the running daemon, or starts one as a child the way the
retired shell did: a fresh token in the environment, the port read from the
daemon's first line, and stdin held open so the daemon exits with it. It
never calls a model or touches the vault: what it shows comes from protocol
v1, and what it changes goes back as a protocol call. `june-screen` holds
everything it decides (the eye, colour, layout); `june-desk` only draws.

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
| Receipts | The receipts drawer and the console |
| Layout proposals | Shown only after `june-screen`'s solver accepts them |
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
their open documents, native commands and manual workflows. The
[harness development spec](harness-development.md) defines how the
independent apps exercise the same loop in the lab.

- **As crates.** A native composition drives the pure loop and compiler
  with app-specific tools and the runtime ports needed for that run.
- **As a service.** June's client protocol exposes threads and run control.
  A specialist adapter uses its host's command surface.

No global state; the host composes everything. Product pieces (persona,
wellness skills, desk UI, Telegram) stay in `june-daemon` and the skill
folders.

## Data layout

```
~/June/
  me/            MEMORY.md index and topic files
  june/          character.md, principles.md, log/YYYY-MM-DD.md
  threads/       visible conversations as Markdown (existing format)
  journals/      machine record per conversation, append-only JSONL
  skills/        library nodes: each folder a SKILL.md and node.json
  routines/      routine files
  notes/ plans/  as before
  outbox/        outward actions waiting for their window
  receipts/      YYYY-MM.jsonl hash chain (existing)
  salts/         one per conversation, binding its receipts' bodies
  data/          connector copies: calendar, mail, contacts, health
  .june/         derived: index.sqlite, leases, spills, checkpoints;
                 daemon.lock, held by the daemon serving the vault
```

## Infrastructure

- **On the Mac.** The daemon runs as a launchd agent so routines and
  Telegram work with the window closed; the desk attaches to it. One
  writable daemon per vault, held by an OS lock. Keys in the Keychain.
- **Development.** One Cargo workspace and lockfile. Gate: `cargo fmt
  --check`, `cargo clippy -D warnings`, `cargo test --workspace`, the
  privacy check. CI on macOS, Linux and Windows for the pure crates.
- **Testing.** Unit tests beside the code, shared fixtures in
  `tests/fixtures/`, recorded provider streams, fault injection on every
  persistence path, replay tests, a simulated clock for the scheduler.
- **Sandbox.** A disposable Linux VM with fake services and a recording
  proxy (lab 010) for full-capability scenarios.
- **Release.** One Mac app bundle holding the desk and the daemon, signed
  and notarized when the Apple Developer account exists.

## Evals

Use [lab experiments and outcome checks](harness-development.md#lab-to-engineering)
to turn reproducible failures into contract tests in the owning crate.
