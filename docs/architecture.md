# June architecture

Accepted 2026-12-12. Evidence: [Pi teardown](../lab/008-pi-teardown.md),
[OpenClaw, Claude Code and Rust agents](../lab/009-agent-systems.md),
[sandbox](../lab/010-sandbox.md). What June does is in
[features.md](features.md); how the Rust is written is in [rust.md](rust.md);
where safety locks attach is in [alignment.md](alignment.md); the order of
work is in [PLAN.md](../PLAN.md).

## Principles

1. **Sans-I/O core.** Codecs, the agent loop, the compaction planner and the
   scheduler are pure state machines: inputs in, effects out. The runtime
   performs the effects. Every run replays from its journal in a test.
2. **The journal is the state.** Nothing is shown before it is committed.
   Clients, recovery, receipts and evals all read the same entries.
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
          ──────── protocol: threads, turns, items (JSON-RPC + SSE) ────────
june      product: persona, skills bundle, channels, connectors, server,
          launchd service, composition root                 (june-daemon)
runtime   kernel: effect executor, turn leases, journal store, egress gate,
          Env hosts, receipts, scheduler clock, secrets port (june-runtime)
agent     loop state machine, context engine, tool registry and schema,
          skills index, routines model, tool search, policy evaluation
                                                            (june-agent)
llm       stream vocabulary, provider codecs, catalog, faux provider
                                                            (june-llm)
core      ids, canonical JSON, hashing, receipts, journal entries, labels,
          vault formats, protocol types                     (june-core)
```

Dependencies point down. `core`, `llm` and `agent` do no I/O and run no
async runtime, so any host can drive them. `runtime` is the reusable async
kernel. `june-daemon` is the only crate that knows it is June.

| Crate | State |
| --- | --- |
| `june-core` | Exists: ids, canonical JSON, receipts, thread format, turn send plan |
| `june-llm` | Exists: stream vocabulary, SSE, partial JSON, OpenAI-compatible and Anthropic codecs, faux provider |
| `june-agent` | Created in E2 |
| `june-runtime` | Created in E3 from the journal; daemon persistence moves in |
| `june-daemon` | Exists: server, vault, receipts, chat; becomes the composition root |
| `june-desk` | Created in U0: the native desk, a protocol client |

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
- Cache affinity: a stable provider session id per conversation; warming
  only when expected savings exceed the cost; summary calls skip cache
  writes.
- A faux provider with scripted replies drives every engine test.

## The loop (`june-agent`)

```rust
impl Run {
    fn step(&mut self, input: Input, out: &mut Vec<Effect>);
}
// Input:  Start | ModelEvent | ToolDone | Persisted | Approval | Signal |
//         Steer | FollowUp | Abort | Tick
// Effect: Persist | CallModel | RunTools | Park | Emit | Compact | Done
```

- The inner loop continues while the reply has tool calls or steering is
  queued; the outer loop restarts for follow-ups. Steering enters after the
  current tool batch, follow-ups after the run; drain all or one at a time.
- A batch: validate arguments in order, run in parallel unless a tool is
  marked sequential, append results in the model's order.
- A reply cut at the output limit never runs its tool calls; each gets an
  error result asking the model to re-issue it.
- A batch ends the run only if every result asks to terminate.
- The round that reaches the turn limit still runs; an answer is never cut.
- Yield checks: before an answer stands, checks (rules, a classifier, a
  small model) may send it back with a reason. Grounding and anti-slop
  rules live here, and alignment checkpoints attach here.
- After-run work: durable follow-ups once an answer stands (file the meal,
  update a habit).

| Outcome | When |
| --- | --- |
| answered | no tool calls, nothing queued, checks passed |
| silent | a routine decided nothing is worth saying |
| terminated | every tool in the batch asked to stop |
| parked | waiting for a time, a signal, a person or child runs |
| budget | a turn, token, money or time limit was reached |
| aborted | the user stopped it, at a safe point |
| failed | provider error after retries, or the restart limit |

## Journal and durability (`june-core` types, `june-runtime` store)

- Per conversation, an append-only tree of entries (`id`, `parent`): system
  patches (named sections changed, tools added or removed), user,
  assistant, tool result, compaction, branch summary, reset with a handoff
  note, and custom kinds. Replaying system entries yields the current prompt
  and tool set. Branches live in the same journal.
- Documents beside the entries, changed in the same commit: agent config
  (model, thinking, offered tools, instructions, turn limit), live state
  (streaming reply, running tools, retries), inbox, usage and money, and a
  small key-value store for scripts.
- Commit before show. Partial text and tool output commit about every 100
  ms and reach disk within about 1 s; a crash loses at most that window.
- One writer per journal. Torn tails are repaired the way receipts already
  are. Markdown threads stay the readable record of visible turns; SQLite
  is a rebuildable index of journals, memory and connector data.
- Durable tasks with checkpoints can park on a time, a signal (approval,
  webhook, message) or child runs, holding no process. Idempotency keys
  are recorded before external calls; tools declare `replay: never | safe`;
  a task cut off five times ends instead of looping; submissions dedupe by
  request id.
- A runner claims a queued turn with a lease and heartbeat, so a crash never
  loses or repeats a turn. A scheduled fire's id derives from the routine
  and its time slot, so it runs once.
- Before June edits her own skills, routines or memory, the kernel takes a
  checkpoint the user can restore.

## Kernel (`june-runtime`)

- **Effects.** The executor takes the loop's effects and performs them:
  persist, call a model through the egress gate, run tools through `Env`,
  park, emit to clients, compact.
- **Env.** Files, processes and local resources. Processes run from an argv
  with no shell unless asked, with output tagged by stream, a timeout and a
  byte budget. Hosts: this Mac, the sandbox VM, a remote machine; each
  passes one conformance suite.
- **Egress gate.** Every outbound request (models, Telegram, connectors,
  web) passes one gate that records a receipt before sending: destination,
  purpose, label, payload hash, prior hash. Record-and-allow today.
- **Receipts.** The existing hash chain covers egress. Tool runs get a
  signed receipt (HMAC over tool, arguments, result and time, key in the
  Keychain), so the model cannot claim a run that never happened.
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

## Context engine (`june-agent`)

- The prompt is ordered sections: stable first (identity, principles, tool
  rules), then mode sections (a reflection does not carry nutrition), the
  skills index and the memory index. Volatile facts such as the time go in
  the user turn, never in a section, so the cached prefix survives.
- Changes are appended as patches, never rewritten. After a compaction or
  reset a full baseline is written once.
- Budgets per model: reserve 16k, keep about 20k recent, start a background
  compaction about 32k early, overrides for small local windows, and a
  ceiling below any provider's long-context price step.
- Compaction cuts only at user or assistant messages, summarises in a fixed
  structure (goal, preferences, progress, decisions, next steps, critical
  context), feeds the previous summary forward, splits an oversized turn
  into two summaries, and on a context-overflow error compacts and retries
  once. Raw entries stay in the journal.
- A silent flush turn saves durable facts to memory before compaction.
  Skills in use are re-attached after it within a token budget.
- Leaving a branch writes a short branch summary into the new one.
- Tool output keeps head and tail within a budget; the full text spills to
  a file the result names, and the notice says how to ask a narrower
  question. Images are oriented and resized to the model's limits.
- Untrusted content (mail, web, messages) enters wrapped as data.

## Tools (`june-agent` registry, `june-runtime` execution)

- A result has three channels: `content` for the model (terse), `details`
  for clients (rendered as a card, zero tokens), `structured` for scripts
  and other tools. Failure is a flag on the result, not an exception.
- Metadata: effects (read, write, send, spend, delete), `replay`, callers
  (model, tools, both), exposure (eager or deferred), sequential or
  parallel, argument schema, output schema, card schema.
- Arguments are validated by our own compiled JSON Schema subset, with an
  optional repair pass for sloppy models.
- Deferred tools stay out of the prompt until `tool_search` (our BM25)
  loads them; loaded tools stay on that branch.
- Script mode (one script calls many tools, only its output returns) is a
  spike: our own small pipeline language against boa and starlark, scored
  against tool search alone in the sandbox.

## Skills, routines and extensions

Cheapest first:

1. **Skills**: Agent Skills spec. Name and description always in the
   prompt; `SKILL.md` read on use; linked files on need; `/skill:name`
   forces one. Coding, cooking and smart-home are skill packs like any
   other.
2. **Prompt templates**: Markdown with arguments.
3. **Routines**: a skill plus a schedule, active hours, a pre-check, a
   budget and a typed outcome (below).
4. **MCP servers**: tools from any MCP server, deferred until searched.
5. **WASM components**: after a spike, for third-party code (wasmi).
6. **First-party Rust**: connectors and core tools.

Reload swaps code in place; running calls finish on the old code. Skills
come from files the user placed; there is no remote registry.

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
with extensible enums, and `Last-Event-ID` (the journal sequence) resumes
after a drop with only what was missed. The desk uses loopback HTTP with
the existing per-launch token and Host check; the CLI and headless hosts use
the same JSON-RPC over stdio. Print and JSON modes on the CLI. An ACP
adapter only if an editor client appears.

## The desk

A native Rust client, no web engine. It attaches to the running daemon, or
starts one as a child the way the retired shell did: a fresh token in the
environment, the port read from the daemon's first line, and stdin held
open so the daemon exits with it. It draws its own widgets at pixel scale
(bitmap-style type, 1-bit and 4-bit palettes, dithering) and redraws only
on input or protocol events, so an idle desk costs nothing. The renderer is
chosen by a spike in U0 ([PLAN.md](../PLAN.md)). Cards render from tool
`details`; the desk never calls a model or touches the vault directly.

## Embedding June in other apps

Two ways, both supported by the same boundaries:

- **As crates.** A Rust host depends on `june-core`, `june-llm`,
  `june-agent` and optionally `june-runtime`, supplies its own ports (model
  keys, `Env`, journal location, notifier) and its own skills.
- **As a service.** Any host starts `june serve --headless` and speaks the
  protocol over stdio or loopback.

No global state; the host composes everything. Product pieces (persona,
wellness skills, desk UI, Telegram) stay in `june-daemon` and the skill
folders.

## Data layout

```
~/June/
  me/            MEMORY.md index and topic files
  june/          character.md, principles.md, log/YYYY-MM-DD.md
  threads/       visible conversations as Markdown (existing format)
  journals/      machine record per conversation, JSONL entry tree
  skills/        Agent Skills folders
  routines/      routine files
  notes/ plans/  as before
  outbox/        outward actions waiting for their window
  receipts/      YYYY-MM.jsonl hash chain (existing)
  data/          connector copies: calendar, mail, contacts, health
  .june/         derived: index.sqlite, leases, spills, checkpoints
```

## Infrastructure

- **On the Mac.** The daemon runs as a launchd agent so routines and
  Telegram work with the window closed; the desk attaches to it. One
  writable daemon per vault. Keys in the Keychain.
- **Development.** One Cargo workspace and lockfile. Gate: `cargo fmt
  --check`, `cargo clippy -D warnings`, `cargo test --workspace`, the
  privacy check. CI on macOS, Linux and Windows for the pure crates.
- **Testing.** Unit tests beside the code, shared fixtures in
  `tests/fixtures/`, recorded provider streams, fault injection on every
  persistence path, replay tests, a simulated clock for the scheduler.
- **Sandbox.** A disposable Linux VM with fake services and a recording
  proxy ([lab 010](../lab/010-sandbox.md)) for full-capability scenarios.
- **Release.** One Mac app bundle holding the desk and the daemon, signed
  and notarized when the Apple Developer account exists.

## Evals

Faux-provider replays for the loop; sandbox scenarios for behaviour; loadout
comparisons (tool search against script mode) for tokens; skill lift (the
same task with and without a skill); cost per useful outcome per routine.
