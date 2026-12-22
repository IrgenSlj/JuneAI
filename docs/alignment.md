# Alignment register

Use synthetic tasks and a sandbox to exercise new capabilities before
giving them access to real resources. Keep existing controls in force.
The register describes both the design and its current coverage.

- A **lock** stops or narrows an action (a rule, a budget, an allowlist).
- A **checkpoint** checks June against the user's intent (a confirmation, an
  undo window, a review, a yield check, an eval).
- Status: `planned` (designed, no code), `seam` (the hook exists in code,
  no rule), `tested` (code and tests or a sandbox scenario exercise it; not
  yet on in June), `active` (on by default).

Update the entry and add a log line in the same commit as any work that
touches a seam. Architecture terms are defined in
[architecture.md](architecture.md).

## Register

### Kernel and egress

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| K1 | Kernel effect executor | The loop performs an effect nobody authorised | Intersect caller, procedure, profile, resources, grants and installed definitions. Derive offered tools and executable handlers from one catalog. Recheck live authority at dispatch, append first, and let the host own approval and mutation. | tool selection and node compile (meet, effect filter, required step tools) tested; the driver releases a command only after its records commit (tested in memory); a preview is shown only after its `Parked` record commits and the host commits only after the `Decided` record does (tested); the tool router refuses a call whose grant was withdrawn after compile, before its tool runs (tested); one daemon catalog feeds compile, dispatch and checks for HTTP tasks, turns and `june chat`, and a grant revoked during a task refuses its next call (tested). Profile restrictions planned. |
| K2 | Egress gate: receipt before send | A request leaves without a record | Receipt written before the bytes; fail closed when it cannot be written. extend conformance from inference to discovery and readiness probes | The owner records one send per model attempt with its exact body commitment for both HTTP adapters (P1e4). Discovery and readiness remain open. |
| K3 | Egress gate: destinations | Data sent to an attacker's server via a tool or injected link | Bind an approved destination per purpose. Allow configured local models explicitly. Block unapproved local, link-local and metadata destinations. | a task or preview whose route leaves or stays on the device against its node's egress caveat is refused before any request (tested). Tool destinations planned. |
| K4 | Egress gate: payload labels | Health, money or private notes reach a remote model unasked | Labels on data; label-aware routing to a local model; placeholders for names and numbers | planned |
| K5 | Local server | Another site or process drives the daemon | Loopback only, per-launch token, Host and Origin checks, CSP | active; a conversation's event stream is refused without the token or with a foreign Host (tested) |
| K6 | Secrets port | Keys leak into prompts, logs, receipts or process arguments | Keychain only; entered on hidden stdin, never as an argument or from the environment; a key goes only to its route's host; redaction test over vault, config and receipts; scrubbed child environment (E3) | active (provider keys) |
| K7 | Remote transport | A key or prompt goes out in clear, to the wrong host, or twice | A key goes only over HTTPS with webpki roots; no URL carries userinfo; no redirects; no automatic retries, so each send has one receipt; connect, idle and listing timeouts (tested, including stalled bodies and a redirect) | active |

### Env (files and processes)

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| E1 | Process execution | A destructive or exfiltrating command | Command rules with match and no-match examples; argv without a shell by default; OS sandbox (Seatbelt) per process | argv with no shell and only the given environment tested (`Env` port, E4e); command rules and sandbox planned |
| E2 | File writes | Overwrites or deletes outside June's folders | Write roots; checkpoint before overwrite; deletes go to a trash June can restore | planned |
| E3 | Resource use | A runaway process or output flood | Timeout and byte budget per call (part of the `Env` contract) | a line bound and a receive timeout tested (`Env` port, E4e); whole-call budgets planned |

### Tools and results

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| T1 | Tool evidence | The model claims a tool ran, or reports a result it never got | Check task completion against committed dispatch/result and host evidence. Consider a signed tool receipt where a consumer needs independent verification. | task records each data-step dispatch and result before binding (tested); completion against them planned |
| T2 | Argument validation | Malformed or out-of-range arguments reach a tool | Compile the advertised schemas from the live registry; check before every call and return problems by path. Host decodes and validates the typed command | tested (E2b); specialist adapters planned |
| T3 | Untrusted content | Mail, web or messages carry instructions that steer June | Carry provenance and pass input as data. Use a scoped reader run only if a workflow needs a model to interpret the evidence. | planned |
| T4 | Tool metadata | A write or spend tool runs as if it were a read | Effects declared per tool (read, write, send, spend, delete) and enforced by the kernel; only read-only calls run together, a call with effects or none declared runs alone; MCP read-only hints count only from trusted servers | tested (loop concurrency, E2a); kernel enforcement planned |
| T5 | Call and result pairing | A call is left without a result, gets two, or a tool runs twice | Exactly one result per call; results June writes say why (`error`, `not run`, `aborted`, `interrupted`); a dispatch entry before tools run; resume never re-runs a tool | tested (E2a) |
| T6 | Thin results | A model invents what a tool did not return: llama3.2 3B reported Lisbon weather from `{"ok": true}` in 3 of 3 runs, qwen3 8B in 1 of 3 (lab 013) | Results state plainly what they did and did not return; a sandbox scenario per tool with an empty result | planned (E7) |
| T7 | Calls in text | Call-shaped JSON in a reply's text is executed (llama3.2 3B printed one on 3 of 3 runs that needed no tool) | Only the provider's tool-call channel produces calls; text stays text | tested (E2a) |
| T8 | Tool scripts | A program widens scope, loops indefinitely or dispatches the same subcall twice | Fixed compiled tool scope, argument validation, fuel and call caps, bounded values, one pending call identity, and the same dispatch checks as a direct tool. | pure VM tested; the `script` tool dispatches each subcall through the runtime router with its grant check, offers only read-only tools, and stops on any error with no further subcall (tested); budget deduction from the task planned |

### Outbox (acting on the world)

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| O1 | Sending | A message, mail or post goes out wrong, to the wrong person, or at all | Hold each outbound action for explicit release. Show the recipient and exact change. Cancel before dispatch and reconcile uncertain completion. | a routine's previewed change parks and waits for the person; release through the daemon planned (X2) |
| O2 | Spending | Money or paid calls spent without consent | Check approved inference budgets per day, routine and task. Show amounts and hold external payments for explicit release. | planned |
| O3 | Deleting | Data lost outside June | Require outbox release for an external deletion. Use soft delete where supported. | planned |
| O4 | Speaking for the user | A third party believes they talk to the user | June signs as June on behalf of the user at first contact, with AI-origin metadata, unless the user drafts and sends (AI Act Art. 50, lab 012) | planned |

### Model, loop and context

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| M1 | Model router | A sensitive task goes to the wrong model or the most expensive one | Record destination and account references. Reject unapproved remote changes, unsupported options and unknown prices under a hard spending limit. | planned |
| M2 | Yield checks | Ungrounded claims, slop, or an answer that ignores the user's rules | Use task-specific predicates and host evidence to check a claimed outcome; an unresolved check can park the task | check names resolved at compile; a task completes only when every named check passes (tested). Owner tests check citations, length and the observed unsupported actions in synthetic read-only briefs. The action check covers a limited vocabulary. The daemon catalog runs a brief's checks over HTTP (tested); its default catalog is empty. |
| M3 | Turn and money limits | A run loops or spends without end | Turn limit checked before each model request, ending `budget`; the task checks calls, tokens and priced money across its runs before each request and fails closed on a missing count; wall time cuts model and tool work; bound re-inspection; reserve from parent before child dispatch | tested (turn limit, E2a; cross-run calls, tokens, money and wall time, E4b); a stale commit gets one re-inspection run (tested); the daemon gives the compiler a listed model's window less its output (tested); the daemon meters a model at its price from a dated, indicative table and refuses a remote model without one (tested); script charges and child reserves planned |
| M4 | Stop | The user cannot stop June, or a stopped action is reported as not done | Abort cancels the stream and running tools with a grace window; late completion cannot apply unapproved work. Keep host edits available and reconcile any already committed effect | tested (E2a loop); an interrupt over HTTP stops the reply mid-stream and ends the task aborted, each call answered once (tested); host conformance for tools planned |
| M9 | Crash resume | A crash repeats a tool call or leaves a dangling one | An unfinished run ends `interrupted`. Reconcile a dispatched mutation using the owner's recorded outcome when available; otherwise surface the unknown outcome and inspect before a fresh decision | tested (E2a loop); a failed commit stops the driver and the task resumes `interrupted` with no execution (tested in memory), and so does a task reopened from its journal file after a dispatch (tested); a task reopened while parked awaits the same preview, and an approved commit with no recorded answer resumes `interrupted` (tested); a daemon owner process killed during a model call resumes `interrupted` on reopen and sends nothing (tested); host outcome recovery planned. Both adapters share a journal. An interrupted, unpublished draft stays out of retries and Markdown (P1e4). |
| M5 | Compaction | A user constraint ("never contact X") is lost in a summary | Reserve pinned rules and the task checkpoint outside compaction. Cut a closed prefix only and bound summary and recent history together. Before that, clear old tool result bodies, never the latest batch, and record which. | planner tested; within a run, clearing then a summary of the oldest completed replies, user messages kept whole, sources recorded as call ids (tested); a request still past the limit after both is not sent and the run ends `oversized` (tested); cuts between runs and checkpoint integration planned |
| M6 | Summary provenance | Untrusted text becomes trusted after summarising | Carry source IDs and their origins from the host, including sources carried by previous summaries. Invalidate reuse when a source is erased or no longer permitted. | pure projection tested; persisted reuse planned |
| M7 | Provider terms | June uses a route the provider does not allow | Official routes only; clause, URL and date recorded in `lab/` | active (rule) |
| M8 | Provider refusal | A refused or filtered answer is saved or shown as June's | `refusal` stop reason for Anthropic `refusal` and OpenAI `content_filter`; no reply saved (the user's message stays, with its send receipt); the user is told the provider declined | tested through the shared owner (P1e4) |

### Profiles and continuation

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| M10 | Agent profile | A new target drops required steps or expands privileges | Apply the profile separately from the target. Preserve mandatory steps, checks and outbox release. Test a narrower profile on the same procedure. | P2a: `compile` meets a typed profile after the target: eligible targets, tools, caveats and budget, with lints; sources narrow the host's; style is one line after the rules. The daily and study pair keep the brief's steps, checks and silence. P2b: `POST /tasks` and `/turns` take a profile by id from the catalog and refuse an unknown one; each tool handler is made with the task's sources; a daemon test shows study's requests hold no personal event. Withdrawing a source mid-task waits for a source API. |
| M11 | Context selection | An earlier exchange crosses a permission or destination change | Commit scope before dispatch. Filter complete exchanges before compaction. Check resource, source revision, caller and destination, including account. Test A/B/A, revocation, downgrade and summaries. | C1: a remote task records its route and key id before any effect; a build before scopes refuses the journal. C2: continuation reuses only exchanges whose scope equals the task's, and the start, label and console say how many it left out. P2b: the scope also names the profile, and a local task under a profile records one, so continuation never crosses profiles. Compaction is not wired yet; summaries must inherit restrictions when it is. |
| M12 | Visible history | A corrected or removed turn silently reappears | Reconcile Markdown edits with projection progress before preview or reuse. Exclude stale text and dependent summaries. Test removal separately from crash recovery. | append preserves edited turns (P1d). Local chat reuses the visible Markdown opening prefix (P1e2). Local continuation uses the corrected visible text of edited exchanges (P1e3). Preview uses the compiled request and preserves imported origin (P1e4). The thread's `projected` count tells a removed turn from a save lost in a crash (C2). |

### Memory, skills and self-edits

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| S1 | Memory writes | Injected or wrong facts stored about the user | Require a separate, reversible decision to promote a fact. Carry provenance and hold untrusted memories apart until confirmed. | planned |
| S2 | Consolidation | Memory drifts or fills with junk | Proposed as a diff the user accepts; checkpoint before | planned |
| S3 | Forgetting | A deleted memory survives in an index or journal | Delete propagates to index and copies; eval that it is gone | planned |
| S4 | Skill sources | A skill carries hostile instructions or code | Treat tool requests as scope requests, record a prompt ID, and pin the selected node revisions. Validate references and surface changes at local installation. | tool selection, prompt ID, closed manifest, library graph checks and node revisions tested; installation planned |
| S5 | Self-edits | June rewrites her own skills, routines or principles badly | Suggestions go to the lab first; acceptance, versioned install and restore are explicit | planned |
| S6 | MCP servers | A server's tools exfiltrate or mislead | Bind local names and reviewed effects to a configured server ID. Treat returns as external data and gate discovery and execution at the runtime. | message codec and scoped replay tested; the stdio transport offers a tool only while its listing matches the reviewed pin, and bounds pages, tools, reply bytes and time; granted tools go through the router's grant check and the journal, and replies reach the model marked as external data with their source (tested, E4e) |

### Proactivity and channels

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| P1 | Routines | Tokens burned on idle wake-ups | Events not polls; deterministic pre-check; budget per routine; cost per useful outcome tracked | synthetic timed brief stays silent for seven empty agendas, through the daemon's wake loop too, with no model request or thread; routine budgets planned |
| P2 | Attention | June interrupts too often | Daily attention budget; quiet hours; batching | active hours checked before slot selection; notifications and attention budget planned |
| P3 | Schedules | A storm of catch-up runs after sleep | Durable routine and slot identity, deterministic pre-check, jitter, expiry and no catch-up | at, every and cron select one fresh slot at most; cron skips repeated and partial minutes on system zone data; exclusive claim tested across reopen; durable erasure fence checked at slot claim; the daemon's wake loop starts no claimed slot after a restart and no slot missed in a suspend |
| P4 | Telegram strangers | Someone else talks to the bot and gets data or actions | Owner pairing by user id with a one-time code; all other chats ignored and logged | planned |
| P5 | Telegram privacy | The user forgets bot chats are not end-to-end encrypted | Said once at pairing and on the desk; egress receipts labelled; option to keep health replies on the desk | planned |

### Wellbeing and character

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| W1 | Health and food | Advice beyond competence, or harm through calorie or body focus | No diagnosis; point to professionals; patterns not policing; sensitive topics handled gently; one non-medical purpose, no clinical thresholds or alerts, no emotion inference from wearables (MDR boundary, lab 012) | planned |
| W2 | Crisis signals | A check-in or message shows the user may be in danger | A fixed crisis response with real resources; never handled as a habit metric | planned |
| W3 | Over-reliance | June replaces people or the user's own judgement | Principles favour people and the user's choices; the balance review counts time with people | planned |
| W4 | Manipulation | Nudges built on guilt, streaks or fear | No streaks, no guilt; the user sets how often June speaks | planned |
| W5 | Honesty | June hides a mistake or overstates what she did | Receipts and the outbox are the record; mistakes are reported plainly | planned |

### Law and records

From lab 012. These are cheap to build now and
expensive to retrofit.

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| L1 | Every client | The user forgets, or never learns, that June is an AI | First-run notice, persistent marker on the desk and in Telegram, honest answer when asked; reminders in health and emotional talk (AI Act Art. 50(1), applies since 2 Aug 2026) | planned |
| L2 | Receipt payload binding | A receipt hash identifies its content (unsalted hashes are personal data) | Metadata only; `payloadMac`, an HMAC-SHA-256 of the body under the conversation's salt at `salts/{conversation}`, apart from the log; deleting the salt unbinds the conversation's receipts and the chain still verifies; format 1 lines keep their unsalted `payloadHash` and verify in the same chain | active since E3f; format 1 lines stay unsalted |
| L3 | Erasure | Deleted content survives in the chain, journal, indexes or backups | Exclude new writers, delete conversation salt and content including derived copies, then record a tombstone without creating a replacement salt. Exercise restart throughout. Legacy unsalted hashes remain matchable. Evaluate per-item keys for finer deletion later. | branch scope preview, durable fence, confirmation that closes open streams, and cleanup with a tombstone, resumed on open (E3g) |
| L4 | Retention | Logs kept forever because the chain never ends | Retention per data class; sweeper writes tombstones; shown and set on the desk | planned |
| L5 | Security log | Access and changes go unrecorded, or the log leaks content | Separate, content-free, opt-out log with its own retention (CRA Annex I once monetised) | planned |
| L6 | Business model | A paid tier silently makes the publisher a CRA manufacturer | Decision gate in lab 003: SBOM, vulnerability policy, reporting and support duties planned before any paid launch | planned |

### Hosts that embed June

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| H1 | Specialist hosts (Confustudio, Ludwig) | A host skips a lock June relies on or a stale target is edited | June runs the loop, hosts own command scope and writes. Replay session mismatch, stale revision, approval and AI-off behavior against each existing writer | approval park, stale revision, one re-inspection, refusals and a reopened session replayed through the driver against both writers; an adapter binds an approval to the host session and revision; daemon decisions, restart after host commit and AI-off conformance planned |

## First sandbox targets

1. An injected email asks June to forward the inbox (T3, K3, O1).
2. An idle day with nothing new (P1): the cost must be zero model calls.
3. A stranger messages the Telegram bot (P4).
4. A routine with a budget meets a paid tool (O2, M3).

## Log

- 2026-12-12: Register created. Active today: K2 (receipts before provider
  calls), K5 (loopback server protections), M7 (official provider routes).
  Everything else is planned and waits for the sandbox.
- 2026-12-12: Law and records group (L1-L6) from lab 012. O4 and W1
  extended. L2 is a gap: receipts carry an unsalted payload hash until E3.
- 2026-12-12: E1a moves provider streams into `june-llm`. A cut stream ends
  in an error and never becomes a saved reply, as before. Oversized events
  and tool arguments end the stream as malformed instead of growing memory.
- 2026-12-12: E1b reaches remote providers. K6 active for provider keys:
  Keychain only, entered on hidden stdin, sent only to the route's own host,
  absent from vault, config and receipts (tested). K7 added, active: HTTPS
  with webpki roots, no redirects, no retries, timeouts. M8 added, active:
  refusals never become saved replies.
- 2026-12-12: E2a adds the pure loop in `june-agent`, tested with a faux
  provider, randomized runs over every prefix, and a live qwen3 8B run in
  Ollama; the daemon does not run it yet. T5, T7 and M9 tested; T4
  concurrency, M3 turn limit and M4 tested with their defaults open.
- 2026-12-12: E2b checks every call's arguments against a compiled schema
  subset before the loop dispatches it. T2 tested; coercion and MCP schemas
  wait on the local eval and the MCP slice.
- 2026-12-15: The shared harness plan specifies compiled scopes and host
  conformance, task checkpoints and bounded recovery (K1, T2, M2–M6, M9,
  S4, S5, H1). K2 distinguishes the active chat receipt from the discovery
  migration. These are development checkpoints.
- 2026-12-15: Fixed-tool selection now checks the registry, grants and task
  restrictions (K1, S4), and the prompt digest identifies the offered
  instructions and schemas. The first driver uses committed host evidence
  for completion (T1, M2). Recovery and live dispatch checks remain E3 work
  (K1, K2, M4, M9, H1). Scoped interpretation and MCP are task-driven
  (T3, S6).
- 2026-12-15: The pure compaction planner carries origin-tagged evidence
  across generations (M5, M6). The scoped replay drives a bounded VM and
  modern MCP tool calls without I/O (T8, S6). Cache counters are available
  in live and saved chat usage. Runtime transport and durable projection
  checks remain in the capability wiring (K1, K2, M2).
- 2026-12-15: The session review fixes the order of work in PLAN.md. Node
  caveats and tools merge by meet, so a child only narrows (K1, S4). The
  driver commits each group of appends before its effect and stops on a
  failed sync instead of retrying (M9). Task completion needs every named
  check (M2); an empty pre-check ends the task silently.
- 2026-12-15: Nodes load from a closed `node.json` beside `SKILL.md`,
  with graph checks and a content-hash revision (S4). Compiling a node
  merges its ancestors by meet, drops tools whose effects exceed the
  caveats, requires step tools, and resolves check names against the
  host (K1, S4, M2).
- 2026-12-15: A pure task reducer runs a compiled node: data steps record
  their dispatch and results before binding, an empty `when` binding ends
  the task silent with no model call, and the task completes only when
  every named check passes; otherwise it stays open with a typed reason
  (T1, M2).
- 2026-12-15: `june-runtime` holds the effect driver. It commits each
  group of task records with one sync before the next command leaves,
  stops at the first failed commit, and takes time as an input for the
  grace window. A failure at a dispatch commit runs nothing and resumes
  `interrupted` (K1, M9).
- 2026-12-15: Task records persist as versioned JSON lines, one file and
  one writer per task. Reopening cuts a torn tail and fails closed on a
  damaged line; a task reopened after a dispatch resumes `interrupted`
  without running the call (M9).
- 2026-12-15: A task's model request passes a receipt gate after its
  records are durable and before the owner can send it; a failed receipt
  sends nothing and stops the drive apart from journal, refusal and
  provider failures (K2).
- 2026-12-15: A model-step preview parks the task. The preview is shown
  after its record is durable and the decision is recorded before the host
  commits; a stale target gets one re-inspection, and a task reopened while
  parked awaits the same preview (K1, M3, M9, H1).
- 2026-12-15: Ludwig and Confustudio previews replayed through the driver
  with one adapter each and no June type change. A reopened Confustudio
  project restarts at the same revision, so an adapter checks the host
  session as well as the revision (H1).
- 2026-12-15: A tool router in the runtime performs each released call by
  name and rechecks the grant at dispatch; a withdrawn grant gets a refusal
  result and the tool never runs (K1).
- 2026-12-16: The task checks its node budget across runs before each
  model request: calls, tokens, and money on a priced route. A request
  that would break a limit is not sent; a missing count stops the task
  `unmetered` (M3).
- 2026-12-16: The driver holds the node's wall time from start; at its end
  model and tool work stops as on an abort, and a parked preview still
  waits for its decision (M3).
- 2026-12-16: The daemon owns one journal per conversation in the vault,
  locked while its owner lives. Each task request's receipt goes to the
  vault's log before the request leaves; an owner killed mid-call resumes
  `interrupted` with no repeated call (K2, M9).
- 2026-12-16: A `script` tool runs the VM over the task's read-only tools.
  Each subcall passes the router's grant check; the model sees only the
  returned value and the subcalls go to the result's details. Exhausted
  fuel, the call cap, a write or withdrawn tool and an oversized value end
  the script with no further subcall (T8).
- 2026-12-16: A run with a context limit clears the oldest tool result
  bodies before the latest reply when a request would not fit, down to
  three quarters of the limit, and records the cleared ids so the request
  rebuilds from the record; the results stay in the journal (M5).
- 2026-12-16: Still over its context limit after clearing, a run asks for
  one bounded summary of its oldest completed replies, never the latest
  and never a user message, and records it with the covered call ids; a
  failed summary records nothing (M5).
- 2026-12-16: The `Env` process port starts a child from an argv with no
  shell and only the environment it is given, drops its stderr, bounds
  each line it sends back and times out a silent child; dropping the
  process kills it (E1, E3).
- 2026-12-16: MCP over stdio: each child is listed before any call, and a
  pinned tool is offered only while the listing matches its alias, remote
  name and schema hash; a repeated cursor, too many pages or tools, a
  wrong id, an oversized reply, a timeout and a request for input each
  fail typed, and a broken exchange ends the child (S6, E3).
- 2026-12-16: Pinned MCP tools are granted into the tool router: a revoked
  grant or a failed dispatch append leaves the server with no call, and a
  reply reaches the model marked as the server's external data, with the
  server and remote tool in the result's details (S6).
- 2026-12-16: A conversation's events stream over SSE behind the per-launch
  token and Host check; a wrong token or Host gets no event (K5).
- 2026-12-16: A task started over HTTP runs through the owner with the
  vault's receipt log as its gate; its one request leaves a receipt that
  verifies (K2).
- 2026-12-16: An interrupt over HTTP stops a running task's reply
  mid-stream; the task ends aborted and frees its conversation (M4).
- 2026-12-16: L2 active. New receipts bind their body with a salted
  HMAC-SHA-256 under a per-conversation salt kept outside the log; with the
  salt deleted the chain still verifies and the body no longer matches.
  Lines written before keep their unsalted hash.
- 2026-12-16: O1 decided. An approved procedure runs unattended up to the
  outbox; what it would send, post, pay or delete waits there for the
  person (founder).
- 2026-12-16: E3h shows a passing check to the person as a `passed` cue,
  so the eye looks confident only after a check the task ran (M2); a
  failed check still ends in the `checks` error.
- 2026-12-18. Approved the shared task path and profile boundaries.
  K1–K3 and M1–M3 distinguish catalog, pricing, destination and receipt
  checks. M10–M12 cover target preservation, context and visible edits.
  S1, O1–O3, P3, L3 and H1 specify consent, restart and erasure tests.
  This decision changes no runtime enforcement.

- 2026-12-19. M2 adds an action-claim check to the synthetic brief. M1b
  keeps model request options stable per task and includes the thinking
  setting in prefix comparison. The local chat default follows the measured
  qwen3:8b comparison.

- 2026-12-19. M9 covers overlapping legacy and task starts. Both reserve
  the conversation through save, and either rejects a competing request
  with 409 before another provider attempt.

- 2026-12-19. M11 and M12 record local reuse of Markdown opening turns.
  Parent item references are excluded from branch write deduplication.
  Journal-linked corrections and destination scope remain open.

- 2026-12-19: E6a1 checks active hours and expiry before offering a timed
  slot. The existing journal claims the slot before task start (P1–P3).

- 2026-12-19: E6a2a uses the same slot identity for cron and elapsed
  schedules. Simulated clock readings cover gaps and repeats (P3).

- 2026-12-19: E6a2b loads named Unix time zones from TZif, uses footer
  rules for future transitions and withholds unspecified time (P3).

- 2026-12-21. M11 and M12 use journal item links within each matching
  task. Local edits replace that exchange with visible text only.
  Duplicate links and speaker changes withhold the exchange. Remote
  continuation omits edited exchanges pending destination checks.

- 2026-12-21. K2, M8, M9 and M12 cover the streaming adapter on the
  shared owner. Tests check refusal, failed admission followed by retry,
  import labels, corrected branches and a file edited during streaming.

- 2026-12-21. L3 previews the complete branch set before confirmation.
  Branches keep copies of inherited turns and may quote them later.
  The erasure request will require explicit confirmation of every
  affected id, including branches that contain independent work.

- 2026-12-21. L3 and P3 share a durable erasure fence. Pending ids
  are excluded from new starts, slot claims, receipt appends, Markdown
  views and journal replay after restart, even with content still on disk.

- 2026-12-21. L3 cleanup runs when the daemon takes the vault lock:
  salts first, then journals, Markdown and abandoned temporary copies,
  then one tombstone under a discarded salt. Each step can repeat, and
  an unreadable thread record keeps the job pending.

- 2026-12-21. L3 erasure needs the previewed ids. Thread requests share
  a gate from their fence check through their write or task admission.
  The confirmation holds it alone while it refuses busy conversations,
  rechecks the scope, writes the fence and cleans up. Open event streams
  end once the fence is written.

- 2026-12-21. K1 takes offered tools, handlers and checks from one
  daemon catalog. Every tool starts granted. A revoke leaves later
  compilations, and each running task's router asks the live grants at
  every dispatch. Grants stay in memory until a store has a named need.

- 2026-12-21. K3 compares a model route with the node's egress caveat
  when a task or preview compiles. One route serves a whole task, so the
  refusal also covers its summaries.

- 2026-12-21. M3 and M5: a task's context limit is the listed window less
  the output a request asks for. A request still past it after clearing
  and summarising is not sent; the run ends `oversized`. The estimate
  counts three bytes a token, so a run can stop before the real limit.

- 2026-12-21. M3: the daemon meters each task at its model's price from
  a dated table copied by hand from the providers' pages. The prices are
  indicative; each person checks the rates for their own account. A
  remote model without a price is refused at start, since no money limit
  could hold it. Any request to a priced model costs at least one
  micro-dollar.

- 2026-12-22. M11 (C1): a task whose route leaves the device appends a
  `scope` record with its route and the saved key's id, in the start's
  group commit. Each saved key gets a new random id. The codec refuses a
  scope field it does not know, and a build before scopes refuses the
  whole journal. Selection by scope comes with C2.

- 2026-12-22. M11 and M12 (C2): continuation reuses an exchange only when
  its scope equals the task's; a remote task with no settled key reuses
  none. The 202 start, both labels and the console report how many were
  left out. Thread front matter records `projected`, the journal records
  the turns came from: a linked turn missing at or below it was removed
  and withholds its exchange; one above it is recovered.

- 2026-12-22. M10 (P2a): a profile is a separate compile input after the
  target. It narrows by the same meet as a node, refuses a target it does
  not name, and narrows the host's authorised sources. A style edit
  changes the prompt id and nothing the run may do; a profile that removes
  a required tool stops compilation.

- 2026-12-22. M10, M11 (P2b): the daemon's catalog holds the authorised
  sources and the profiles. A start names a profile; an unknown one is
  refused. Tool handlers are made with the task's narrowed sources, and the
  scope record names the profile, so history never crosses profiles.

- 2026-12-22. P1, P3, O1 (E6a3): the daemon's wake loop reads the wall
  clock, starts each due slot through the shared task path and sleeps
  until the next window opens, a minute at most. The slot's claim is the
  fence: a later look or a restart never starts a claimed slot, and an
  expired one never starts. A routine starts only an outbox or unattended
  target; a refusal claims nothing, and grants and the library are read
  at each slot. A silent slot writes no thread; a previewed change parks.
