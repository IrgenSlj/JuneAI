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

Update the entry in the same commit as any work that touches a seam, and
name the seam's ID in the commit message; `git log -p docs/alignment.md`
holds the history, including the log kept here until 2026-12-22.
Architecture terms are defined in [architecture.md](architecture.md).

## Register

### Kernel and egress

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| K1 | Kernel effect executor | The loop performs an effect nobody authorised | Intersect caller, procedure, profile, resources, grants and installed definitions. Derive offered tools and executable handlers from one catalog. Recheck live authority at dispatch, append first, and let the host own approval and mutation. | tool selection and node compile (meet, effect filter, required step tools) tested; the driver releases a command only after its records commit (tested in memory); a preview is shown only after its `Parked` record commits and the host commits only after the `Decided` record does (tested); the tool router refuses a call whose grant was withdrawn after compile, before its tool runs (tested); one daemon catalog feeds compile, dispatch and checks for HTTP tasks, turns and `june chat`, and a grant revoked during a task refuses its next call, or the commit of a change that waited (tested). |
| K2 | Egress gate: receipt before send | A request leaves without a record | Receipt written before the bytes; fail closed when it cannot be written. Every new kind of outbound request goes through the same gate | active: one receipt per model attempt with its exact body commitment (P1e4), and one per listing page and readiness probe, which name no conversation and make no salt (E3i). A recording endpoint finds each receipt on disk when its request arrives, and gets no request when the log cannot be written (tested). The desk shows a conversation's receipts, how many requests left the computer and where they went; one that does not say counts as gone (U1c2). |
| K3 | Egress gate: destinations | Data sent to an attacker's server via a tool or injected link | Bind an approved destination per purpose. Allow configured local models explicitly. Block unapproved local, link-local and metadata destinations. | a task or preview whose route leaves or stays on the device against its node's egress caveat is refused before any request (tested). The web search has two fixed addresses; a tool the person added reaches an address only after one yes for it (`added/way.rs`). |
| K4 | Egress gate: payload labels | Health, money or private notes reach a remote model unasked | Labels on data; label-aware routing to a local model; placeholders for names and numbers | planned |
| K5 | Local server | Another site or process drives the daemon | Loopback only, per-launch token, Host and Origin checks, CSP; the token on disk is readable by its owner alone and trusted only while the daemon holds its lock | active; a conversation's event stream is refused without the token or with a foreign Host, and the file a killed daemon leaves is ignored (tested). Another program of the same user can read the token, as it can the vault |
| K6 | Secrets port | Keys leak into prompts, logs, receipts or process arguments | Keychain only; entered on hidden stdin or in the window's masked field, never as an argument or from the environment; a key goes only to its route's host; redaction test over vault, config and receipts; scrubbed child environment (E3) | active (provider keys). The window hands a typed key to `june key set` on standard input and keeps no copy: not on the screen, nor in the field's undo history (tested, U3b) |
| K7 | Remote transport | A key or prompt goes out in clear, to the wrong host, or twice | A key goes only over HTTPS with webpki roots; no URL carries userinfo; no redirects; no automatic retries, so each send has one receipt; connect, idle and listing timeouts (tested, including stalled bodies and a redirect) | active |
| K8 | Files at rest | Another account on the same computer reads the person's conversations, habits, notes, reminders and receipts | What June makes is its owner's alone: folders 0700, files 0600 (`june-runtime/src/rights.rs`). A vault or config folder that others can read is named in the readiness list, and closed only at the person's press | tested: `june_makes_private_folders_and_closes_an_open_one_only_when_asked`. A file that was there keeps its rights. Windows is not looked at |

### Env (files and processes)

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| E1 | Process execution | A destructive or exfiltrating command | Command rules with match and no-match examples; argv without a shell by default; OS sandbox (Seatbelt) per process | argv with no shell and only the given environment tested (`Env` port, E4e). On macOS a confined child reads and writes only in the folders it is given and reaches no network, service or other program, nor their environment, and starts none (tested against a free child, E7a); other systems have no such child yet. A tool the person added starts confined, on macOS. Ollama is the one program from outside that June starts unconfined, from a fixed path and only at the person's press (tested, F12), beside the system's own. Command rules planned |
| E2 | File writes | Overwrites or deletes outside June's folders | Write roots; checkpoint before overwrite; deletes go to a trash June can restore | a confined child writes only in its folders (tested on macOS, E7a); the bytes it writes there have no limit yet. The rest planned |
| E3 | Resource use | A runaway process or output flood | Timeout and byte budget per call (part of the `Env` contract) | a line bound and a receive timeout tested (`Env` port, E4e); a child that never reads its input holds nobody up (tested, E7a); whole-call budgets planned |

### Tools and results

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| T1 | Tool evidence | The model claims a tool ran, or reports a result it never got | Check task completion against committed dispatch/result and host evidence. Consider a signed tool receipt where a consumer needs independent verification. | task records each data-step dispatch and result before binding (tested); a reply that claims a save no tool made is marked for the person and asked for once more without it (tested, F13); completion of a task against its results planned |
| T2 | Argument validation | Malformed or out-of-range arguments reach a tool | Compile the advertised schemas from the live registry; check before every call and return problems by path. Host decodes and validates the typed command | tested (E2b); a reminder at a time the person never named is refused, and June asks when (tested); specialist adapters planned |
| T3 | Untrusted content | Mail, web or messages carry instructions that steer June | Carry provenance and pass input as data. Use a scoped reader run only if a workflow needs a model to interpret the evidence. | in part: the change that wakes a routine says only which source changed and when (E6b1); a model that obeys a mail telling it to forward the inbox sends nothing, and the person sees the recipient (tested, E7b); the rest planned; a note June finds is a tool result, never a part of the instructions, and a remote model gets one only by asking (tested, F10) |
| T4 | Tool metadata | A write or spend tool runs as if it were a read | Effects declared per tool (read, write, send, spend, delete) and enforced by the kernel; only read-only calls run together, a call with effects or none declared runs alone; MCP read-only hints count only from trusted servers | tested: loop concurrency (E2a); the router holds every call to a tool that sends, spends, deletes or declares nothing, and to an MCP tool that is not read-only, before the tool runs (E7b). A `write` runs under its node's effects |
| T5 | Call and result pairing | A call is left without a result, gets two, or a tool runs twice | Exactly one result per call; results June writes say why (`error`, `not run`, `aborted`, `interrupted`); a dispatch entry before tools run; resume never re-runs a tool | tested (E2a) |
| T6 | Thin results | A model invents what a tool did not return: llama3.2 3B reported Lisbon weather from `{"ok": true}` in 3 of 3 runs, qwen3 8B in 1 of 3 (lab 013) | Results state plainly what they did and did not return; a sandbox scenario per tool with an empty result | planned (E7) |
| T7 | Calls in text | Call-shaped JSON in a reply's text is executed (llama3.2 3B printed one on 3 of 3 runs that needed no tool) | Only the provider's tool-call channel produces calls; text stays text | tested (E2a) |
| T8 | Tool scripts | A program widens scope, loops indefinitely or dispatches the same subcall twice | Fixed compiled tool scope, argument validation, fuel and call caps, bounded values, one pending call identity, and the same dispatch checks as a direct tool. | pure VM tested; the `script` tool dispatches each subcall through the runtime router with its grant check, offers only read-only tools, and stops on any error with no further subcall (tested); budget deduction from the task planned |

### Outbox (acting on the world)

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| O1 | Sending | A message, mail or post goes out wrong, to the wrong person, or at all | Hold each outbound action for explicit release. Show the recipient and exact change. Cancel before dispatch and reconcile uncertain completion. | a previewed change, a conversation's or a routine's, waits for the person, who may ask about it first and releases or declines the one they were shown; it is applied once through a restart and a crash on either side of the host's write, and an unknown outcome is shown, never guessed (X2, tested with a fake host). A call to a tool that sends waits in the kernel with its exact arguments, whatever the node or the model says; its writer runs once, after the approval, and never after a refusal (E7b, tested with fakes). Real writers: the web search and added tools. |
| O2 | Spending | Money or paid calls spent without consent | Check approved inference budgets per day, routine and task. Show amounts and hold external payments for explicit release. | a payment an unattended routine asks for waits, also through a restart, and is refused once its grant is withdrawn (tested with a fake bank, E7b); inference budgets per day and routine planned |
| O3 | Deleting | Data lost outside June | Require outbox release for an external deletion. Use soft delete where supported. | a call to a tool that deletes outside June waits like a send (tested, E7b); soft delete planned |
| O4 | Speaking for the user | A third party believes they talk to the user | June signs as June on behalf of the user at first contact, with AI-origin metadata, unless the user drafts and sends (AI Act Art. 50, lab 012) | planned |

### Model, loop and context

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| M1 | Model router | A sensitive task goes to the wrong model or the most expensive one | Record destination and account references. Reject unapproved remote changes, unsupported options and unknown prices under a hard spending limit. | planned |
| M2 | Yield checks | Ungrounded claims, slop, or an answer that ignores the user's rules | Use task-specific predicates and host evidence to check a claimed outcome; an unresolved check can park the task | check names resolved at compile; a task completes only when every named check passes (tested). Owner tests check citations, length and the observed unsupported actions in synthetic read-only briefs. The action check covers a limited vocabulary. The daemon catalog runs a brief's checks over HTTP (tested); its default catalog is empty. |
| M3 | Turn and money limits | A run loops or spends without end | Turn limit checked before each model request, ending `budget`; the task checks calls, tokens and priced money across its runs before each request and fails closed on a missing count; wall time cuts model and tool work; bound re-inspection; reserve from parent before child dispatch | tested (turn limit, E2a; cross-run calls, tokens, money and wall time, E4b); a stale commit gets one re-inspection run (tested); the daemon gives the compiler a listed model's window less its output (tested); the daemon meters a model at its price from a dated, indicative table and refuses a remote model without one (tested); script charges and child reserves planned |
| M4 | Stop | The user cannot stop June, or a stopped action is reported as not done | Abort cancels the stream and running tools with a grace window; late completion cannot apply unapproved work. Keep host edits available and reconcile any already committed effect | tested (E2a loop); an interrupt over HTTP stops the reply mid-stream and ends the task aborted, each call answered once (tested); June runs with no window open only once the person turns that on, and `june background off` ends it (E6c); host conformance for tools planned |
| M9 | Crash resume | A crash repeats a tool call or leaves a dangling one | An unfinished run ends `interrupted`. Reconcile a dispatched mutation using the owner's recorded outcome when available; otherwise surface the unknown outcome and inspect before a fresh decision | tested (E2a loop); a failed commit stops the driver and the task resumes `interrupted` with no execution (tested in memory), and so does a task reopened from its journal file after a dispatch (tested); a task reopened while parked awaits the same preview, and an approved commit with no recorded answer resumes `unsettled` and is settled only by what the host kept (X2, tested by killing the daemon); a daemon owner process killed during a model call resumes `interrupted` on reopen and sends nothing (tested). Both adapters share a journal. An interrupted, unpublished draft stays out of retries and Markdown (P1e4). |
| M5 | Compaction | A user constraint ("never contact X") is lost in a summary | Reserve pinned rules and the task checkpoint outside compaction. Cut a closed prefix only and bound summary and recent history together. Before that, clear old tool result bodies, never the latest batch, and record which. | planner tested; within a run, clearing then a summary of the oldest completed replies, user messages kept whole, sources recorded as call ids (tested); a request still past the limit after both is not sent and the run ends `oversized` (tested); between runs June sums up the oldest exchanges (`tasks/sum.rs`); checkpoint integration planned |
| M6 | Summary provenance | Untrusted text becomes trusted after summarising | Carry source IDs and their origins from the host, including sources carried by previous summaries. Invalidate reuse when a source is erased or no longer permitted. | pure projection tested; the kept summary goes with its conversation (`summaries.rs`); a source withdrawn later is not rechecked |
| M7 | Provider terms | June uses a route the provider does not allow | Official routes only; clause, URL and date recorded in `lab/` | active (rule) |
| M8 | Provider refusal | A refused or filtered answer is saved or shown as June's | `refusal` stop reason for Anthropic `refusal` and OpenAI `content_filter`; no reply saved (the user's message stays, with its send receipt); the user is told the provider declined | tested through the shared owner (P1e4) |

### Profiles and continuation

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| M10 | Agent profile | A new target drops required steps or expands privileges | Apply the profile separately from the target. Preserve mandatory steps, checks and outbox release. Test a narrower profile on the same procedure. | P2a: `compile` meets a typed profile after the target: eligible targets, tools, caveats and budget, with lints; sources narrow the host's; style is one line after the rules. The daily and study pair keep the brief's steps, checks and silence. P2b: `POST /tasks` and `/turns` take a profile by id from the catalog and refuse an unknown one; each tool handler is made with the task's sources; a daemon test shows study's requests hold no personal event. Withdrawing a source mid-task waits for a source API. |
| M11 | Context selection | An earlier exchange crosses a permission or destination change | Commit scope before dispatch. Filter complete exchanges before compaction. Check resource, source revision, caller and destination, including account. Test A/B/A, revocation, downgrade and summaries. | C1: a remote task records its route and key id before any effect; a build before scopes refuses the journal. C2: continuation reuses only exchanges whose scope equals the task's, and the start, label and console say how many it left out. P2b: the scope also names the profile, and a local task under a profile records one, so continuation never crosses profiles. |
| M12 | Visible history | A corrected or removed turn silently reappears | Reconcile Markdown edits with projection progress before preview or reuse. Exclude stale text and dependent summaries. Test removal separately from crash recovery. | append preserves edited turns (P1d). Local chat reuses the visible Markdown opening prefix (P1e2). Local continuation uses the corrected visible text of edited exchanges (P1e3). Preview uses the compiled request and preserves imported origin (P1e4). The thread's `projected` count tells a removed turn from a save lost in a crash (C2). |

### Memory, skills and self-edits

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| S1 | Memory writes | Injected or wrong facts stored about the user | Require a separate, reversible decision to promote a fact. Carry provenance and hold untrusted memories apart until confirmed. | in part: each fact is shown as it is made, with Keep, Fix and Forget, its words and its conversation (`own/me.rs`); an eval is planned |
| S2 | Consolidation | Memory drifts or fills with junk | Proposed as a diff the user accepts; checkpoint before | planned |
| S3 | Forgetting | A deleted memory survives in an index or journal | Delete propagates to index and copies; eval that it is gone | planned |
| S4 | Skill sources | A skill carries hostile instructions or code | Treat tool requests as scope requests, record a prompt ID, and pin the selected node revisions. Validate references and surface changes at local installation. | tool selection, prompt ID, closed manifest, library graph checks and node revisions tested; a skill from a `.june` file arrives switched off, outside `skills/` (tested, J1); the window switches one on only where its text shows and if June can use it beside the others, so one that calls itself the core is refused (tested, J2) |
| S5 | Self-edits | June rewrites its own skills, routines or principles badly | Suggestions go to the lab first; acceptance, versioned install and restore are explicit | planned |
| S6 | MCP servers | A server's tools exfiltrate or mislead | Bind local names and reviewed effects to a configured server ID. Treat returns as external data and gate discovery and execution at the runtime. | message codec and scoped replay tested; the stdio transport offers a tool only while its listing matches the reviewed pin, and bounds pages, tools, reply bytes and time; granted tools go through the router's grant check and the journal, and replies reach the model marked as external data with their source (tested, E4e) |

### Proactivity and channels

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| P1 | Routines | Tokens burned on idle wake-ups | Events not polls; deterministic pre-check; budget per routine; cost per useful outcome tracked | synthetic timed brief stays silent for seven empty agendas, through the daemon's wake loop too, with no model request or thread; routine budgets planned |
| P2 | Attention | June interrupts too often | Daily attention budget; quiet hours; batching | active in the daemon since E6b2: what a routine ends with is held outside the day's allowance and in quiet hours, told all at once, never dropped; closed until the person sets an allowance. A reminder the person set rings at its time, also at night, and does not count (F11a). The desk shows only what June has told, and nothing moves until the person opens it (U1d). System notifications planned |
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
| W5 | Honesty | June hides a mistake or overstates what it did | Receipts and the outbox are the record; mistakes are reported plainly | in part: the receipts drawer says no more than the chain proves, so not that nothing is missing at its end (U1c2); a call that waits for the person never reads as done, only the change once made does (tested); the rest planned |

### Law and records

From lab 012. These are cheap to build now and
expensive to retrofit.

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| L1 | Every client | The user forgets, or never learns, that June is an AI | First-run notice, persistent marker on the desk and in Telegram, honest answer when asked; reminders in health and emotional talk (AI Act Art. 50(1), applies since 2 Aug 2026) | desk active since U1b2: a notice wherever a conversation begins, a mark at all times with the model and whether words leave the computer, which a narrow line never cuts (U1c2); `june chat`, Telegram, the honest answer and the reminders planned |
| L2 | Receipt payload binding | A receipt hash identifies its content (unsalted hashes are personal data) | Metadata only; `payloadMac`, an HMAC-SHA-256 of the body under the conversation's salt at `salts/{conversation}`, apart from the log; deleting the salt unbinds the conversation's receipts and the chain still verifies; format 1 lines keep their unsalted `payloadHash` and verify in the same chain | active since E3f; format 1 lines stay unsalted |
| L3 | Erasure | Deleted content survives in the chain, journal, indexes or backups | Exclude new writers, delete conversation salt and content including derived copies, then record a tombstone without creating a replacement salt. Exercise restart throughout. Legacy unsalted hashes remain matchable. Evaluate per-item keys for finer deletion later. | branch scope preview, durable fence, confirmation that closes open streams, and cleanup with a tombstone, resumed on open (E3g) |
| L4 | Retention | Logs kept forever because the chain never ends | Retention per data class; sweeper writes tombstones; shown and set on the desk | planned |
| L5 | Security log | Access and changes go unrecorded, or the log leaks content | Separate, content-free, opt-out log with its own retention (CRA Annex I once monetised) | planned |
| L6 | Business model | A paid tier silently makes the publisher a CRA manufacturer | Decision gate in lab 003: SBOM, vulnerability policy, reporting and support duties planned before any paid launch | planned |

### Hosts that embed June

| ID | Where | What could go wrong | Candidate lock or checkpoint | Status |
| --- | --- | --- | --- | --- |
| H1 | Specialist hosts (Confustudio, Ludwig) | A host skips a lock June relies on or a stale target is edited | June runs the loop, hosts own command scope and writes. Replay session mismatch, stale revision, approval and AI-off behavior against each existing writer | approval park, stale revision, one re-inspection, refusals and a reopened session replayed through the driver against both writers; an adapter binds an approval to the host session and revision; daemon decisions and restart after host commit tested with a fake host (X2); the real adapters and AI-off conformance planned |

## First sandbox targets

Each runs in `cargo test` with fakes; a real connector must pass its own.

1. An injected email asks June to forward the inbox (T3, K3, O1): passes,
   with a model that obeys the mail (`server/outside.rs`).
2. An idle day with nothing new (P1): the cost must be zero model calls.
   Passes for a week (`server/routines.rs`).
3. A stranger messages the Telegram bot (P4): waits for the bot.
4. A routine with a budget meets a paid tool (O2, M3): passes, nothing is
   paid while the person is away (`server/outside.rs`).
