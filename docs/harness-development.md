# Harness development across June, Ludwig and Confustudio

June owns the user conversation, routing, execution budget and run history.
Ludwig owns its 2D and 3D commands, document and geometry. Confustudio owns
its project, musical commands and audio engine. The specialist harness for
each host is its command adapter, skills and task fixtures. June runs those
skills through the same engine it uses for its own tasks.

## Code ownership and reuse

| Layer | Owner and contract |
| --- | --- |
| Provider | `june-llm` owns request encoding, streamed events, usage normalization and the faux provider. |
| Execution | `june-agent` owns `Run::step`, transcripts, argument validation and ordering of effects. The run takes a selected tool set. |
| Composition | `june-harness` accepts node bytes from the host, selects instructions and tool schemas, compiles a run spec, and reduces task state. Reuse the canonical encoder in `june-core` and tool types in `june-agent`. |
| Effects | `june-runtime` owns the driver, durable dispatch, cancellation, effect budgets and receipt gate. Share async infrastructure when an adapter needs it. |
| Product | `june-daemon` supplies identity, settings, vault, product skills and routing. `june-protocol` is the June client contract. |
| Host tools | Ludwig's document port and Confustudio's control dispatcher own their commands, bounds, permissions, state changes and undo. Use their existing typed handlers. Translate results and refusals at the adapter. |

Use the ignored integration workspace for sibling path dependencies and a
local lockfile. Record each checkout revision and whether it is dirty;
CI for each repo stays independently runnable. The adapter may call the
host's existing Rust port or a local test endpoint for the same commands.
Extract a shared adapter contract only after both consumers agree on its
semantics. The first shared code is June's existing loop, codecs and driver.
Ludwig's current model-stream scaffold is a candidate for consolidation once
the native fixture passes through June's types. Cargo features are additive.
Verify native and Wasm dependency trees separately before adding an optional
edge to a product workspace. [Cargo dependency sources](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html) · [Cargo feature unification](https://doc.rust-lang.org/cargo/reference/features.html)

Use typed IDs for a run, call, and task inside June. A host keeps its own
typed session ID, revision, target references and proposal or preview
semantics. At the tool boundary compile closed schemas once and decode into
host commands. Keep host failures typed until the adapter supplies brief
model-facing messages. Use a single writer and bounded queues at native
boundaries. For Confustudio, place the adapter above the control dispatcher.
The audio callback keeps its existing real-time contract. For Ludwig, a
scope includes the sheet or view and units because focus can change on the
same document revision. [Tokio bounded channels and shutdown](https://docs.rs/tokio/latest/tokio/sync/mpsc/index.html)

## Starting a task

Both HTTP adapters use [shared preparation](../crates/june-daemon/src/tasks/prepare.rs)
and [one owner](../crates/june-daemon/src/owner.rs). One
[catalog](../crates/june-daemon/src/catalog.rs) gives the compiler its
tools and checks and each task its router. The CLI's catalog is empty;
[server tests](../crates/june-daemon/tests/daemon/server/catalog.rs) supply a
synthetic agenda and routines. The [plan](../PLAN.md#next-in-order) tracks each change.

1. Translate chat, an approved routine or a specialist request into a
   typed intent. The daemon identifies the caller and binds the vault,
   conversation, target and requested profile. A transport may request
   continuation. It cannot provide its own grants or checks.
2. Resolve reviewed nodes, model facts and current permissions. Maintain
   one catalog of tool definitions, handler factories and named checks.
   Derive the compiler view and the scoped runtime router from it.
   Reject duplicate names and missing handlers. Instantiate adapters on
   demand. A test catalog may supply a synthetic agenda. Keep a new
   vault's empty tool allowlist and preserve existing user edits.
3. Compile the selected procedure. Hold the conversation owner while
   resolving history and starting work. Bind the preview and execution
   to the same plan, eligible evidence, destination and limits. If a
   material input changes, refresh the preview and any affected consent.
4. Give the owner the task and its ports. It drives the existing reducer
   and records outcomes. Report typed failures through the requesting
   adapter. A disconnected observer can reconnect. Only an explicit
   interrupt or owner shutdown requests cancellation on its behalf.

The same morning brief is the first acceptance case. A manual request
and a routine use the same agenda read, evidence and checks. With no
events the task ends silent and the client may show an empty calendar
without inference. With events, cite their IDs in order. A read cannot
prove attendance, cancellation or rescheduling. Test both a false claim
and an accurate description of a proposed change.

## Agent profiles

The founder approved one assistant with multiple ways of working on
2026-12-18. Begin with typed data in tests. No new node kind or file
format is required for the first two profiles.

| Input | Decides | Supplied by |
| --- | --- | --- |
| Skill | Domain instructions and examples | Reviewed library node |
| Procedure or task | Target, steps, required tools and completion checks | Explicit selection from the library |
| Agent profile | Style, eligible targets, requested sources and stricter limits | Person or approved routine |
| Model profile | Measured window, loading behaviour and supported inference settings | Host model data |
| Grant | Current permission for an operation on specific resources | Host acting for the person |
| Routine | Trigger, active hours, pre-check and budget | Approved schedule or event |

Keep the selected target fixed. A specialist child with no steps has
**zero steps**, even when a parent is a procedure. Pass profile constraints
into compilation separately. Preserve the existing default selection for
clients that omit a profile. Resolve explicit references strictly.

- Intersect allowed tools, effects, resources and destinations with the
  procedure, caller, profile and host grants. Take the smaller budget for
  each unit and the stricter autonomy ceiling. An empty set grants nothing.
  Reject a missing required tool before inference. Keep every mandatory
  step, check and outbox decision. Never accept executable code in a profile.
- Check the actual resource. A calendar grant scoped to a course calendar
  excludes a personal calendar even if both use the same tool. Bind the
  resource at the adapter and recheck it at dispatch, including subcalls.
- Resolve model settings within the permitted destination and budget.
  Decline unsupported combinations. Keep unknown prices distinct from
  free local use. Reserve output space before fitting input. Check every
  send, including summaries. Never escalate silently to a paid or remote
  route.
- Freeze the result for this task. A withdrawn grant takes effect before
  the next effect. Additional access needs a new compilation. Presentation
  settings may change verbosity and layout without altering permissions.

Fixture pair for P2: daily planning can read both authorised calendars,
study can read only the course calendar and has a lower turn ceiling.
Both run the same brief. Changing just the style keeps the same access.
The [profile](../crates/june-harness/src/profile.rs) is typed data that
`compile` meets after the target, and the run carries the narrowed sources
for its tool handlers. The daemon's catalog holds the sources the person
authorised and the profiles; a start names a profile by id, and each tool
handler is made with the task's sources. The task's scope record names the
profile, so a task continues only exchanges of its own profile.
If editable files become useful, start with closed versioned JSON using
stable node and resource references. Keep credentials and grants outside it.

## Continuation and recovery

Separate three questions before selecting context for a model request.

| Question | Evidence |
| --- | --- |
| What did the model see as stable instructions? | `PromptId` covers system text and ordered tool schemas. Compute it after filtering. Cache reuse depends on codec options and measured provider usage. |
| What governed this execution? | Persist the target and node revisions, profile and policy revisions, model, route, settings and limits with the task. Use opaque identifiers and canonical JSON for digests. |
| May this request reuse earlier evidence? | Check the current caller, profile, target, resource permissions, source revisions, tool compatibility and destination including account. A digest or a shared thread alone grants nothing. |

Journal [history](../crates/june-harness/src/task/history.rs) currently
selects by target. P1e2 adds the Markdown opening text for local chat,
including a copied branch prefix. The prefix carries user and assistant
text only. Branch item references before the branch point belong to the
parent. For C1 and C2, commit the scope decision before dispatch.
Filter **before** compaction, retrieval and request construction. Start with
matching scopes. A style-only revision can preserve access. When the scope
changes, start fresh and explain it. Explicitly selected evidence can cross
a boundary only after a new permission check.

- Reopen a thread containing A, B and then A again. The last A may use
  compatible A exchanges. No B text, tool output, memory, opaque reasoning
  or derived summary may appear. Preserve complete call and result groups.
  A summary inherits every source restriction. Recheck on revocation.
- Reconcile visible turns by their Markdown item links. Preserve corrections
  and suppress stale journal text and derived summaries. Distinguish an
  intentional removal from a crash before projection, for example with a
  durable record of the last successful projection. If ambiguous, preserve
  the user's file and withhold the disputed text. Recover execution from
  the journal without repeating effects.
- Preserve compatible default continuation for older threads. Missing scope
  cannot establish access for a custom profile or a different destination.
  If the original destination cannot be established, require explicit
  selection before sending old material. Keep old records readable.
- The [journal codec](../crates/june-runtime/src/record.rs) ignores unknown
  optional fields, but never in a scope record. Exercise a downgrade,
  restart and erasure with pinned fixtures. Client protocol versions are
  independent.

### Scope records

A task whose route leaves the device appends a `scope` record right after
`started`, in the same group commit and before any effect. The record holds
the route and the saved key's id. Each saved key gets a new random id,
kept beside it in the secrets store, so a replaced key, even the same one
entered again, is a new account. Nothing in the id comes from the key. A
task without the record stayed on the device under the default profile,
which every older journal matches. The founder adopted four rules from the
research (2026-12-21):

1. A summary's restriction joins those of everything in the model's context
   when it wrote the summary, not only the sources it names: for readers,
   the intersection of allowed scopes
   ([Fides](https://arxiv.org/abs/2505.23643),
   [CaMeL](https://arxiv.org/abs/2503.18813), the
   [decentralized label model](https://www.cs.cornell.edu/andru/papers/iflow-tosem.pdf)).
2. Revoking or erasing a source marks every summary built from it stale, to
   recompute or drop. This is our inference from lineage tracking (CaMeL,
   [PROV-DM](https://www.w3.org/TR/2013/REC-prov-dm-20130430/)), not prior art.
3. Older readers refuse through a named mandatory feature, not one global
   version bump: git stops on an unknown `extensions.*` key
   ([repository layout](https://git-scm.com/docs/gitrepository-layout)), ext4
   on an unknown incompatible feature
   ([superblock](https://docs.kernel.org/6.17/filesystems/ext4/super.html)),
   SQLite on an unknown read version
   ([file format](https://www.sqlite.org/fileformat2.html), offsets 18-19).
   Here the feature is the record type: a build before scopes decodes every
   line on open, so it refuses the whole conversation before reading any.
4. A missing scope reads as the most restrictive the reader can establish,
   never as open: on the device, default profile. This build refuses a scope
   field it does not know, so a scope never reads wider than written.

A key saved by a build before scopes, over one saved after, keeps the old id:
that build does not know the id is there.

C2 selects by scope in
[transcript](../crates/june-daemon/src/transcript.rs): an exchange is reused
only when its scope equals the task's, and a remote task with no settled
key reuses none. The count left out reaches the start's answer, both labels
and the console. The thread's front matter keeps `projected`, the number of
journal records its turns were written from. A linked turn missing at or
below it was removed, so its exchange is withheld and never re-saved; one
above it was lost in a crash and is recovered. Compaction is not wired yet:
when it is, it runs on the selected history only.

## Compile a small prompt for the task

Compile the stable body and ordered schemas once. Add time, active host
selection, revision and retrieved observations as dynamic data with
provenance. Bound resources before loading. Use a fixed scoped tool set
until a measured comparison justifies discovery. The separate tool loading
planner's threshold is an experiment variable.
[Agent Skills specification](https://agentskills.io/specification#progressive-disclosure) · [SkillsBench paper](https://arxiv.org/abs/2602.12670)

A node is a directory with `SKILL.md` and `node.json`. The manifest is
closed (unknown fields fail) and carries `schema: 1`, a kind (core,
domain, procedure, task), parents, uses, rules, tools
(allow and deny), caveats (effects, data classes, autonomy, egress), a
budget (turns, tokens, money, wall time), defaults, data steps and named
tests. The front-matter name is the node ID; a hash of both files is its
revision. There is one core node.

[`node::compile`](../crates/june-harness/src/node/compile.rs) merges
the target's ancestors, parents first, ties by node ID. Each node merges
after its own parents:

- Caveats, allowed tools and budget merge by meet, so a child only
  narrows. A value a child asks for that the meet drops is a lint; a
  non-empty request that meets to nothing is an error. Denied tools are
  the union.
- Defaults come from the nearest node; two parents disagreeing is an
  error unless the child sets the value.
- Rules and tests are the union by ID. A child replaces a rule of its own
  ancestors only with an explicit `overrides`, and only once.
- `uses` names other nodes; they must exist and form no cycle. They add
  nothing to the prompt until a skill-loading tool exists.
- Steps come from the target. A tool a step names is required; other
  allowed tools are optional. A tool whose declared effects exceed the
  merged effects is never offered. Every step variable must come from
  defaults, the host's declared variables or an earlier step's binding,
  and a binding cannot reuse a default's or host variable's name. Every
  test name must exist in the host's check registry, so a typo cannot
  disable completion.

`compile` returns an owned `RunSpec`: the agent `Config` with one system
string (each node's body and rules in merge order) and the selected tools,
its `PromptId`, the node revisions, merged caveats, budget and defaults,
the steps and the check names. Keep [execution and context records](#continuation-and-recovery)
separate from the prompt ID. A revision or selection of the host's
live target belongs with dynamic evidence.

[`task::Task`](../crates/june-harness/src/task/mod.rs) runs one `RunSpec`
without I/O. The host starts it with its variables and the person's
message. Data steps run first. Each step fills its arguments from earlier
bindings, host variables and defaults (a lone placeholder keeps its JSON
type), checks them against the tool schema and records the batch before
dispatch. `for_each` runs read-only calls as one batch and other calls
one at a time, and binds the results in item order. A missing value, a
`for_each` over a non-array, an invalid argument or a failed call leaves
the task open before the next call. If the model step's `when` binding
is not an array with items, the task ends `silent` with no model call.
Otherwise the step runs the agent loop on the message and its input
bindings, each as JSON in a tag of its own name; with neither, the task
stays open. The task is complete only when every named check passes;
the host returns the results in one input, so one sync covers them. A
run that ends without an answer, or a failed check, leaves the task
open. `task::resume` closes an unfinished task as
interrupted, as the loop's `resume` does.

| Compiler vector | Required result |
| --- | --- |
| Reverse input file order | Same prompt bytes, schema order and ID |
| Change active host target or host revision | Same compiled prefix and new dynamic observation |
| Change an instruction or schema description | New prompt ID on the next compilation |
| Request a tool outside the host grant | Tool absent; a required tool makes compilation fail with its node ID |
| Unknown node, second core node, cycle, unknown check or variable | Typed error before the loop starts |
| A child widens autonomy or tools | Meet keeps the parent's value; lint names the node and field |

Example fixture compositions:

| Task | June mode and procedure | Evidence |
| --- | --- | --- |
| Morning brief | Daily planning and the morning-brief skill | A fixed clock and two mock events returned out of order. Require the scripted brief to cite both IDs in chronological order and compare them against the calendar result. For an empty calendar, the pre-check yields a silent task outcome before a model request. |
| Checked drawing | Project assistant and a drafting skill | Scoped 3,000 mm line preview, approved revision, exact length on reopen and one-step undo. |
| Tempo preview | Project assistant and an audio producer skill | Scoped dry diff on the observed song and base revision. Only a host approval reaches the existing edit path. |

## First effect driver

[`june_runtime::Driver`](../crates/june-runtime/src/driver.rs) is the
one synchronous driver that the tests and the daemon owner share.
It owns the task and its run and calls the `Journal` port itself; model,
tool and check work leaves as commands, and completions come back as
inputs. Time is an input too: the driver reports its next deadline (the
grace window) and the owner wakes it then. A blocking commit runs on a thread
that may block, never on an async worker. Reuse `Run::step`, `Entry`,
`Effect` and `FauxProvider`, so the loop stays in one place.

Group commit: the driver writes consecutive `Append` records and syncs
once before it releases the next command, and commits the appends that
end a step before it returns. That keeps "committed before dispatched"
and turns six syncs of a one-tool run into four. A journal
error poisons the driver: it never retries a sync, stops, and recovery
reopens the journal and resumes from the committed records
([research](https://www.usenix.org/conference/atc20/presentation/rebello)).
Failures reach the client on three channels: persistence (journal or
receipt), a typed host refusal as a tool result, and a provider failure
as the model's outcome.

| Effect or transition | Driver obligation |
| --- | --- |
| `Append` | Call the journal first. A failed commit poisons the driver. Discard the advanced in-memory task and recover from the committed records with `task::resume`. |
| `CallModel` and `Summarise` | Apply fixture limits and pass the request to the fake. On the real path, obtain a receipt for each attempt before invoking the network adapter. Deliver one terminal `ModelDone`, including after cancellation. Show clients no text from a `Summarise` reply. |
| `RunTools` | Require the dispatch entry to be committed. Check the current grant and host target. A refused call yields one typed adapter result. A successful call reaches the owning host. Complete each started call once. |
| `CancelModel` and `CancelTools` | Signal cancellation and retain completed results during the host’s bounded grace window. Drive `GraceOver` if the tool batch is still outstanding. Scope, approval and cancellation are rechecked before a write commits. |
| `Park` | The `Parked` record is committed. Show the preview to the person, through the host or June, and deliver the decision as `Decided`; reopened while parked, the task ends `awaiting` with the same preview, and `Task::reopen` carries it on from the journal, first naming the preview in a `Reopened` record. |
| `Commit` | The approval is committed. The host applies the preview only at its revision and answers `Committed`: done, stale with the current revision, or refused with its code. A local host action needs no egress receipt. Reopened before the answer is recorded, the task ends `unsettled`: ask the host what became of the request before anything else. |
| `Done` | The terminal entry is already committed. Publish the outcome and carry forward pending input. The task check can leave the task open while the run ends. |

The driver tests inject a failure at the commit that holds a
`Dispatched` record, both for a data step and for a model's tool call.
The host runs nothing, and the committed prefix resumes `interrupted`.
A result or reply that shared the failed group is lost with it, so
resume closes that call as interrupted too. An initial commit failure
makes zero model calls. With a good store the morning brief completes
in five syncs, and an empty calendar in three with no model call. Over
the journal file ([`Disk`](../crates/june-runtime/src/disk.rs)) the brief
reads back record for record, and a journal reopened after the
calendar's `Dispatched` resumes `interrupted` without running the call.

## First durable cut

Use one writable daemon and an in-process owner per conversation. Start
with one active run, a bounded inbox and an append-only linear journal.
Keep existing IDs stable for future branch navigation. Use committed
sequences for SSE upserts. A client can replay committed events after its
last sequence. Revisit lease heartbeats when a
durable scheduler creates another claimant for queued work.

Keep storage records for the run and its model attempts, task
checkpoint, dispatch request ID, result, and committed item sequence. A
draft can be shown as provisional before sync. Before publishing
`saved`, commit the result and item state. Preserve existing readable
Markdown, which the owner extends after each task (P1d), and receipt
verification, and keep payloads deletable under the E3 v2 design.
Rebuild the client timeline from committed journal data. Keep SQLite
derived.

Prove restart at two boundaries with a real file-backed store and fakes.
After the dispatch record but before execution, reopening leaves the turn
interrupted without executing the call. After a host write but before the
outcome record, reconcile with the host using the same stable request ID
or mark the outcome unknown. A duplicate request ID with different content
is a conflict. A failed receipt suppresses the request, for model discovery
and local readiness as for inference. Keep append failures, host refusals and
provider errors distinguishable to the client. The daemon's
[fault helpers](../crates/june-daemon/tests/daemon/faults.rs) break the receipt
log, kill a process at a named point and record what reaches an endpoint.

## Capability wiring

The [synthetic capability replay](../crates/june-harness/tests/harness/capability_replay.rs)
joins the pure pieces. The driver now exercises these capabilities in
tests. Connect them to the daemon through [task preparation](#starting-a-task). The harness produces a plan or intent, the kernel
persists and authorises dispatch, and providers and specialist hosts perform
effects. Start with read-only agenda data and a fake receiver.

| Capability | Wire through the driver | Acceptance |
| --- | --- | --- |
| Foreground compaction | Reserve instructions, pinned rules, task state and output before computing history headroom. Pass estimated entry costs and live evidence IDs to `compaction::plan`. Use the selected prefix and earlier summary for one bounded model request through egress. Keep the recent suffix unchanged. Record the generated summary with its host-owned source references and prompt identity. Within a run the loop already clears old result bodies, then summarises its oldest completed replies with their call ids as sources (E4d); this row covers cuts between runs. | A running tool batch never becomes a cut. Both the summary request and resulting context fit their budgets. A second compaction carries the first summary’s sources. Deleted or inadmissible evidence invalidates reuse. Pinned rules and pending approvals come from the checkpoint. |
| MCP | Bind a configured server ID to its runtime transport. Begin with modern JSON-RPC `tools/list` and `tools/call` and the synthetic agenda server. Bound response bytes, pagination, time and the number of registered tools. Review and pin aliases, schema and effects before offering a tool. Attach external provenance and route any network request through egress. | Repeated cursors, mismatched response IDs, changed schemas and revoked grants cause typed failures. Unsupported input requests reach the caller as requests for input, with no automatic follow-up. The fake sees zero calls on append or receipt failure. |
| Tool scripting VM | Start a `script::Vm` with the compiled tool definitions and instruction and call limits deducted from its parent budget. Each yielded call goes through the normal dispatcher. Return only the bounded projection and store the tool results and provenance with the run. | A branch/loop fixture produces the same verified result as direct calls. Exhausted fuel, a denied alias, a stale resume ID and an oversized result stop safely. Each subcall still has its own effect, approval and receipt where applicable. |
| Cache basics | Record `PromptId`. The task charges each answered request with its usage and `Request::extends_prefix` against the one before (E4b); the host gives one task one route, account and options. Check actual provider-visible request stability with recorded fixtures. Capture SSE and saved usage counters and compare warm and cold first-token latency. | Changed system text, schemas or compacted history cannot be counted as an unchanged logical prefix. A provider-reported zero stays distinct from a missing metric. Account for cache reads, writes and summary calls per verified result. |

The MCP code covers the message layer of the
[2026-07-28 tool protocol](https://modelcontextprotocol.io/specification/2026-07-28/server/tools).
The stdio fixture uses `Env` and a pinned tool definition. Start a server
June did not write only through `env::Confined`, which gives it no network
and only the folders it names; it exists on macOS alone. Add Streamable HTTP when a named integration needs it and its auth
and egress paths are tested. Legacy handshake and interactive request
handling can follow interoperability evidence.

## Persistence and adaptation

The [daemon owner](../crates/june-daemon/src/owner/outbox.rs) lets go of a
parked task, so every decision carries it on from the journal, restarted or
not. `POST /api/threads/{id}/outbox/{outbox}` with `approved` names the
preview by its record number, which the held item shows, so nobody approves
another one unseen. An approval compiles the node again under the profile
and grants of now; if the tool is no longer offered, nothing is recorded
and the preview still waits. The decision is committed, then the tool's
[`Writer`](../crates/june-runtime/src/writer.rs) applies the change under a
request ID made of the conversation and that record number, then the checks
run. A decision asks no model: a stale target ends the task, and the
person, who is there, may ask again. Later tasks leave a preview waiting, so
the person can ask about it first, and several can wait at once; a
`Reopened` record names the one a decision carries on. In `june chat` they are
`/approve N` and `/decline N`.

When June stops between the decision and the recorded answer, the next
decision asks the writer first. It answered: that answer is recorded. It
never saw the request: the person's word applies. It cannot tell: the task
stays `unsettled` and nothing is applied again. A writer binds an approval
to its host session as well as the revision, and keeps the request ID
beside the change. A model reply or send receipt cannot prove a write.

Something done outside June has no dry run: `Catalog::action` takes its
definition and its writer, and no handler. The held call's arguments are the
proposal, as JSON, and the writer acts on those alone. The request ID serves
as its idempotency key, such as a mail's `Message-ID`.
Only fake writers exist; each real one must pass the same crash tests.
A task that continues the conversation reads what each decision came to,
as data after the turns before it, when it may see the task that made the
preview.

- The run is a short execution unit. A durable task records its goal,
  completed checks, evidence references, approved and pending work,
  remaining budget and the reason it is waiting. The pure reducer is
  `task::Task`, with closed enums for its inputs, records and outcomes.
  A model-step preview parks it with typed variant data for approval,
  stale scope and completion; a parked journal reopens to `awaiting`.
  Park after recording results for the current tool batch: a batch of
  previews stops the run, and a preview beside other calls parks when
  the run ends, since a run stops only when every result asks it to.
  A later preview replaces an earlier one; `Parked` names the call it
  keeps. Resume by creating a fresh run against the saved checkpoint
  and current host grants. A run can finish with `Answered` while the
  task stays open. Mark the task complete when its required host or
  runtime checks pass.
- Durable deduplication belongs beside the owner of the mutation. The
  [first durable cut](#first-durable-cut) defines recovery and its fault
  tests. [Idempotent requests and late arrivals](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
- A recoverable refusal can ask for fresh evidence. Start with one bounded
  re-inspection attempt for stale scope or revision. Progress means a new
  verified check, a new authoritative revision, or a required decision
  resolved. Repeated identical refusals end in a checkpoint or a user
  question. A changed target invalidates pending approval. New runs
  revalidate scope and retain provenance from prior evidence.
- Later compare one scoped child against the same run with a loaded skill.
  The parent reserves part of its budget, gives the child an explicit
  task, bounded tools and read scope, and receives verified artifacts or
  evidence references. Propagate cancellation. Both use the same execution
  engine. Children cannot widen access. A tool result or model-written suggestion can
  propose a skill change for the lab; installing it is a separate action.

## Lab to engineering

Start from a user task and the smallest observation that could change a
decision. Check local research first. For external comparisons, record the
public contract or observable behaviour, source, date and version. Design
a synthetic case using June's own types. Implement it independently in
Rust and compare against today's baseline. Include refusals and failure
cases. Record the decision to adopt, adapt, defer or drop the idea.
Keep prompt variants, transcripts, raw measurements and real data in
the ignored lab. Independently author the
minimal synthetic contract test in the owning repo once the behavior is
accepted. Use the existing faux provider, host fixtures and format
conformance tests. Add a shared test helper only when a second test uses
the same mechanism.

| Test | What decides the result |
| --- | --- |
| Offline contract | Exact final state, refusal code, policy, budget or effect order. Run from `cargo test`. |
| Recovery | Failed append, stale scope, abort before commit, or an unknown outcome after dispatch. Assert that retry is justified by observed state. |
| Live model comparison | Same fixture, model, route, settings and acceptance checker. Compare fixed tools, one skill and later one child. Repeat and report trial counts, prompt and output tokens, cache reads and writes where available, model rounds, wall time and success. |

Define the checker before running a comparison. Keep one task variant
aside from prompt tuning. Capture fixture and prompt IDs, seed and clock
where applicable, model options, code revisions and a failure class.
Report tokens and latency per verified success alongside failures,
refusals and unintended writes. Treat absent usage as unknown. Compare
cold and warm runs separately. A failure is an input to the next lab
question. Try a host or validator fix for wrong effects, a bounded tool
result for missing evidence, and a prompt change for missed procedure.
Keep results and the decision in the lab. Update the owning seam when an
accepted checkpoint becomes engineering work.
[Agent evals and outcome graders](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)

## Specialist replay

Run against exports of committed revisions in the ignored integration
workspace. Record the three revisions and any local changes there. Keep
each host usable with AI off.

| Host | Adapter contract | Replay |
| --- | --- | --- |
| Ludwig | The host owns the bounded 2D command, sheet, frame and units. | Switch sheets, decline a stale preview, approve a fresh one, reopen and check length and one-step undo. |
| Confustudio | Keep the adapter above the control dispatcher. | Preview a tempo change, reject a stale revision or changed session, then exercise the host's edit and undo. |

Map a dry preview to `Proposed`, a revision mismatch to `Commit::Stale`
and other refusals to `Commit::Refused`. Add a document data class before
granting a specialist tool. Run a live comparison after file-backed
recovery and egress tests pass.
