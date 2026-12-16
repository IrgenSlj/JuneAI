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
| Effects | E3's `june-runtime` owns the run driver, append-before-dispatch, cancellation, budgets at the effect boundary and egress receipts. Start with a generic driver over test ports. Add shared async infrastructure as a real adapter needs it. |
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

## Scope by phase

| Decision | Work |
| --- | --- |
| **Essential for a tool-using harness** | Normalise model events, distinguish complete calls from streamed text, validate typed arguments, pair each call with one result, and bound model rounds, context, output and execution time. Support cancellation and distinguish answered, interrupted, refused, failed and budget outcomes. Assemble stable instructions, applicable tools and ordered history. |
| **Essential for June’s first effectful runtime** | Use an explicit node selection, the scoped tool selector, and existing host writers and approvals. Persist intent before dispatch and results before claiming completion. Route requests through the receipt gate, preserve provenance, recover unknown outcomes and show one reconnectable timeline. Use one daemon, one journal writer per conversation, existing Cargo CI and content-free local diagnostics. |
| **After the first durable path** | E4 wires foreground compaction, provider cache measurements, one named MCP integration and the tool scripting VM. Start with fixed tool exposure. Evaluate deferred discovery, navigation and child runs against a measured use case. Other ideas stay in the local lab backlog. |

## Compile a small prompt for the task

Use `SKILL.md` for concise procedures and `node.json` for versioned IDs,
dependencies, selectors, tool requests, and check references. Start with
explicit selectors and direct dependencies. A versioned node has one
purpose. June's interaction mode governs how she works with the person.
The host skill supplies domain procedure. A deliverable or phase profile
supplies what evidence counts as done. Keep the matrix in task fixtures
and data as actual combinations appear.

1. Select the June mode, host, optional role and requested deliverable at
   the start of the run. Resolve stable node IDs, use deterministic order
   for ties, and reject missing dependencies, cycles, duplicate IDs and
   conflicting exclusive fields.
2. Assemble identity and invariant rules, the applicable June mode, the
   host skill, and the task's finish criteria. Emit one ordered list of
   schema-validated tool definitions from the live registry. A skill
   requests tools. Authority comes from the intersection of explicitly
   granted scope, task restrictions and installed host capabilities.
3. Use canonical JSON to identify the ordered compiled instructions and
   advertised schemas. Record their `PromptId`, node versions and model
   profile with the run. Keep the chosen plan immutable during a run.
   The provider adapter controls cache eligibility; verify cache use from
   provider measurements. Current time, selection, revision, evidence and
   retrieved documents go in the dynamic context with provenance.
4. Load longer skill resources on demand within a byte or token budget.
   Begin with a fixed set of tools for the fixture. Add retrieval or
   model-specific loading when an eval demonstrates a benefit. Structured
   errors and terminal predicates belong in Rust or the host's checker.
   [Agent Skills specification](https://agentskills.io/specification#progressive-disclosure) · [SkillsBench paper](https://arxiv.org/abs/2602.12670)

The first compiler takes borrowed node sources, an explicit selection,
the host registry and two sets of canonical tool names. One set contains
the user’s grants and the other the task’s allowed tools. The implemented
[`scope::select_tools`](../crates/june-harness/src/scope.rs) returns ordered
`ToolDef`s for `june_agent::Config`. A selected tool still needs a live
grant, matching target and host validation at dispatch. The separate
loading planner’s ten-tool threshold remains an experiment variable.

A node is a directory with `SKILL.md` and `node.json`. The manifest is
closed (unknown fields fail) and carries `schema: 1`, a kind (core,
domain, specialist, skill, procedure, task), parents, uses, rules, tools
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
the steps and the check names. Record the model, grant and fixture
separately for replay and auditing. A revision or selection of the host's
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
| `Park` | The `Parked` record is committed. Show the preview to the person, through the host or June, and deliver the decision as `Decided`; reopened while parked, the task ends `awaiting` with the same preview. |
| `Commit` | The approval is committed. The host applies the preview only at its revision and answers `Committed`: done, stale with the current revision, or refused with its code. A local host action needs no egress receipt. |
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
Retain entry and parent IDs in the format so branch navigation can come
later. Use committed sequences for SSE upserts. A client with a stale
cursor can rebuild from a snapshot. Revisit lease heartbeats when a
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
is a conflict. For the first real provider call, test receipt-before-send
and failed-receipt suppression for inference, model discovery and local
readiness. Keep append failures, host refusals and provider errors
distinguishable to the client.

## Capability wiring

The [synthetic capability replay](../crates/june-harness/tests/capability_replay.rs)
joins the pure pieces. Drive it next through the E3 executor. Each mechanism
keeps its existing owner. The harness produces a plan or intent, the kernel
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
The first transport should be one explicitly configured stdio fixture
through `Env`, with no install step and no direct network access from the
child. Add Streamable HTTP when a named integration needs it and its auth
and egress paths are tested. Legacy handshake and interactive request
handling can follow interoperability evidence.

## Persistence and adaptation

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
  evidence references. Both use the same execution engine. Children
  cannot widen access. A tool result or model-written suggestion can
  propose a skill change for the lab; installing it is a separate action.

## Lab to engineering

Each numbered experiment starts with one question and the smallest
replayable case. Keep attempted prompt variants, transcripts, raw
measurements, and real data in the ignored lab. Independently author the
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

## First development session

The order of slices is in [PLAN.md](../PLAN.md#next-in-order). The two
specialist replays (X1b) run on exports of committed revisions, never on
the sibling working trees:

| Checkout | First change | Proof |
| --- | --- | --- |
| Ludwig | Feed the checked line from the scoped, bounded 2D port through the E3 driver. | Sheet switch and stale revision cases, dry preview, host approval, reopened length and one-step undo. |
| Confustudio | Compose a tempo inspection and preview over `confu-control` in the lab. Use the existing test project and dispatcher. | Preview is dry. A stale base or changed session invalidates approval; an approved edit and undo use existing control commands. |

A host adapter maps the host's preview to `Proposed`, its revision check
to `Commit::Stale` and its other refusals to `Commit::Refused`. It binds
an approval to the host session as well as the revision: a host that
reopens a document can restart at the same revision number.

Pin with `lab/scripts/ludwig-harness-probe/pin.sh`, then replay with
`cargo test --offline --locked --manifest-path lab/scripts/ludwig-harness-probe/Cargo.toml`.
Record the three repo revisions and exact outcomes in the lab. Run the
full gate before committing. Add a live comparison after the file-backed
and egress tests pass.
