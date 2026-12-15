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

Use a closed manifest with a schema version, node ID and revision, node
kind, explicit dependencies by ID and revision, required and optional
tool names, and named check references. Supply selected roots in code for
the fixture. Reuse the existing front-matter parser for `SKILL.md`. Resolve
dependencies first and break independent ties by node ID. Reject malformed
or incompatible versions, missing nodes, cycles, duplicate IDs and multiple
nodes for a singleton slot. Defer selectors in the manifest and resource
discovery until a fixture needs them.

Return an owned `RunSpec` with `june_agent::Config`, `PromptId`, selected
node revisions and check references. Use one system string and call
[`PromptId::from_config`](../crates/june-harness/src/prompt.rs) to hash it
with the ordered wire tool specs. Record the model, grant and fixture separately
for replay and auditing. A revision or selection of the host’s live target
belongs with dynamic evidence. Changing the compiled node selection can
change the prompt ID. Provider-side cache use still needs measurement.

| Compiler vector | Required result |
| --- | --- |
| Reverse input file order | Same prompt bytes, schema order and ID |
| Change active host target or host revision | Same compiled prefix and new dynamic observation |
| Change an instruction or schema description | New prompt ID on the next compilation |
| Request a tool outside the host grant | Tool absent; a required tool makes compilation fail with its node ID |
| Unknown required node or version, conflicting singleton, cycle | Typed error before the loop starts |

Example fixture compositions:

| Task | June mode and procedure | Evidence |
| --- | --- | --- |
| Morning brief | Daily planning and the morning-brief skill | A fixed clock and two mock events returned out of order. Require the scripted brief to cite both IDs in chronological order and compare them against the calendar result. For an empty calendar, the pre-check yields a silent task outcome before a model request. |
| Checked drawing | Project assistant and a drafting skill | Scoped 3,000 mm line preview, approved revision, exact length on reopen and one-step undo. |
| Tempo preview | Project assistant and an audio producer skill | Scoped dry diff on the observed song and base revision. Only a host approval reaches the existing edit path. |

## First effect driver

Create `crates/june-runtime` for the common driver and a memory-store test.
Start with a single run and a reusable `Vec<Effect>`. The first entry point
can take one `Input` and execute that step’s effects through a fake host.
Queue model and tool completions as subsequent inputs. Reuse `Run::new`,
`Run::step`, `Entry`, `Effect` and `FauxProvider` to keep the state machine
in one place. Add async ports when the first real adapter needs them.

| Effect or transition | Driver obligation |
| --- | --- |
| `Append` | Call the journal first. A failed append ends the driving attempt. Discard the advanced in-memory run and recover from the last committed entries with `june_agent::resume`. |
| `CallModel` | Apply fixture limits and pass the request to the fake. On the real path, obtain a receipt for each attempt before invoking the network adapter. Deliver one terminal `ModelDone`, including after cancellation. |
| `RunTools` | Require the dispatch entry to be committed. Check the current grant and host target. A refused call yields one typed adapter result. A successful call reaches the owning host. Complete each started call once. |
| `CancelModel` and `CancelTools` | Signal cancellation and retain completed results during the host’s bounded grace window. Drive `GraceOver` if the tool batch is still outstanding. Scope, approval and cancellation are rechecked before a write commits. |
| `Done` | The terminal entry is already committed. Publish the outcome and carry forward pending input. The task check can leave the task open while the run ends. |

Inject the first failure at `Entry::Dispatched`, after a scripted model
requests a tool. Reload the committed prefix and assert a `NotRun`
result, an `Interrupted` run and zero host executions. Test an initial
append failure separately to show zero model calls. Repeat with the same
fixture and a good store to show an actual read and a verified terminal
result.

## First durable cut

Use one writable daemon and an in-process owner per conversation. Start
with one active run, a bounded inbox and an append-only linear journal.
Retain entry and parent IDs in the format so branch navigation can come
later. Use committed sequences for SSE upserts. A client with a stale
cursor can rebuild from a snapshot. Revisit lease heartbeats when a
durable scheduler creates another claimant for queued work.

Keep storage records for the run and its model attempts, task checkpoint,
dispatch request ID, result, and committed item sequence. A draft can be
shown as provisional before sync. Before publishing `saved`, commit the
result and item state. Preserve existing readable Markdown and receipt
verification, and keep payloads deletable under the E3 v2 design. Rebuild
the client timeline from committed journal data. Keep SQLite derived.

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
| Foreground compaction | Reserve instructions, pinned rules, task state and output before computing history headroom. Pass estimated entry costs and live evidence IDs to `compaction::plan`. Use the selected prefix and earlier summary for one bounded model request through egress. Keep the recent suffix unchanged. Record the generated summary with its host-owned source references and prompt identity. | A running tool batch never becomes a cut. Both the summary request and resulting context fit their budgets. A second compaction carries the first summary’s sources. Deleted or inadmissible evidence invalidates reuse. Pinned rules and pending approvals come from the checkpoint. |
| MCP | Bind a configured server ID to its runtime transport. Begin with modern JSON-RPC `tools/list` and `tools/call` and the synthetic agenda server. Bound response bytes, pagination, time and the number of registered tools. Review and pin aliases, schema and effects before offering a tool. Attach external provenance and route any network request through egress. | Repeated cursors, mismatched response IDs, changed schemas and revoked grants cause typed failures. Unsupported input requests reach the caller as requests for input, with no automatic follow-up. The fake sees zero calls on append or receipt failure. |
| Tool scripting VM | Start a `script::Vm` with the compiled tool definitions and instruction and call limits deducted from its parent budget. Each yielded call goes through the normal dispatcher. Return only the bounded projection and store the tool results and provenance with the run. | A branch/loop fixture produces the same verified result as direct calls. Exhausted fuel, a denied alias, a stale resume ID and an oversized result stop safely. Each subcall still has its own effect, approval and receipt where applicable. |
| Cache basics | Record `PromptId`; use `Request::extends_prefix` within the same route, account and options as a diagnostic. Check actual provider-visible request stability with recorded fixtures. Capture SSE and saved usage counters and compare warm and cold first-token latency. | Changed system text, schemas or compacted history cannot be counted as an unchanged logical prefix. A provider-reported zero stays distinct from a missing metric. Account for cache reads, writes and summary calls per verified result. |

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
  remaining budget and the reason it is waiting. Start with a pure reducer
  and one parked checkpoint that can be reopened in a fixture. Use a
  closed enum for task states and events. Keep typed variant data for
  approval, stale scope and completion. Park after recording results for
  the current tool batch. Resume by creating a fresh run against the
  saved checkpoint and current host grants. A run can finish with
  `Answered` while the task stays open. Mark the task complete when its
  required host or runtime checks pass.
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

| Checkout | First change | Proof |
| --- | --- | --- |
| June | Finish manifest and run-spec compiler, then add the in-memory E3 driver for the morning brief with an injected clock. Save the first task checkpoint if the initial replay is green. | Deterministic prompt ID under different file enumeration, scoped tools, failed append stops dispatch, one quiet case with zero model calls. |
| Ludwig | Build on the scoped, bounded 2D port at `3f92e99`. Feed the checked line through the E3 driver. | Sheet switch and stale revision cases, dry preview, host approval, reopened length and one-step undo. |
| Confustudio | Compose a tempo inspection and preview over `confu-control` in the lab. Use the existing test project and dispatcher. | Preview is dry. A stale base or changed session invalidates approval; an approved edit and undo use existing control commands. |

1. Run `cargo test -p june-harness --locked`. Add the manifest parser and the
   compiler vectors beside the scoped-tool tests.
2. Run the quiet and nonquiet June fixtures through `cargo test -p june-runtime --locked`
   once E3 exists. Record the first output and dispatch failure. This is the
   minimum useful stopping point tonight.
3. Use the existing ignored integration workspace for the two native previews.
   The replay command is `cargo test --offline --locked --manifest-path lab/scripts/ludwig-harness-probe/Cargo.toml`.
   Once both pass through the new driver, park one approval and re-inspect a stale
   target once. Record the three repo revisions and exact outcomes.

The next step after that is the first durable cut and the capability wiring
above. Run the full gate before committing. Add a live comparison after
the file-backed and egress tests pass.
