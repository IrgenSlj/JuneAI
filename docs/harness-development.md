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
| Composition | `june-harness` loads node data, selects instructions and tool schemas, compiles a run spec, and reduces task state. Reuse the canonical encoder in `june-core` and tool types in `june-agent` when needed. |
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

The current planner switches to deferred loading at ten tools even when
the selected model profile allows more. Treat that boundary as an
experiment variable. Compare tool choice, missed action, context size
and extra lookup rounds before setting a production default.

The compiler takes borrowed node sources, an explicit selection, the host
tool descriptors and a scope. Return an owned `RunSpec` and typed compile
errors with the source node and offending field. Use keyed collections for
lookup, a stable ordered vector for rendered sections, and the existing
`june_agent::Config` at the handoff. Keep `PromptId` for instruction and
tool bytes. Record grants and the selected node versions separately so
an identical prompt can still be audited under a different grant. Start
with a single system string that the existing codecs accept. Add sharing
of buffers or incremental request assembly when allocation measurements
justify it.

| Compiler vector | Required result |
| --- | --- |
| Reverse input file order | Same prompt bytes, schema order and ID |
| Change selection or host revision | Same compiled prefix and new dynamic observation |
| Change an instruction or schema description | New prompt ID on the next compilation |
| Request a tool outside the host grant | Tool absent; a required tool makes compilation fail with its node ID |
| Unknown required node or version, conflicting singleton, cycle | Typed error before the loop starts |

Example fixture compositions:

| Task | June mode and procedure | Evidence |
| --- | --- | --- |
| Morning brief | Daily planning and the morning-brief skill | Correct synthetic events, with a quiet-input case that makes zero model calls. |
| Checked drawing | Project assistant and a drafting skill | Scoped 3,000 mm line preview, approved revision, exact length on reopen and one-step undo. |
| Tempo preview | Project assistant and an audio producer skill | Scoped dry diff on the observed song and base revision. Only a host approval reaches the existing edit path. |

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
- Record the dispatch before the effect. On recovery reconcile an
  ambiguous effect by a stable request ID where the host can prove the
  outcome. A repeat with the same ID but different command or target is a
  conflict. Else record the unknown outcome, inspect current state, and
  stop before repeating a mutation. Durable deduplication belongs beside
  the owner of the mutation. An in-memory driver proves order and state
  transitions. Crash durability needs a separate fault test.
  [Idempotent requests and late arrivals](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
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
| June | Define the small versioned node manifest and run-spec compiler for one brief and one specialist. Add an in-memory E3 driver for a synthetic June routine with an injected clock. | Deterministic plan ID under different file enumeration, scoped tools, failed append stops dispatch, one quiet case with zero model calls. |
| Ludwig | Build on the scoped, bounded 2D port at `3f92e99`. Feed the checked line through the E3 driver. | Sheet switch and stale revision cases, dry preview, host approval, reopened length and one-step undo. |
| Confustudio | Compose a tempo inspection and preview over `confu-control` in the lab. Use the existing test project and dispatcher. | Preview is dry. A stale base or changed session invalidates approval; an approved edit and undo use existing control commands. |

First agree on fixture outcomes, then implement the independent host
adapters and June compiler. Join the three via the lab workspace. Extend
to approval recovery or a live model comparison once all three replay
offline. The close of the session is a reproducible three-repo replay
with exact outcomes and one recorded failure or measurement driving
the next experiment.
