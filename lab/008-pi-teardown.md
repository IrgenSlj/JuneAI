# 008 Pi teardown: what an agent harness is made of

Source: github.com/earendil-works/pi at `a49f8f3` (2026-12-11), MIT. Read for
architecture only, not for coding features. This file is the clean-room
bridge: it describes behaviour in our words. June code is written from this
file and the June specs, never from Pi's source.

## Question

Which parts of a mature open-source harness (loop, context, skills, tools,
compaction, durability) should June adopt, change, or drop for a private
personal agent written in Rust?

## Hypothesis

The loop itself is small (under 1,000 lines). The hard and valuable parts are
the transcript model, the end conditions, context budgeting, and durability.
Most of those carry over. The trust model does not: Pi runs extensions
in-process with the user's full OS permissions, which June cannot accept.

## Cheapest experiment

Read `packages/agent` (loop and types), `coding-agent` (prompt, skills,
compaction, sessions, codemode) and `durable` (tasks, parks, recovery).

## Result

**Loop.** Two nested loops. The inner one runs while the last reply has tool
calls or steering messages are queued; the outer one restarts when follow-up
messages arrive after the agent would stop. One turn = one model reply plus
its tool results. A run ends when there are no tool calls, no steering and no
follow-ups. Hard exits: provider error or abort. Soft exits: a `finishTurn`
hook returns `end`, or every tool result in a batch sets `terminate` (one
dissenting tool keeps the run going). A reply cut off by the output limit
never executes its tool calls; each gets an error result asking the model to
re-issue it. Tools run in parallel by default after sequential argument
validation, with a per-tool sequential override, and results are appended in
the model's original order. Hooks: transform context, convert to provider
messages, prepare each request, prepare the next turn, before/after each tool
(block, override result).

**Transcript is the state.** The system prompt and tool declarations live in
the transcript as system messages with named sections. Later changes are
appended as patches (`sections` by name, `toolsAdded`, `toolsRemoved`), so
replaying the transcript yields the current prompt and the cached prefix is
never rewritten. Sessions are append-only JSONL trees (`id`, `parentId`);
branches share one file.

**Tools.** A result has three channels: `content` for the model, `details` for
the UI, `structuredContent` for programmatic callers. Failures are results
with `isError`, not exceptions. Metadata: `replay: never | safe`, `callers:
model | tools`, `deferred` (not offered until a `tool_search` loads it). Large
output is cut to 2,000 lines / 50 KB, with the full text saved to a file the
result names.

**Skills.** Agent Skills spec. Only name, description (max 1,024 chars) and
path enter the prompt; the model reads `SKILL.md` when a task matches.
`disable-model-invocation` hides a skill from the model; `/skill:name` forces
it.

**Codemode.** The model writes a script run in a QuickJS sandbox with no I/O
except injected tools. Only the script's output returns to context, so it can
fan out calls and filter big results first. Small key/value state persists
per branch. Tool APIs are discovered inside the sandbox, not listed in the
prompt.

**Compaction.** Triggers when context exceeds window minus 16,384 reserved
tokens; keeps the newest ~20,000 tokens verbatim. Cuts only at user or
assistant messages, never between a tool call and its result. A structured
summary (goal, constraints and preferences, progress, decisions, next steps,
critical context) replaces older messages; the next compaction gets the
previous summary as input. Raw entries stay stored. A background compaction
starts ~32k tokens before the threshold. A context-overflow error compacts and
retries once. Budgets can be set per model. Summary calls skip cache writes.

**Durability.** Every change is a committed entry before anything is shown.
Work is durable tasks with checkpoints; a crash resumes from the last one, and
a task killed five times ends rather than looping. A tool can park (sleep
until a time, wait for a signal such as a human approval) holding no process.
Idempotency keys are memoised before external calls. Each conversation keeps a
stable provider session id for prompt-cache affinity. A cache warmer refreshes
the prompt cache only when expected savings exceed the cost.

**Trust.** Extensions are TypeScript modules loaded into the process with the
process's OS permissions. Project trust is one gate at startup. Telemetry
records ids, never content.

## Decision

Adopt: the nested loop and its end rules, truncated-reply rule, three result
channels, transcript-as-state with appended prompt patches, append-only tree
journals, progressive skill disclosure on the Agent Skills spec, deferred
tools with search, script-mode tool calls, structured iterative compaction
with per-model budgets, commit-before-show, durable tasks with parks,
idempotency and restart limits.

Change: the loop becomes a sans-I/O state machine (inputs in, effects out)
instead of callbacks, so durability, receipts and replay tests come free.
Extensions get declared capabilities and an egress gate instead of process
permissions. The sandbox language is chosen by a lab spike (Starlark is the
pure-Rust candidate).

Drop: coding tools as defaults, in-process third-party code, npm packaging.

Edit: folded into [docs/architecture.md](../docs/architecture.md), accepted
2026-12-12.
