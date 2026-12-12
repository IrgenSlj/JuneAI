# 009 What the leading agent systems teach June

Status: done, 2026-12-12. Behaviour and documents only; no code read from
the 2026 Claude Code leak, no code copied from anyone. The full bibliography
and per-system reports stay local in `research/agent-harness/`.

## Question

Which mechanisms of OpenClaw, Claude Code and the Rust agents (Codex,
Goose, ACP, IronClaw, ZeroClaw, Moltis) belong in June, and which failures
must June avoid by construction?

## Hypothesis

They share one skeleton (loop, session log, one daemon, files as memory)
and differ in the wrapping; June's privacy receipts are unique among them.

## Cheapest experiment

Read each system's repository, docs and production write-ups; record each
claim with two sources or the code itself.

## Result

Skeleton, confirmed across systems:

- Loop continues while tool calls or queued input exist; steering drains
  into the next request (Pi, Codex, Goose).
- A small kernel owns authority; the loop only requests effects; a runner
  claims each turn with a lease and heartbeat (IronClaw's design).
- Append-only session log with one writer and replay; SQLite as an index
  only (Pi, Codex, Moltis).
- One daemon, many clients: thread, turn and item, with steer and interrupt
  calls and updates as upserts by id (Codex app-server, ACP v2).
- Memory as plain files: a capped index that always loads plus topic files
  on demand; a silent flush before compaction (OpenClaw, Claude Code).

Context economy, with vendor numbers (Anthropic engineering posts):
deferred tool search cut tool definitions from about 77K to 8.7K tokens;
code execution over MCP cut one workflow from 150K to 2K tokens; subagents
return 1-2K-token summaries; skills re-attach after compaction within 5K
each, 25K total. Goose caps compaction below a price tier.

Failures to avoid:

- Heartbeat polling was OpenClaw's top cost complaint, now off by default;
  "nothing to say" tokens leaked into chats. June: events, a deterministic
  pre-check, typed outcomes.
- Unattended memory consolidation ("dreaming") polluted memory. June:
  proposed as a diff the user accepts, with a checkpoint.
- CVE-2026-25253 (one-click token theft through the gateway), malicious
  skills on a public registry, sandbox off by default. June: no open port,
  local skills only, one egress gate.
- Approval fatigue: about 93% of permission prompts are accepted; Claude
  Code's classifier reports 0.4% false positives and 17% false negatives.
  June: rules on people, accounts and data classes, added from sandbox
  evidence ([alignment.md](../docs/alignment.md)).
- Dependency weight: the Rust harnesses lock 950 to 1,530 packages. June
  aims an order of magnitude lower.

Worth taking: ZeroClaw's HMAC tool receipts; IronClaw's deterministic ids
for scheduled fires; Moltis's connectors that sync to local data and
checkpoints before self-edits; Codex's command rules carrying match and
no-match examples; Claude Code's cron rules (jitter, expiry, no catch-up),
network proxy that blocks loopback and metadata addresses, and outbox need
(checkpoints cannot undo remote actions).

## Decision

Adopted into [docs/architecture.md](../docs/architecture.md) and
[docs/features.md](../docs/features.md). Open: script mode (own pipeline
language against boa and starlark against tool search alone, scored in the
sandbox) and WASM isolation for third-party code (wasmi, later).
