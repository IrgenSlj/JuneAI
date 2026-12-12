# The lab

June is built as lab work: every non-trivial idea starts as a question, gets the
cheapest experiment that could answer it, and ends in a decision that is written
down. The founder and the agent are co-investigators. The agent proposes ideas
and challenges assumptions; the founder makes the product calls.

## The loop

1. **Question.** One sentence the founder would care about.
2. **Hypothesis.** What we expect, with a number where one exists.
3. **Cheapest experiment.** A script, a spike branch, a measurement, reading real data. Hours, not weeks.
4. **Result.** What actually happened, with the numbers. Surprises first.
5. **Decision.** Keep, change or drop, and the edit it makes to `PLAN.md` (or "none").

An experiment is one file, `lab/NNN-short-name.md`, using the five headings
above. Keep it under a page. Throwaway code lives in `lab/scripts/` or on a
`lab/NNN-*` branch, never in `crates/` until the decision says so.

Private material (exports, real conversations, keys) goes in `lab/private/`,
which git ignores. Only redacted fixtures are ever committed. `tools/privacy-check.mjs`
blocks exports, archives, vault files and anything in `lab/private/` at commit
(the pre-commit hook in `tools/hooks/`) and in the gate. Findings from real data are
written as counts and shapes, never quoted text.

## Index

| # | Question | State |
| --- | --- | --- |
| [001](001-claude-export.md) | What does a real Claude export contain, and can it round-trip into the vault format losslessly? | Partial: built on the documented shape; the 2026 export is a manifest plus nine zips; confirm on the founder's real conversations zip |
| [002](002-subscriptions.md) | Can June serve the vault read-only to other assistants over MCP? | Open after the Rust foundation and pilot. Provider subscriptions require a separate policy check. |
| [004](004-sqlite-fts5.md) | Does the bundled SQLite support the search behavior June needs? | Trigrams work in the Node reference build. Recheck on the Rust sidecar. |
| [005](005-data-notes.md) | What does each remote route do with what June sends? | Done 2026-11-15: notes on every preset; Zen's free models no longer work outside OpenCode (founder question) |
| [006](006-free-route.md) | What should "free" mean now that Zen's free models are closed to June? | Decided: first run is "run a model on this Mac" or "use a key"; no separate free gateway; OpenCode dropped |
| [007](007-claude-cli-policy.md) | May June answer through the user's own `claude` CLI and subscription? | Done 2026-11-20: not verifiable as permitted; the route does not ship without Anthropic's written permission |
| [003](003-business-model.md) | How does June make money without breaking the privacy promise? | Open: founder picks the first hypothesis |
| [008](008-pi-teardown.md) | What should June adopt, change or drop from Pi's agent harness? | Done 2026-12-12: adopt loop, transcript, skills, compaction, durability; change trust model and loop shape |
| [009](009-agent-systems.md) | What do OpenClaw, Claude Code and the Rust agents teach June? | Done 2026-12-12: one shared skeleton; avoid heartbeat burn, public skill registries, open ports; adopted into [docs](../docs/architecture.md) |
| [010](010-sandbox.md) | Can full-capability June be proven against a fictional life before safety layers? | Design: VM, fakes, recording proxy, scenario cards; first targets in [alignment.md](../docs/alignment.md) |
| [011](011-desk-renderer.md) | Can our own winit+softbuffer renderer carry the desk? | Spike built 2026-12-12: 2 direct deps, 464 KiB, first frame about 140 ms, idle CPU 0.0%; proposed adopt, pending the founder's look |
| [012](012-eu-rules.md) | What do EU rules ask of June's logs and voice? | Done 2026-12-12: Art. 50 disclosure now; receipts to metadata, salted commitments, deletable payloads, tombstones; non-medical purpose; paid tier triggers the CRA |
| [013](013-local-tool-calls.md) | How do the local Ollama models call tools across rounds? | Done 2026-12-12: qwen3 8B 12 of 12; llama3.2 3B types integers as strings, prints fake calls and invents results from empty ones |
| [014](014-desk-look.md) | What should the desk look like, and how does June show feeling without a face? | Proposed 2026-12-12: retro monitor, sun moods tied to engine states, four algorithmic residents; waits on the founder's pick and the renderer |

Results measured on the retired TypeScript reference (tag `workspace-final`)
stay valid as compatibility targets; repeat runtime-specific checks on the
Rust daemon. Decisions land in [docs/](../docs/architecture.md) and
[PLAN.md](../PLAN.md).

## Idea backlog

Ideas worth an experiment later. Add freely; promote one to a numbered file
when it is next.

- Map density: does Canvas 2D hold 5,000 threads at 60 fps on old hardware?
- EU jurisdiction label: can the send label state a provider's processing region from public data, honestly?
- Cost-aware routing across the user's own keys and local models: which turns does a small local model handle as well as a frontier one?
- GDPR access helper: exports are incomplete (Claude reportedly omits artifacts); June drafts an Article 15 access request for the missing data. Needs a legal read before shipping.
- Append-only thread writes: append each turn block instead of rewriting the file, so no writer ever overwrites another. Needs a torn-write answer first (a crash mid-append leaves half a turn); today's atomic rewrite plus a thread lock is the safe default.
