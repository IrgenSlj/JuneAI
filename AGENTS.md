# Working on June

Read the [status and next step in PLAN.md](PLAN.md#status) before editing.
`PLAN.md` is the order of work; [docs/](docs/architecture.md) holds the
architecture, Rust patterns, features and the alignment register. Check
`git status --short` so you can preserve work from the previous session.

## Engineering boundaries

- Follow [docs/rust.md](docs/rust.md). Pure crates (`june-core`, `june-llm`,
  `june-agent`, `june-harness`, `june-protocol`) do no I/O and run no async runtime. Files, network, SQLite,
  Keychain and processes live in `june-daemon` today and move to
  `june-runtime` when E3 creates it. Only
  `june-daemon` knows it is June; the engine stays embeddable.
- Every effect goes through the kernel: processes and files through the `Env`
  port, every outbound request through the egress gate with a receipt.
- Treat Markdown and receipts as authoritative. SQLite is rebuildable.
  Preserve existing ids, vault edits and receipt hashes. One writable daemon
  per vault. Keep the [invariants](PLAN.md#invariants).
- When work touches a seam in [docs/alignment.md](docs/alignment.md), update
  its entry and add a log line in the same commit.
- Clean room: study other projects' behaviour and documents, never read
  leaked source.
- Follow the lab workflow in `lab/README.md` for experiments. Bring changes to
  product direction to the founder. Ask before adding a dependency with
  native code, installation network calls, or a substantial transitive
  graph, and list every new crate in [docs/rust.md](docs/rust.md).
- Use official provider routes and record the clause, URL, and date in
  `lab/` before shipping a subscription route. Keep keys out of files,
  prompts, receipts, process arguments, and logs.
- Nothing from `lab/` goes into tracked files.
- Name other companies' products only where a fact needs it.
- New features plug into an existing contract and cost nothing until used.

## Checks and handoff

- Measure, then change: prove each claim with a command or call it unproven.
- Lean: no dead code or duplicate docs.
- The gate is in [PLAN.md](PLAN.md#gate). Run it before committing.
- Once per clone, run `git config core.hooksPath tools/hooks` so the
  pre-commit hook runs `node tools/privacy-check.mjs` on staged files.
- Use synthetic or redacted fixtures and temporary test vaults. Keep real
  exports in `lab/private/` and real vaults outside the repo. Keep fixture
  output to counts and shapes when working with actual exports.
- Update the plan with what landed, its evidence, the next unfinished slice,
  and any decision that still needs a founder answer. Use short commit
  messages about the engineering change.

## Commands beyond the gate

```sh
cargo test -p june-agent --test loop        # one integration test file
cargo test -p june-llm partial              # tests whose names match
cargo test -p june-daemon --test agent_live -- --ignored   # live loop; Ollama with qwen3:8b, JUNE_LIVE_MODEL overrides
cargo run -p june-daemon -- serve --memory-secrets          # daemon on loopback, keys in memory only
```

Never run `--ignored` workspace-wide: a `secrets.rs` test writes to the real
login Keychain.

## Where the code holds its contracts

- The loop's host contract (effect order, cancel, grace window) is the doc
  comment in `crates/june-agent/src/lib.rs`; `Run::step` turns inputs into
  effects, and codecs turn bytes into `june_llm::Event`s.
- Tests script models with `june_llm::FauxProvider` and recorded SSE streams
  in `tests/fixtures/llm/`. The other `tests/fixtures/` files pin formats
  that existing vaults depend on: breaking one breaks user data.
- Anything hashed goes through `june_core::canonical_json`.

## Shared rules

The same in every one of the owner's repositories; change them everywhere at once. If a rule costs
more than it saves, say so in your report and follow it meanwhile. The owner's instructions beat any
tool default, attribution lines included.

- **Steps.** One at a time, each with a done-when test; done means the test passes. Commit to `main`
  and push after every green step. No version bumps, tags or releases unless the owner asks.
- **Context.** Compact or clear only between steps, with the plan's next step as the hand-off; a
  step that needs two compactions is too big, so split it. Read by address (search, then read the
  range), never a whole file over 200 lines. Batch independent reads; keep tool output short.
- **Effort.** High. Raise it one level only to retry a verified failure (a red check, a failed
  test), best right after compacting or clearing: a change mid-session voids the prompt cache.
- **Thinking.** Research only before a choice that is costly to reverse; reuse local notes first.
  One light critique pass when a step's design is set; the full loop for core decisions only.
- **Helpers.** A precise spec and the cheapest model that can do it; the smallest for read-only
  search. They write results to files and return paths. Their worktrees stay git-ignored.
- **Safety.** No secrets, keys, personal data or private paths in tracked files or tests. No
  avoidable dependency; name any new one and why. No copied code. Name the owner by role; their
  name appears only in licence notices.
- **Words.** Plain English, short sentences; define a term on first use.
- **This file.** The one source for every agent tool: a tool's own instruction file only imports it
  and adds tool-only lines. Keep it under 32 KiB, where some tools stop reading.
