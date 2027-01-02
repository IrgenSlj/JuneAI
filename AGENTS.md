# Working on June

Read the [status and next step in PLAN.md](PLAN.md#status) before editing; its
first table says which page of `docs/` a task needs. Check `git status --short` so
you can preserve work from the previous session.

## Engineering boundaries

- Follow [docs/rust.md](docs/rust.md). Pure crates (`june-core`, `june-llm`,
  `june-agent`, `june-harness`, `june-protocol`, `june-screen`) do no I/O and
  run no async runtime. Files, network, SQLite, Keychain and processes live
  in `june-runtime` (journal file, `Env` port, MCP children) and
  `june-daemon` (the rest); `june-desk` owns only its window and reads
  protocol v1, never the vault or a model. Only `june-daemon` knows it is
  June; the engine stays embeddable.
- Use the [shared task path](docs/harness-development.md#starting-a-task)
  for chat, routines and hosts. Keep the procedure as target. Agent profiles
  can narrow authority. Select history by current scope before compaction.
  Neither a shared target nor a prompt ID permits reuse on its own.
- Every effect goes through the kernel: processes and files through the `Env`
  port, every outbound request through the egress gate with a receipt.
- Treat Markdown and receipts as authoritative. SQLite is rebuildable.
  Preserve existing ids, vault edits and receipt hashes. One writable daemon
  per vault. Keep the [invariants](docs/decisions.md#invariants).
- When work touches a seam in [docs/alignment.md](docs/alignment.md), update
  its entry in the same commit and name the seam's ID in the message.
- For clean-room work, read local notes first (`lab/research/` where
  present, otherwise `research/INDEX.md` in this checkout). Study public
  behaviour and documents, never leaked source. Follow the
  [experiment and adoption process](docs/harness-development.md#lab-to-engineering).
- Follow the lab workflow in `lab/README.md` for experiments; nothing from
  `lab/` goes into tracked files. Bring changes to product direction to the
  founder. List every new crate in [docs/rust.md](docs/rust.md).
- Use official provider routes and record the clause, URL, and date in
  `lab/` before shipping a subscription route. Keep keys out of files,
  prompts, receipts, process arguments, and logs.
- Name other companies' products only where a fact needs it.
- New features plug into an existing contract and cost nothing until used.
  Keep useful deferred options and their triggers in
  [When to revisit](docs/decisions.md#when-to-revisit).

## Checks and handoff

- Prove each claim with a command or call it unproven.
- Lean: no dead code or duplicate docs.
- Once per clone, run `git config core.hooksPath tools/hooks` so the
  pre-commit hook runs `node tools/privacy-check.mjs` on staged files.
- Use synthetic or redacted fixtures and temporary test vaults. Keep real
  exports in `lab/private/` and real vaults outside the repo. Keep fixture
  output to counts and shapes when working with actual exports.
- When a slice closes: the evidence in the commit message, a number that decides
  something in [measurements.md](docs/measurements.md), and the plan's next slice
  and open founder questions brought up to date.

## Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked -q --no-fail-fast
cargo deny check
node --test tools/
node tools/privacy-check.mjs
```

Run it before committing. Locally, `cargo nextest run --workspace --locked
--no-fail-fast` may stand in for the test line (16 s against 57 s). Doc tests
are off, and so are unit tests in the crates whose `Cargo.toml` says
`test = false`: put those in `tests/`. A crate has one test program there; add a module, not a file beside
it. `june-runtime`'s `child` program has its own runner, so name a new test in
its `tests!` list.

A toolchain bump is its own commit. A push runs Linux; pull
requests, the nightly run (when `main` changed) and `gh workflow run check` add
macOS and Windows; read last night's first: `gh run list --workflow check --event schedule -L 1`.
The night also throws a minute of odd text at June's own tools (`own/odd.rs`).
Trigger the three-platform workflow after changes to file I/O, locks or
processes: Windows locks are mandatory and stop readers too.

## Commands beyond the gate

```sh
cargo test -p june-daemon --lib -q own::    # June's own tools: 3 s after a change, against 10 s for the whole crate
cargo test -p june-daemon --test daemon server:: # the server's tests: 5 s to rebuild
cargo test -p june-agent --test agent loop:: # one module of a crate's test binary
cargo test -p june-llm partial              # tests whose names match
cargo test -p june-daemon --test daemon agent_live:: -- --ignored   # live loop; Ollama with qwen3:8b, JUNE_LIVE_MODEL overrides
cargo test -p june-daemon --test daemon owner:: -- --ignored --nocapture   # the morning brief through the owner, same model
cargo run -p june-daemon -- serve --memory-secrets          # daemon on loopback, keys in memory only
cargo build --release -p june-daemon -p june-desk && target/release/june-desk   # the live desk; it starts the `june` beside it
cargo run -p june-desk --release -- tests/fixtures/journal/v1.events.jsonl --stats   # the desk on a recording
cargo run -p june-desk --release -- tests/fixtures/desk/day.events.jsonl --at 15 --shot FILE.bmp   # a picture of it, without a window; also --size 720x450, --press NAME, --type WORDS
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

The same in every one of the owner's repositories; change them everywhere at once. They are
defaults: break one when it clearly costs more than it saves, and say why in your report. The owner
leads; their word beats these rules and any tool default.

- **Work.** One step at a time, each with a done-when test that passes before the step counts.
  Commit to `main` and push each green step, then go on: read CI once when the next step starts,
  never wait on it. No versions, tags or releases unless the owner asks. Work on through the plan
  alone; stop when a talk with the owner would serve better than a guess. Before you ask, do all
  that does not hang on the answer; then ask everything at once.
- **Context.** Compact or clear between steps, with the next step as the hand-off; split a step
  that outgrows that. Read by address (search, then the range). Keep output small: quiet checks
  (`-q`), counts before lists, several reads in one command.
- **Files.** A hand-written file stays under 1,000 lines and 40 KB (about 10k tokens), so an agent
  reads it whole in one go. Split one that has grown past that, by responsibility, when you next
  change it; data and generated files are exempt.
- **Tests.** Tests are the contract. A new test fails before its fix. A test you did not write
  changes only when the task says so, and the report names it. A golden-file update shows its
  diff. After a second red run in a row, find the cause before you run again.
- **Feedback.** In a test session, write the owner's comments down and fix only what stops the test.
  Then sort them: those about one place become one step, and its module is named before any code.
  Over a round, five numbers may not grow: files over 1,000 lines, functions over 100, the share of
  code in them, copied lines, uses against the module order. A round ends with one clean-up, only of
  files it touched. A comment made twice becomes a check.
- **CI.** Until a product ships, a red run means broken: format, build or tests failed. Lints,
  supply-chain checks and slow suites (mutation, model checking, browsers, phones, release builds)
  run as advice or nightly; fix what they find when you next touch that code.
- **Speed.** Measure before you tune; the numbers before and after go in the commit. Edit and
  test one crate; the full check runs once per step. What takes over 30 seconds runs in the
  background while you go on with the next part.
- **Numbers.** A number told to the owner comes from a saved result (a file, a commit, a CI run),
  never from memory; without one, say that it is an estimate.
- **Effort.** High for faults, design and what is costly to reverse. Medium is on trial for planned
  steps with a clear test (from 2027-01-02, ten steps). One level up only to retry a verified failure.
- **Thinking.** Research before a choice that is costly to reverse, reusing local notes first. A
  light critique when a design is set; the full loop for core decisions.
- **Helpers.** A precise spec and the cheapest model that can do it. Short answers come back
  inline, long results in files. Their worktrees stay git-ignored.
- **Own code.** We write our own. Copied code and new dependencies are rare exceptions that the
  owner approves first: name the need and what writing it ourselves would cost.
- **Safety.** No secrets, keys, personal data or private paths in tracked files or tests. Name the
  owner by role; their name appears only in licence notices.
- **Commits.** In the owner's name alone: no AI co-author line, no AI mention.
- **Words.** Plain English, short sentences; define a term on first use.
- **This file.** The one source for every agent tool; a tool's own file only imports it and adds
  tool-only lines. Keep it under 32 KiB, where some tools stop reading.
