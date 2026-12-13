# Working on June

Read the [status and next step in PLAN.md](PLAN.md#status) before editing.
`PLAN.md` is the order of work; [docs/](docs/architecture.md) holds the
architecture, Rust patterns, features and the alignment register. Check
`git status --short` so you can preserve work from the previous session.

## Engineering boundaries

- Follow [docs/rust.md](docs/rust.md). Pure crates (`june-core`, `june-llm`,
  `june-agent`) do no I/O and run no async runtime. Files, network, SQLite,
  Keychain and processes live in `june-runtime` and `june-daemon`. Only
  `june-daemon` knows it is June; the engine stays embeddable.
- Every effect goes through the kernel: processes and files through the `Env`
  port, every outbound request through the egress gate with a receipt.
- Treat Markdown and receipts as authoritative. SQLite is rebuildable.
  Preserve existing ids, vault edits and receipt hashes. One writable daemon
  per vault. Keep the [invariants](PLAN.md#invariants).
- When work touches a seam in [docs/alignment.md](docs/alignment.md), update
  its entry and add a log line in the same commit.
- Clean room: study other projects' behaviour and documents, never copy their
  code, never read leaked source.
- Follow the lab workflow in `lab/README.md` for experiments. Bring changes to
  product direction to the founder. Avoid needless dependencies; ask before
  adding one with native code, installation network calls, or a substantial
  transitive graph, and list every new crate in [docs/rust.md](docs/rust.md).
- Use official provider routes and record the clause, URL, and date in
  `lab/` before shipping a subscription route. Keep keys out of files,
  prompts, receipts, process arguments, and logs.
- No secrets, personal data or private paths in commits, fixtures or CI logs.
- Nothing from `lab/` goes into tracked files.
- Name other companies' products only where a fact needs it.
- New features plug into an existing contract and cost nothing until used.

## Checks and handoff

- Measure, then change: prove each claim with a command or call it unproven.
- Lean: no dead code, duplicate docs or long agent files.
- The gate is in [PLAN.md](PLAN.md#gate). Run it before committing.
- Once per clone, run `git config core.hooksPath tools/hooks` so the
  pre-commit hook runs `node tools/privacy-check.mjs` on staged files.
- Use synthetic or redacted fixtures and temporary test vaults. Keep real
  exports in `lab/private/` and real vaults outside the repo. Keep fixture
  output to counts and shapes when working with actual exports.
- Update the plan with what landed, its evidence, the next unfinished slice,
  and any decision that still needs a founder answer. Use short commit
  messages about the engineering change.
