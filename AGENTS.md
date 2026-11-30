# Working on June

Read the [status and active slice in PLAN.md](PLAN.md#status) before editing.
`PLAN.md` is the plan of record for product decisions, architecture, sequence,
and acceptance tests. Check `git status --short` so you can preserve work
from the previous session. Update the active slice when you land progress.

## Engineering boundaries

- Add portable Rust rules to `crates/june-core`. Keep filesystem, HTTP,
  SQLite, Keychain, and process access in the daemon or native shell. Start
  with modules inside a crate and extract a crate when it has a second consumer.
- Keep the TypeScript daemon runnable as the reference until the Rust flow
  reaches parity. Share fixtures in `tests/fixtures/` and verify vault
  formats and HTTP/SSE behavior across implementations. Exercise each slice
  through the normal entry point as soon as it exists.
- Treat Markdown and receipts as authoritative. SQLite is rebuildable.
  Preserve existing IDs, vault edits, and receipt hashes. Use one writable
  daemon per vault and define recovery for multi-file operations.
- Tie changes to the product acceptance tests in the plan. A provider call
  needs its computed label and a preflight receipt. Full-mode approval binds
  to the request. Saved state requires a successful durable write. Preserve
  untrusted provenance across derived notes and restarts.
- Follow [the lab workflow](lab/README.md) for experiments. Bring changes to
  product direction to the founder. Ask before adding a dependency with native
  code, installation network calls, or a substantial transitive graph.
- Use official provider routes and record the clause, URL, and date in
  `lab/` before shipping a subscription route. Keep keys out of files,
  receipts, process arguments, and logs.

## Checks and handoff

- `pnpm check:rust` checks Rust formatting and runs the core and contract tests.
- `pnpm check` adds TypeScript checks, Vitest, and browser acceptance tests.
  `cargo check --locked -p june-desktop` checks the native shell on macOS.
- Use synthetic or redacted fixtures and temporary test vaults. Keep real
  exports in `lab/private/` and real vaults outside the repo. Keep fixture
  output to counts and shapes when working with actual exports. Run
  `node tools/privacy-check.mjs` after staging, with the pre-commit hook in place.
- Before committing, run the gate. Update the plan with what landed, its
  evidence, the next unfinished slice, and any decision that still needs a
  founder answer. Use short commit messages about the engineering change.
