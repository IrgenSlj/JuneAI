# June

**Your AI, your files.** June is a private workspace for the Mac. Find a
conversation from ChatGPT or Claude, continue it with a model you choose, and
see what context June sends. Your history stays readable as Markdown in a
folder you control, including in an ordinary editor or Obsidian.

Bring an API key or a model that runs on your Mac. June writes conversations,
keeps imported source data, and records receipts locally. It hosts no models
and has no accounts or telemetry.

## Status

June is moving its engine to Rust. The current developer build supports
streaming chat, import, search, branching, per-thread export, and receipts.
The TypeScript daemon runs those workflows today while the Rust core takes
over one tested slice at a time. The signed Mac beta follows Rust parity and
installed-app verification.

[PLAN.md](PLAN.md) is the plan of record. It ties the product promises to
release tests, including opening existing vaults, checking what was sent,
and recovering from interrupted replies and imports.

## Develop

Use a recent stable Rust toolchain with `rustfmt`, Node 26, and pnpm 10.
The current Mac app uses Tauri. The Rust core tests run without Node.

```sh
pnpm install
pnpm --filter @june/web exec playwright install chromium
cargo test --locked  # Rust core and shared contracts
pnpm dev            # current daemon and browser UI
pnpm dev:app        # current Mac developer build
pnpm check          # Rust tests, typecheck, Vitest, and browser E2E
```

| Path | Purpose |
| --- | --- |
| `crates/june-core` | Portable Rust logic for provider reply completion and reading existing Markdown threads. |
| `apps/desktop/src-tauri` | Rust desktop shell and sidecar lifecycle. |
| `apps/web`, `packages/ui`, `packages/design` | Static Svelte UI, typed API client, and design system. |
| `apps/server`, `packages/{core,engine,node,providers}` | Reference backend during the migration. |
| `tests/fixtures`, `lab/` | Shared synthetic contracts and experimental evidence. |

Read [AGENTS.md](AGENTS.md) for repo conventions and [lab/README.md](lab/README.md)
for experiments. Keep private exports in `lab/private/` and real vaults
outside the repo. Use GitHub private vulnerability reporting for security
issues.

[MIT](LICENSE)
