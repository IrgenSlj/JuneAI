# June

**A personal AI agentic system built on five pillars: privacy, alignment, efficiency, performance and customisation.**

June is for students and young professionals building healthy routines around
busy agendas. It runs on your Mac, keeps everything in plain files you own and
records every byte that leaves. It covers agenda, habits, food, sleep,
meditation, people and admin, on a native 1980s-90s desk over a Rust engine. See
[docs/features.md](docs/features.md).

## Status

Early. The Rust daemon serves a vault and streams a local-model chat turn with
receipts; the agent loop exists as a library and is next wired into the
daemon; the desk is built in parallel.
[PLAN.md](PLAN.md) is the order of work; design lives in
[docs/architecture.md](docs/architecture.md), [docs/rust.md](docs/rust.md) and
[docs/alignment.md](docs/alignment.md). The last TypeScript build is tag
`workspace-final`.

## Develop

Needs stable Rust with rustfmt and clippy, and Node 26 only for the privacy
check.

```sh
git config core.hooksPath tools/hooks   # once: privacy check before each commit
cargo test --workspace                  # engine and contracts
cargo run -p june-daemon -- serve       # daemon on loopback
```

| Path | Purpose |
| --- | --- |
| `crates/june-core` | Portable formats, receipts and ids. |
| `crates/june-llm` | Provider stream codecs and the faux provider. |
| `crates/june-agent` | The agent loop, tool calls and argument schemas. |
| `crates/june-daemon` | The `june` daemon: vault, providers, receipts, local server. |
| `docs/` | Design. |
| `lab/` | Experiments and evidence; local, not tracked. |
| `tests/fixtures/` | Shared synthetic contracts. |
| `tools/` | Privacy check and hooks. |

Read [AGENTS.md](AGENTS.md) for repo conventions and `lab/README.md`
for experiments. Keep private exports in `lab/private/` and real vaults
outside the repo. Use GitHub private vulnerability reporting for security
issues.

[MIT](LICENSE)
