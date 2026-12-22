# June

**A personal AI agentic system built on five pillars: privacy, alignment, efficiency, performance and customisation.**

June is a local-first personal assistant for people juggling study, work
and everyday routines. The goal is one assistant that can change how it
works with you, from a brief look at your day to a specialist task.
See the [feature map](docs/features.md) for the longer-term vision.

## Status

The Rust daemon serves a local vault and runs the tool loop inside tasks.
`june chat --vault DIR` uses Ollama's `qwen3:8b` by default. Add
`--resume` to continue the last conversation. Visible turns go to Markdown
and model requests have verifiable receipts. The native desk
(`june-desk`) goes on with the last conversation. `june doctor` says what
June needs, whether it has it and how to repair what is missing.

Start with the [handoff](PLAN.md#handoff) and [next step](PLAN.md#next-in-order).
The [architecture](docs/architecture.md) describes the nine crates.
The [harness contract](docs/harness-development.md#starting-a-task)
explains how clients, routines and specialist hosts share one engine.
The [alignment register](docs/alignment.md) distinguishes active and
planned checks.

## Develop

Use the pinned Rust toolchain, rustfmt, Clippy and cargo-deny. Node 26
runs the privacy checks. See the [full gate](AGENTS.md#gate).

```sh
git config core.hooksPath tools/hooks   # once: privacy check before each commit
cargo test --workspace --locked         # engine and contracts
cargo run -p june-daemon -- serve       # daemon on loopback
```

See the [crate map](docs/architecture.md#shape) and [Rust conventions](docs/rust.md).
Shared format fixtures live in `tests/fixtures/`. The last TypeScript
build is tagged `workspace-final`.

Read [AGENTS.md](AGENTS.md) for repo conventions. Keep real data and vaults
outside the repo. Use GitHub private vulnerability reporting for security
issues.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
