# June

<p align="center">
  <img src="docs/eye.png" width="720" alt="June's eye, a dark lens with a small amber light, above a chat window drawn as plain shapes that fade into the dark">
</p>

**Work in progress.** This is a preview for testing only, not ready for daily use.

June is a personal assistant that runs on your own computer. It is built on
five pillars: privacy, alignment, efficiency, performance and customisation.

## What works today

- **A conversation in its own window**, or in the terminal, with a model on your
  computer through [Ollama](https://ollama.com), or with a provider for which
  you have a key.
- **Habits, notes and reminders** that you mention in plain English. They are
  Markdown files in a folder you choose, and any editor opens them. "Undo"
  stands beside each line that June saved.
- **A search of the web**, once you switch it on. You read the exact words and say yes
  each time; then they go to Wikipedia and Marginalia, and June answers from what they send.
- **Receipts.** June writes one before each request to a model, and the window
  shows which requests left your computer.
- **Plain words when something is missing.** June says what it needs, keeps your
  message, and answers it after the repair.

June can run in the background on a Mac and keep a reminder's time there, but you
see the reminder only in the window. Reminders do not work on Windows yet. Checks on what
the model says and saves read English only, and a small local model still makes
mistakes.

**Planned:** a notification for reminders. The [plan](PLAN.md#next-in-order) has the
order, the [feature map](docs/features.md) the longer view.

## Try it

You need Rust and Ollama with a model: `ollama pull gemma4:e4b` (a 9.6 GB download that takes
about 6 GB of memory). The window's settings name the free ones that suit your computer.

```sh
cargo build --release -p june-daemon -p june-desk
helpers/calendar/make.sh target/release     # on a Mac, if June may show your calendar
helpers/app/make.sh target/release          # on a Mac, June as an app: target/release/June.app
target/release/june-desk                     # or the window straight from here
target/release/june chat --vault DIR         # the terminal; --resume goes on
target/release/june doctor                   # what June needs, and how to repair it
target/release/june mcp                      # for another AI program to start: June's tools, once you open the door
target/release/june export my.june           # set-up and skills in one file; import opens it
```

## Take June off a Mac

First stop it in the background: the button at the top of the settings, or
`june background off`. If June is gone already, run
`launchctl bootout gui/$(id -u)/ai.june.app.daemon` and delete
`~/Library/LaunchAgents/ai.june.app.daemon.plist`, or macOS goes on trying to
start it. What else stays: the log `~/Library/Logs/ai.june.app.daemon.log`, the
settings in `~/Library/Application Support/ai.june.app`, your keys in the Keychain
(`june key remove <route>`), and your vault, which is yours.

## Develop

Use the pinned Rust toolchain, rustfmt, Clippy and cargo-deny. Node 26
runs the privacy checks. See the [full gate](AGENTS.md#gate).

```sh
git config core.hooksPath tools/hooks   # once: privacy check before each commit
cargo test --workspace --locked         # engine and contracts
cargo run -p june-daemon -- serve       # daemon on loopback
```

See the [crate map](docs/architecture.md#shape), the
[harness contract](docs/harness-development.md#starting-a-task), the
[alignment register](docs/alignment.md) and the [Rust conventions](docs/rust.md).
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
