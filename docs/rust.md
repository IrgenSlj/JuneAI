# Rust engineering at June

How every crate is written. The shape of the system is in
[architecture.md](architecture.md).

## Principles

- **Own code first.** A parser, a scheduler or a protocol we understand
  beats a crate we inherit. A dependency must be permissive, small and
  earn its place (policy below).
- **Pure core, I/O at the edges.** Logic lives in state machines that a test
  can drive byte by byte. Async, files and sockets live in the runtime.
- **Deterministic by default.** Time, randomness and ids come through ports,
  so a test can replay a week in milliseconds.
- **Fail closed on persistence, soft on content.** A failed write stops the
  turn. A malformed model reply becomes a result the model can correct.

## Patterns

### Module boundaries

Keep the nine crates in the [workspace map](architecture.md#shape).
Add a module when its behaviour lands. Extract a crate when a consumer
needs an independently usable dependency graph. A new process needs an
isolation or deployment reason. Use plain functions and closed internal
enums first. A replaceable I/O adapter or fault-injection test can justify
a trait.

| Planned location | Boundary |
| --- | --- |
| `june-daemon/src/tasks/` | Split `tasks.rs` further as it grows. Transport requests are parsed in the adapter, `prepare.rs` resolves a typed intent, `launch.rs` makes the task ready, `run.rs` runs it to its end, `turn.rs` streams the owner's answer. Keep HTTP errors out of the engine. |
| `june-daemon/src/capabilities.rs` | Register reviewed definitions, lazy handlers and checks together. Use the same names at compilation and dispatch. |
| `june-harness/src/node/profile.rs` | Validate agent settings and narrow inputs to the existing node compiler. Keep provider facts under `model/`. |
| `june-harness/src/context.rs` | Select permitted exchanges and evidence from host-supplied data before fitting a request. No vault reads. |

Borrow inputs for compilation, then move the owned `RunSpec` into
`Task`. Keep `Run::step`, `Task::step` and the synchronous driver as the
shared execution path. The [harness contract](harness-development.md#starting-a-task)
defines their inputs and acceptance cases.

### Implementation patterns

**1. Sans-I/O state machines.** The loop, codecs, compaction planner,
scheduler and channel adapters expose one method that takes an input and
pushes effects. No callbacks, no hidden I/O.

```rust
pub fn step(&mut self, input: Input, out: &mut Vec<Effect>);
```

Codecs are fed bytes and polled for events. The same machine runs live, in
replay and in tests.

**2. Ports and adapters.** The runtime boundary is a handful of traits:
`Model`, `Env`, `Journal`, `Clock`, `Egress`, `Secrets`, `Notifier`. Keep pure
crates limited to data and decisions. Match each port to its consumer.
The driver uses synchronous ports, with blocking work off async workers.
Use scripted models, fault-injecting journals and a simulated clock.

**3. Newtypes and parsing.** Every id is a type (`ThreadId`, `EntryId`,
`ToolCallId`). Values are parsed once at the boundary into types that cannot
be invalid; inner code does not re-validate.

**4. Closed and open enums.** Internal vocabularies are closed so `match`
is exhaustive. Wire vocabularies are open: an `Unknown(String)` variant
keeps old clients working when new values appear.

**5. Errors as values.** One error enum per crate boundary with a
hand-written `Display`; no `anyhow` or `thiserror` in libraries. Tool and
model failures are data on results. Clippy refuses `unwrap` outside tests: the
release build ends on any panic, so an `expect` names the invariant it
rests on and is never a reaction to input.

**6. Ownership and allocation.** Shared immutable text is `Arc<str>`;
parsers borrow with `&[u8]` and `Cow`; streams are processed in chunks with
a small carry buffer, never buffered whole. Bounded channels give
backpressure.

**7. Concurrency.** The native composition root owns the Tokio runtime.
One owner per conversation drives its run, writer and live state through
a bounded inbox once a real async adapter needs it. Tool results reach the
model in call order. Cancellation is checked at safe points, and every
external call has a timeout.

**8. Durability.** Atomic writes (temp file, fsync, rename, fsync the
directory). Append-only JSONL with torn-tail repair. One writer per file.
Record request IDs before external calls and reconcile uncertain outcomes
at the owner. Start with one active owner. Evaluate leases with the durable
scheduler if another claimant can act on the same queued work. Use
deterministic IDs for scheduled work and checkpoints before self-edits.

**9. Canonical bytes.** Canonical JSON and SHA-256 already exist; HMAC is
built on them. Anything hashed or signed goes through one canonical encoder.

**10. Own parsers, tested hard.** SSE, partial JSON for streamed tool
arguments, a JSON Schema subset, a YAML subset for front matter (Agent
Skills compatible), cron, TZif time zones from the system database,
iCalendar and vCard, Telegram updates. Each has fixtures and randomized
tests driven by our own small PRNG.

**11. Search.** Measure a fixed tool set before adding deferred search.
Consider BM25 for small corpora and SQLite FTS5 for the vault.

**12. Observability without content.** A small recorder of spans and counts
(ids, durations, sizes, outcomes) to a local ring file. Never message text,
never keys. `june doctor` reads it.

**13. Safe code.** Keep the workspace ban on unsafe Rust. Use approved
bindings at platform boundaries. New dependencies need founder approval.

**14. API for embedders.** Public types in core, llm and agent are
documented and change deliberately. No global state; the host composes.
Optional pieces sit behind features. Keep the two specialist adapters
independent of the engine, and prove a shared API in the
[cross-repo harness fixtures](harness-development.md#code-ownership-and-reuse)
before generalizing it. Check feature graphs per target.

**15. Style.** rustfmt; clippy with warnings as errors; docs on public
items. Aim for about 400 lines per module and split by responsibility.
Use macros only when they remove real repetition.

## Tests

| Kind | The mistake it catches | Where |
| --- | --- | --- |
| Unit | A rule or a state machine that decides wrongly | beside the code |
| Shared files | Two programs that read the same bytes differently: receipts, threads, canonical JSON, codecs, turn lifecycle | `tests/fixtures/` |
| Old files | A vault from an earlier June that no longer reads back | `june-core/tests/compatibility` |
| Random | An order of events, or a cut in a stream, that nobody thought of; seeded, so it replays | `june-agent`, `june-llm` |
| Replay | A journal that rebuilds another state than the one that ran | `june-runtime` |
| Fault | A kill between write and sync, torn tails, a full disk, a failed receipt | `june-runtime`, `june-daemon` |
| Whole program | Parts that work alone and not together: scripted models through the daemon, the command line and HTTP | `june-daemon/tests` |
| Scope | Words that reach a model that may not have them, also after a restart | `june-harness`, `june-runtime`, `june-daemon` |
| Window | What the person sees, presses and gets, drawn without a window over a real daemon | `june-desk/tests` |
| Behaviour | A real model that picks the wrong tool or claims what it did not do | `bench/`, local and by hand |

All but the last run in the local gate and on every push (Linux); each night
Windows and macOS run them too. A test waits for what it needs, never for one
of June's own time-outs.

## Performance budgets

| Measure | Budget |
| --- | --- |
| Daemon idle memory | under 40 MB |
| Daemon idle CPU | near zero; no polling loops |
| Cold start to ready | under 200 ms |
| Overhead per streamed token | under 1 ms |
| Journal commit (one group, one sync), p99 | under 15 ms with `F_FULLFSYNC` on an Apple SSD (measured 9-15 ms, 2026-12-15); count syncs per run, not appends |
| Vault search, p95 | under 100 ms |
| Desk first frame | under 150 ms |
| Desk idle CPU | zero when hidden or settled (2 minutes with no input or event) |

## Dependency policy

Allowed licenses: MIT, Apache-2.0, BSD, ISC, Zlib, Unicode. No GPL or AGPL in
shipped code. No install-time network calls. Each new crate is listed here
with its reason and the number of packages it adds to `Cargo.lock`. The
pure crates stay at serde-level dependencies. CI runs `cargo deny check`
(`deny.toml`) for advisories, yanked crates, licenses, sources and a
second version of any crate. One license exception: webpki-roots, the
bundled certificate list, is CDLA-Permissive-2.0, a permissive license for
data. Allow duplicate versions only by name and reason in `deny.toml`, which
lists the platform and renderer exceptions.

| In use | Why |
| --- | --- |
| serde, serde_json | data and wire formats; `float_roundtrip` so journal numbers read back exact |
| sha2, ryu-js, unicode-normalization | hashing and canonical JSON |
| tokio, hyper, http, http-body(-util), bytes | async runtime and HTTP (daemon) |
| percent-encoding | URL encoding (daemon) |
| rustls, tokio-rustls, webpki-roots (E1b, 2026-12-12) | HTTPS to providers and Telegram; HTTP/1.1; Mozilla roots compiled in, the same on every OS; the sandbox adds its test root by config |
| ring (E1b) | rustls crypto backend; builds C and assembly |
| security-framework (E1b, macOS only) | Keychain; bindings, no C build |
| eframe, wgpu 30 (U0c1, 2026-12-16) | the desk's window, input and GPU: egui with egui-wgpu, winit with X11 on Linux, and wgpu's Metal, DX12 and Vulkan backends; no OpenGL, no web engine |

E1b took `Cargo.lock` from 74 to 102 packages. 18 are the TLS and
Keychain graph: rustls, rustls-pki-types, rustls-webpki, ring, untrusted,
getrandom 0.2, cc, shlex and find-msvc-tools to build ring, subtle,
zeroize, webpki-roots, tokio-rustls, security-framework,
security-framework-sys, core-foundation, core-foundation-sys and bitflags.
The other 10 are ring's dependency for Windows on ARM: windows-sys 0.52,
windows-targets and its eight per-target crates, of which that target
builds one. E2 added only the `june-agent` path crate (103), the protocol and
harness path crates made 105, and `june-runtime` 106. G2 removed uuid
and the nine packages it pulled (96): random ids come from the crypto
provider's system generator. An own SSE body and `join_all` replaced
the direct futures-util use, which took slab (95). An own tokio-to-hyper
I/O adapter replaced hyper-util, which took futures-util, tower-service
and tracing with it (88). Own UTC formatting replaced `time` (83). The
`june-screen` path crate (U0a) makes 84.

The desk renderer is egui with egui-wgpu (founder, 2026-12-16); the eye
and the display styles stay our own WGSL. `june-desk` (U0c1) took
`Cargo.lock` from 84 to 330 packages across all platforms; one target
builds 191 to 197. `cargo deny` checks the three shipping targets, Zlib
joined the licences, and `deny.toml` names the window stack's 16 older
copies, each until eframe moves on.

The harness uses existing workspace paths for agent tool definitions,
core prompt digests and LLM wire types. MCP parsing and script bytecode
use the existing serde and JSON dependencies and add no packages.

rustls has marked its ring provider deprecated since 0.23.48 because ring
lacks post-quantum key exchange. `net.rs` calls it from one helper until the
founder's crypto brainstorm (PLAN.md).

| Needs founder approval | Why |
| --- | --- |
| rusqlite, bundled | FTS5 index; builds SQLite from C |
| Additional MCP libraries | Reassess if one integration needs unsupported protocol features |

| Avoided | Instead |
| --- | --- |
| anyhow, thiserror | hand-written error enums |
| reqwest | hyper, already present |
| sqlx, tantivy | rusqlite and FTS5 |
| Native third-party extension runtimes | Scoped tool dispatch, pure bytecode, and typed host adapters |
| tauri, webviews | the native Rust desk |
| slint | not permissively licensed |
| chrono, chrono-tz, time | our own UTC formatting and, later, TZif reader |
| serde_yaml, toml | our own YAML subset for front matter |
| clap | our own small argument parser |
| proptest | our own randomized tests |
