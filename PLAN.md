# June: plan of record

June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation
([features](docs/features.md)). This file is the order of work. The design
lives in [docs/](docs/architecture.md): [architecture](docs/architecture.md),
[Rust patterns](docs/rust.md), [features](docs/features.md) and the
[alignment register](docs/alignment.md). Evidence lives in `lab/`.

## Status

| Track | State |
| --- | --- |
| Engine | The daemon serves the vault, streams a local-model chat turn with label, preflight receipt and durable save, and verifies receipts (R0, R1). Provider streams go through `june-llm`, with HTTPS, Keychain keys, model listing and refusals (E1a-b); a real Ollama turn leaves a verified receipt. `june-agent` holds the tool loop and argument validation (E2, 2026-12-12); the daemon does not run it yet. Since 2026-12-14 `june-protocol` holds the client contract (items, events, cues, method names) and `june-harness` the skill front matter, model profiles and tool loading plan. |
| Harness | The pure crate has node manifests, a checked node library (H1), a node compiler (H2), a task reducer (H3), scoped tool selection, prompt identity, foreground compaction with source references, an MCP wire codec and a bounded tool scripting VM; a synthetic replay joins the last three. `june-runtime` drives the reducer with group commit (R0) into a JSONL journal file (R1) behind a receipt gate on model requests (R2), and parks a task on a host preview until the person decides (X1a); the Ludwig and Confustudio previews fit it with one adapter each (X1b); a tool router rechecks grants at dispatch (E4a). The daemon streams and persists provider-reported cache counters. Next: the rest of capability wiring (E4). |
| Desk | Not built; a parallel session is building the first UI. June presents as a plain machine: a clean full-screen stage and a rail of small instruments and controls, the light among them (`research/screen-division/`). The desk scene is parked as U4 (founder, 2026-12-13). Renderer open: egui with egui-wgpu (founder's leaning) or lab 011. |
| Repo | Rust-only since E0 (2026-12-12): seven crates, 83 locked packages (473 before E0), privacy check on Node built-ins. Since 2026-12-13: Rust 1.95.0 pinned in `rust-toolchain.toml`, edition 2024, workspace lints with unsafe code forbidden, and `cargo deny check` in CI, which since G1 fails on a second version of a crate. The last TypeScript and Tauri build is tag `workspace-final`. |

On 2026-12-15 the local integration experiment replayed checked CAD and
audio previews through one June loop. The harness simulated approval and
used the hosts' existing revision checks and undo. The session review the
same day made this file the only sequence of work.

### Next session

Founder decisions (2026-12-14): chat-first, with an optional task on a
thread; synthetic routines are the first tests; a library node is a
`SKILL.md` with a `node.json` beside it; the harness, not the loop, owns
context assembly, skills, tool loading and policy.

Founder direction (2026-12-15) puts June in charge of the user conversation
and delegation. Ludwig supplies the self-contained CAD harness and keeps
its editor and document writer usable with AI off. Use Confustudio's
existing control dispatcher as the second specialist host in the lab.

Founder answers (2026-12-15, session review): `node.json` keeps the rich
shape of lab 017 (parents, uses, rules, tools, caveats, budget, defaults,
steps, tests); the journal keeps full durability with a
[per-commit budget](docs/rust.md#performance-budgets); this session
also takes the dependency cuts; the replays may change Ludwig and
Confustudio, with no push there without asking. The retrospective
(question 7) is folded into this review.

Slices in order. Each is one commit with the gate green and CI watched.
The [harness contracts](docs/harness-development.md) hold the detail.

| Slice | Work | Done when |
| --- | --- | --- |
| **H1** Node spec and library | `node::spec`: closed serde types for `node.json` with `schema: 1`. `node::library`: pair each directory's `SKILL.md` and `node.json`; the front-matter name is the node ID and a content hash the revision; reject duplicate IDs, missing parents or uses, cycles, a second core node and unknown fields. | Landed 2026-12-15: six synthetic nodes in `tests/fixtures/nodes/` load in every rotated file order; each graph, step and template error has a vector; a 20,000-node chain loads without recursion. |
| **H2** Compile | Ancestors first, ties by node ID. Caveats, allowed tools and budget merge by meet; denied tools by union; the nearest default wins; rules and tests union by ID with explicit overrides. Lint a value the meet drops and an empty meet. Resolve check names and step variables. Emit a `RunSpec` with the agent `Config`, `PromptId`, node revisions, caveats, budget, steps and checks. | Reverse load order gives the same prompt ID and a rule edit changes it; the morning brief stays at `ask` with a lint; a required step tool outside the grant fails with its node ID. Landed 2026-12-15: each node merges after its parents; a nearer default hides an inherited one; an emptied field fails once at its node; tools whose effects exceed the caveats are never offered; the bills procedure never reaches the payment tool. |
| **H3** Task reducer | Pure machine over data steps (tool call, bind, for each), the model step with a `when` guard, and named checks. Closed states. It emits its own journal records before each effect, as the loop does. | An empty calendar ends `silent` with no model step; an answer whose check fails leaves the task open; bindings resolve in step order. Landed 2026-12-15: a lone placeholder keeps its JSON type and a host variable beats a default; `for_each` reads run as one batch, holds one at a time, bound in item order; a bad value or failed call stops the task before the next call; `resume` closes dispatched calls as interrupted. |
| **R0** Driver | Create `june-runtime`: one synchronous driver over a `Journal` port, shared by tests and the future daemon owner; model, tool and check work leaves as commands and returns as inputs. Group commit: write consecutive appends and sync once before the next command. A journal error poisons the driver. Time is an input and the driver reports its next deadline (grace window). In-memory journal with fault injection. | The morning brief runs end to end with `FauxProvider` and a fake clock; the quiet case makes zero model calls; a failure at `Dispatched` gives zero host executions and resumes `interrupted`; an initial append failure gives zero model calls; syncs per run are counted. Landed 2026-12-15: the brief completes in five syncs and the quiet case in three; a failed commit holding a data or model dispatch runs nothing, whether the group was lost or kept, and resumes `interrupted`; a failed end commit releases no outcome; abort closes a hung call at the grace deadline, and a model abort needs none. |
| **G1** Duplicate guard | `cargo deny` bans multiple versions except the two known duplicates; record the package count. | Gate green. Landed 2026-12-15: a second version fails `cargo deny`; ring's getrandom 0.2 and windows-sys 0.52 are the only exceptions; 106 packages. |
| **G2** Dependency cuts | Replace `time` with own UTC formatting, the hyper-util adapter, `futures-util` `join_all` and `uuid` with own code; one commit each. | The lock shrinks; receipt and thread fixtures are unchanged. Landed 2026-12-15: uuid gave way to the crypto provider's generator (106 to 96 packages); an own SSE body and `join_all` replaced the direct futures-util use (95); an own I/O adapter replaced hyper-util (88); own UTC formatting replaced `time` (83). |
| **R1** Journal file | Versioned record codec with fixtures; one JSONL file per conversation, one writer, one `sync_data` per group, torn-tail repair, reopen. | A kill between write and sync loses at most the open group; reopening after `Dispatched` resumes `interrupted` with no execution. Landed 2026-12-15: 43 fixture lines pin format version 1 both ways, numbers exact to the bit; a cut at every byte of an open group keeps every earlier group and that group's whole lines, the journal continues after the cut, and every whole-record prefix resumes to a closed task with no call left open; a damaged, blank or zeroed complete line fails closed and leaves the file as it was; a second writer is refused; the morning brief reads back from its file record for record. |
| **R2** Receipt gate | The egress gate wraps the model port; a failed receipt stops the drive like a failed append. | A fake receiver sees a receipt before every request; append, receipt, refusal and provider failures stay distinct to the client. Landed 2026-12-15: in every driver test the owner finds the receipt of each request before sending it; a receipt that fails after a tool result sends nothing, keeps the committed result and resumes `interrupted`; a journal error, a receipt error, a refused call and a provider stop are four different results; releasing the request before its receipt fails two tests. |
| **X1a** Approval park | A model-step preview comes back as `Proposed` and stops the run after its batch; the task records `Parked` before the preview is shown and `Decided` before the host commits at the previewed revision; a stale commit starts one fresh run with the first prompt and the stale revisions. Codec lines and driver commands follow. | Landed 2026-12-15: a lost group shows or applies nothing; a note edited while its preview waits gets one re-inspection and then commits, and a second edit ends `stale`; decline, refusal and abort end open with nothing applied; a task reopened while parked awaits the same preview, and an approved commit with no answer resumes `interrupted`; ten new fixture lines, the first 43 unchanged; five mutations of order, limit, stop and resume each fail a reducer and a driver test. |
| **X1b** Specialist replays | Drive the Ludwig drawing and Confustudio tempo previews through the driver; one parked approval, a stale target, at most one re-inspection. | Both pass; the three revisions and outcomes are recorded in the lab. Landed 2026-12-15 against pinned commits of all three repositories, with no June type change: an approval commits once, an unanswered park resumes `awaiting`, an edit while waiting gets one re-inspection and a second ends `stale`, and a sheet switch, a read grant or a reopened project ends refused with nothing applied. A reopened Confustudio project restarts at the same revision, so an adapter checks the host session as well; the closed `data` caveat has no class for host documents. |
| **E4a** Tool dispatch | `june_runtime::Tools` routes each released call by name to its executor, checks the live grant at dispatch and answers with `ToolDone` or `Proposed`. In-process executors first; the agenda replay runs through the driver. | The agenda brief completes through the driver and `Tools`; an append failure at `Dispatched` leaves the executor with zero calls; a grant revoked after the request gets a refusal result and no call. Landed 2026-12-15: every driver test runs its tools through `Tools`, the preview host included; a failed `Dispatched` commit hands the router no call; a grant withdrawn after compile is refused with an error result and the tool counts zero calls. The agenda replay still runs outside the driver. |
| **E4b** MCP over stdio | One child per configured server: argv only, an environment allowlist, newline-delimited JSON on stdin and stdout, stderr dropped, one request in flight. Bound message bytes, list pages, tool count and time; a timeout kills the child and the next call starts a new one. Configuration pins each tool's alias, remote name, effects and schema hash; a tool is offered only while `tools/list` matches its pin. Results carry external provenance. | The test binary, run as an agenda server, lists, binds and answers through `Tools`. A repeated cursor, a wrong id, an oversized line, a changed schema, a timeout, `input_required` and a revoked grant each give a typed failure; the server sees zero calls on an append or receipt failure; June's environment does not reach the child. |
| **E4c** Script tool | A `script` tool runs `script::Vm` over the granted read-only tools. Each yielded call goes through `Tools`, grant check included; only the returned value reaches the model, and the subcalls with their provenance go to the result's details. Write subcalls wait for a use. | A branch-and-loop script over the agenda returns what direct calls return; exhausted fuel, the call limit, a write or ungranted tool and an oversized value each end in an error result with no further subcall. |
| **E4d** Usage and budget | The task sums usage across its runs and enforces the node budget: tokens, model calls, wall time, and money where the route has a price. Each request records whether it extends the previous request's prefix on the same route and options. | A task that would exceed its budget ends open with the limit named and sends nothing more; a provider-reported zero stays distinct from a missing count; changed system text, tools or compacted history never count as an extended prefix. |
| **E4e** Foreground compaction | Before a request that would not fit, the task asks for one bounded summary of the prefix through the gate, records it with its sources and prompt identity, and continues from the summary and the unchanged recent suffix. Needs a `june-agent` run that starts from a summary. | The compaction row of [capability wiring](docs/harness-development.md#capability-wiring). |

Before a specialist node is tracked, the closed `data` caveat needs a class
for host documents (X1b). The child's network access is not enforced until
the first sandbox target in [alignment](docs/alignment.md) lands; warm and
cold first-token latency stays a lab measurement.

E1 closes with a real Anthropic turn once the founder adds the key. The
desk builds against `june-protocol` and its recorded streams.

## Tracks

Engine first; the desk is built in parallel against the same protocol.
Each slice lands with its tests and updates [alignment.md](docs/alignment.md)
for every seam it touches.

### Engine

| Slice | Work | Done when |
| --- | --- | --- |
| **E0** Clean slate | Done 2026-12-12. TypeScript reference and Tauri shell removed; CI is Rust plus the privacy check. | Gate green; no file refers to a removed path. |
| **E1** `june-llm` | Stream vocabulary; partial-JSON parser for streamed tool arguments; codecs for OpenAI-compatible chat (Ollama first; Mistral and OpenAI share it) and Anthropic Messages, with tool calls; catalog; faux provider. Move `reply` and `sse` out of core. In the daemon: HTTPS with rustls and ring, the Anthropic key in the Keychain, and chat through the codecs. | Recorded stream fixtures per codec parse to the same events; a cut stream ends in `error`, never a reply; a real Anthropic turn and a real Ollama turn each leave a verified receipt; daemon tests green. |
| **E2** `june-agent` loop | E2a: entries; `Run::step` with the inputs and effects in [architecture](docs/architecture.md#the-loop-june-agent); call ids June owns; request building; resume; concurrency from declared effects; steering, follow-ups, abort and an optional turn limit; outcomes. E2b: argument validation with our JSON Schema subset. | Faux-provider runs: a call then an answer; read-only calls run together and results keep model order; a call with effects runs alone; a cut reply runs no tools; the turn limit ends `budget` with no extra call; steering lands after the batch; abort keeps results that report in the grace window. Property tests over random runs: every call has exactly one result, ids are unique, and every prefix of the entries resumes to a provider-valid transcript ending `interrupted`. A live multi-round run against qwen3 8B in Ollama. |
| **E3** `june-runtime` | Ordered driver and one task checkpoint first. Then JSONL journal with one writer and torn-tail repair, `Env` and journal ports, the receipt-before-send gate, and one active owner per conversation. Protocol v1 projects committed items and resumes by sequence. Receipts v2 keep metadata, a per-item salted payload binding and tombstones. Journal text lives in deletable segments. | Failed append stops dispatch. Crash recovery shows committed items, reconciles or surfaces uncertain writes, and repeats no turn. Fake receivers see receipts before requests. Erasing payloads preserves verification, including v1 chains. |
| **E4** Context and tools | Wire stable-prefix measurements, model context/output caps, usage and money limits, and provenance-aware foreground compaction. Integrate one named MCP server through the kernel. Run the bounded tool scripting VM through the same dispatcher. | A compacted run keeps pinned rules, approvals and source references. A synthetic agenda server proves scoped discovery, validated dispatch, receipts and refusal. Scripts can organise results under fuel and call limits. Compare total cost, cache use and time per verified result. |
| **E5** Telegram | Bot API long polling through the egress gate; owner pairing with a one-time code; text in and out; the pairing message says June is an AI and that bot chats are not end-to-end encrypted; reply routing to the origin chat. Needs the bot token, which comes later. | A paired owner talks to June from the phone; a stranger gets nothing and is logged; every message is a receipt labelled not end-to-end encrypted. |
| **E6** Routines | Scheduler on a simulated clock (at, every, cron with time zone; jitter, expiry, no catch-up); events; deterministic pre-check; typed outcomes; attention budget; launchd agent. | A simulated quiet week makes zero model calls; one fire per slot after a crash; quiet hours hold. |
| **E7** Sandbox v0 | Lab 010: VM, recording proxy, mail fake; the four first targets in [alignment.md](docs/alignment.md). | Each target has a run with counts in `lab/private/sandbox-runs/` and a register update. |

After E7, the daily-life phase: day page, habits, food, calendar and health
connectors, outbox, recall, consolidation, model router. Planned from
sandbox evidence.

### Desk

| Slice | Work | Done when |
| --- | --- | --- |
| **U0** Renderer and screen | The renderer: egui with egui-wgpu (as in Confustudio and Ludwig; a large dependency graph that needs approval; the light and the screen styles need custom wgpu passes) or our own winit and softbuffer renderer (lab 011: 464 KiB, own widgets). Then a pure `june-screen` crate (the catalog, the layout solver, the light's expression engine) and `crates/june-desk`. June presents as a plain machine: one clean full-screen stage holds the work, and a thin rail of small cells holds the instruments (the light, a readout, held items) and the display and playful controls. June splits the stage once when a task needs it; dense layouts only on request. Templates per task kind keep the person's adjustments; the instruments emulate display physics (`research/screen-division/`). A spike on the chosen renderer measures idle CPU and battery first. | The founder approves the look on a real screen; idle CPU is zero when the desk is hidden or settled; focus is the default layout; the solver tiles the grid exactly and keeps every minimum on all fixtures; the dependency cost is recorded in [rust.md](docs/rust.md). |
| **U1** Conversation | The desk attaches to or starts the daemon and speaks protocol v1: streaming items, tool cards from `details`, steer and stop, the receipts drawer; a first-run notice and a persistent AI marker (Art. 50(1)); a visible thinking state, since local reasoning models can think for a minute before the first word (qwen3 8B, 2026-12-12). Before E3 lands it runs against recorded event streams. | A faux-provider run with tools renders end to end; a reconnect resumes without gaps. |
| **U2** Memory and skills | View and edit `me/`; the skills drawer; the usage meter. | An edit on the desk is what the next turn loads. |
| **U3** Setup | Models and keys, Telegram pairing, routines list and budgets. | A new user reaches a first answer and a paired phone without a terminal. |
| **U4** Desk scene (parked) | Parked by the founder on 2026-12-13, kept for later: the lab 014 scene around the screen (a room relit by the real sun, the monitor casing, the residents), drawn by `june-desk`. | The founder reopens it; no code before then. |

## Invariants

These hold in every slice and are tested where they live.

- **Receipt before send.** Every outbound request is recorded before its
  bytes leave; a failed receipt means no request. The chain verifies.
- **Saved means durable.** Nothing is shown as saved before it is on disk.
  A crash loses at most the last second of streaming text and never repeats
  a turn.
- **The vault is the user's.** Markdown and receipts are authoritative and
  stay readable; existing threads, ids and receipt hashes keep working.
  SQLite and `.june/` can be deleted and rebuilt.
- **No idle burn.** Nothing calls a model without an event or a user action,
  and a pre-check decides first.
- **Keys stay secret.** Never in files, prompts, receipts, logs or process
  arguments.
- **Untrusted stays marked.** Mail, web, messages and imports enter as data
  and keep their provenance through summaries and memory.

## Product decisions

- **Local first.** June runs on the user's Mac; no accounts, hosted
  inference or telemetry. Telegram is a channel the user opts into.
- **Bring your own models.** A local model or the user's API keys. Official
  provider routes only (lab 007).
- **Background work is allowed only by events and budgets.** The 2026-11
  rule "no background agents" is replaced by routines with pre-checks,
  budgets and quiet hours.
- **Full capability first, locks from evidence.** Every seam is in the
  [alignment register](docs/alignment.md); locks turn on after sandbox runs.
- **General audience.** Students and young professionals building healthy
  routines around busy agendas. Coding is one skill pack among many.
- **Reusable engine and independent specialist hosts.** June coordinates
  the work. Ludwig and Confustudio supply their own tools, approvals,
  document authority and deterministic workflows. Qualify reuse of the
  pure crates in the lab and keep the client protocol available as a
  separate integration path.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12).
- **HTTPS with rustls and ring** (2026-12-12).
- **Development models:** the local Ollama models
  (lab 013): qwen3 8B for reliable tool
  calls, qwen3-coder 30B for speed, llama3.2 3B as the sloppy-argument
  target. The Anthropic key comes later.
- **Open source first.** June is an open-source project; the business model
  waits (2026-12-12).
- **Health stays non-medical.** One wellbeing purpose stated everywhere; no
  diagnosis, mood or disease scoring, meditation as therapy, or emotions
  inferred from wearables. The most medical word June uses is the
  self-check command `june doctor` (2026-12-12).
- **Default tools, skill packs and loading modes** are chosen with the
  founder. The engine can exercise its mechanisms with synthetic tools,
  explicit skills and a bounded host before picking what ships.

## Gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo deny check
node --test tools/
node tools/privacy-check.mjs
```

CI runs the same on macOS, Linux and Windows, on the toolchain pinned in
`rust-toolchain.toml`, so local and CI lints match. A toolchain bump is its
own commit. Watch the CI run after every push before calling a slice done.

## Open questions for the founder

1. Renderer (U0): egui with egui-wgpu (matches the sister apps; the light
   and screen styles need custom wgpu passes; approves a large dependency
   graph) or the lab 011 renderer
   (`cargo run --release --manifest-path lab/011-desk-renderer/Cargo.toml`;
   winit and softbuffer, our own widgets).
2. Health wording: "otherwise we should look for chip's medical wording".
   Which product's wording did "chip's" mean?
3. Production loop defaults: choose the turn limit, abort grace, and retry
   policy after measuring fixture rounds and host cancellation. E3 uses
   explicit fixture limits and tests that each actual send has a receipt.
4. The first benchmark: synthetic routines come first (2026-12-14). Later,
   five tasks you actually repeat in life and work, each with how often,
   which apps or data it touches, and what "done" means. Real data stays
   in `lab/private/`; tests use synthetic copies.
5. Answered 2026-12-14: chat-first, with an optional task on a thread.
6. Autonomy: once you approve a procedure, may June run it unattended up to
   the outbox, with you approving only what leaves the Mac?
7. Answered 2026-12-15: the retrospective is folded into the session
   review; its changes are the single sequence above and the per-commit
   journal budget.
8. Screen division (`research/screen-division/`): are the stage panes and
   rail cells enough for your tasks, and which playful controls do you
   want; the rail along the bottom or a side; does June announce a new
   layout or just make it; the light's colour (a warm black-body range,
   not HAL's red) and whether it ever grows beyond the rail lamp.
9. Instruction graph (`research/harness-workshop/r3-instruction-graph.md`):
   linked Markdown nodes from core to task, model overlays, and tests that
   prune rules a newer model no longer needs. The format is answered
   (2026-12-14: `SKILL.md` plus `node.json`). Who writes library nodes?
10. Mail and models (round 2): may a cloud model ever read mail? May June
    pull qwen3.5:9b and gemma4:12b (6-8 GB each) and re-pull gemma4:e4b and
    e2b?

Waiting on the founder, later:

- The Anthropic key (`june key set anthropic`), which closes E1 with a
  real Anthropic turn.
- The Telegram bot token from BotFather, needed at E5.

Brainstorms the founder will lead, later:

- Tools, skills and loading modes.
- SQLite for recall (frozen until then).
- TLS crypto: ring stays; aws-lc-rs adds post-quantum key exchange
  (X25519MLKEM768) for 8 more packages and 0.5 MB, measured 2026-12-12.
- The business model (lab 003).
