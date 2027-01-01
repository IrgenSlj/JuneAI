# Decisions

What holds in every step, what the founder decided, and when to look at an option again. The
order of work is in the [plan](../PLAN.md).

## Invariants

These hold in every slice and are tested where they live.

- **Receipt before send.** Every outbound request is recorded before its
  bytes leave; a failed receipt means no request. The chain verifies.
- **Saved means durable.** Nothing is shown as saved before it is on disk.
  Live text is provisional. Recover committed work without repeating a
  turn or blindly retrying a mutation. Bound lost draft text to one second
  when draft persistence is introduced.
- **The vault is the user's.** Markdown and receipts are authoritative and
  stay readable; existing threads, ids and receipt hashes keep working.
  SQLite and `.june/` can be deleted and rebuilt.
- **No idle burn.** Nothing calls a model without an event or a user action,
  and a pre-check decides first.
- **Keys stay secret.** Never in files, prompts, receipts, logs or process
  arguments.
- **Authority only narrows.** A profile, a skill, a routine or a delegated
  task cannot grant access. Check current permissions for each effect and
  for reuse of prior evidence. A prompt ID is never an access decision.
- **Untrusted stays marked.** Mail, web, messages and imports enter as data
  and keep their provenance through summaries and memory.

## Product decisions

- **One assistant, multiple profiles** (founder, 2026-12-18). One June, one
  conversation owner, one reusable engine. June owns the conversation. A profile can change style and narrow the scope of a
  procedure. The person controls memory and outside actions. See the
  [harness contract](harness-development.md#agent-profiles).
- **One spine job** (owner, 2026-12-22). Each next slice carries the synthetic
  morning brief end to end. It tests the engine; it is not a release.
- **Local first.** June runs on the user's Mac without a June account,
  hosted June inference or telemetry. External channels are opt-in.
- **Bring your own models.** A local model or the user's API keys. Official
  provider routes only (lab 007).
- **Background work is allowed only by events and budgets.** Approved routines
  run within pre-checks, budgets and quiet hours.
- **Approved procedures run unattended up to the outbox** (founder,
  2026-12-16). Once the person approves a procedure, June runs it alone;
  whatever it would send, post, pay or delete outside June waits in the
  outbox for the person.
- **Sandbox first for new risks.** Exercise full capabilities with fakes.
  Keep existing checks in force and use the [register](alignment.md)
  to track additional protections before exposing real resources.
- **General audience.** Students and young professionals building healthy
  routines around busy agendas. Coding is one skill pack among many.
- **Reusable engine and independent specialist hosts.** June coordinates
  the work. Ludwig and Confustudio supply their own tools, approvals,
  document authority and deterministic workflows. Qualify reuse of the
  pure crates in the lab and keep the client protocol available as a
  separate integration path. Ask before pushing to either repository.
- **Native desk.** The desk is a Rust program, not a web page (2026-12-12),
  drawn with egui and egui-wgpu, as in the sister apps (2026-12-16).
- **The look** (founder, 2026-12-16 and 17; values in
  [the desk](desk.md)). White in the computer's bright mode and charcoal, the
  soft dark of a terminal, in its dark one, by default (2026-12-30); lively colour is a choice, and terminal
  looks are moments. The whole eye takes the colour of its ground and
  only the iris carries colour and state, warm by default. The merge changes
  colour, never mechanism: controls, housing, seven blades and heptagonal
  aperture keep working down to 54 px, and below that the eye becomes the logo's
  sun. Period screens and basic terminal displays keep their own colours. The
  dawn and dusk sun stays a dark iris, and daytime irises stay dark rings, since
  a glowing one fails 3:1 there. Text keeps WCAG 4.5:1, large text and graphics
  3:1, checked by a test.
- **June arranges the screen** (founder, 2026-12-16). It places the rail and
  changes a layout without asking, with a visible cue; one key or tap puts it
  back.
- **Platform defaults for small UI choices** (founder, 2026-12-16): keys,
  timings, default sides and themes follow common practice until the founder's
  UI studies.
- **HTTPS with rustls and ring** (2026-12-12).
- **Local models** (founder, 2026-12-24). June offers the best two or three free ones that
  leave the computer half its memory, ranked by her own tests; `local.rs` holds the table.
  `gemma4:e4b` is the default where it fits; a model already chosen stays.
  Keep other models as comparison and failure cases when they fit the
  machine. The Anthropic key comes later.
- **No SDK** (founder, 2026-12-22). Other apps use the client protocol.
- **Open source first.** June is an open-source project; the business model
  waits (2026-12-12).
- **Health stays non-medical.** One wellbeing purpose stated everywhere; no
  diagnosis, mood or disease scoring, meditation as therapy, or emotions
  inferred from wearables. The most medical word June uses is the
  self-check command `june doctor` (2026-12-12).
- **June speaks of itself as a machine** (founder, 2026-12-22). June's CPU,
  model, memory and journal, never its heart, brain or feelings.
- **The room moves the screen, a mood never does** (founder, 2026-12-22).
  The screen may react to the person's words, the time, how bright or loud
  the room is, and June's own state. Sensors are off until the person
  switches them on, show that they are on, work on the device and keep no
  recording. June guesses no emotion from a face, a voice or a pulse.
- **Safety, then truth, then the person** (founder, 2026-12-22). In a
  conflict, avoiding harm and keeping the law come first. Next, June tells
  the truth, even when it is unwelcome. Then come the person's wishes,
  above anyone else's: no ads, no hidden interests, and their data goes to
  no one else without their approval.
- **Mail is read on the device** (founder, 2026-12-22). June may ask to send
  a named message to a cloud model, and shows exactly what would leave.
- **June speaks first at most three times a day**, and never between 22:00
  and 08:00 (founder, 2026-12-22). The person can change both, once there is a setting. A reminder the
  person set for a time rings at that time, also at night, and does not count
  among the three (founder, 2026-12-22).
- **June may open Ollama** (founder, 2026-12-22), only when the person presses
  "Open Ollama", never by itself. It is the one program June starts that it does
  not own.
- **Habits come first in daily life** (founder, 2026-12-22): the person
  types them in, June keeps count and reminds. No connector is needed. Notes
  and reminders follow, before connections (founder, 2026-12-22).
- **Default tools, skill packs and loading modes** are chosen with the
  founder. The engine can exercise its mechanisms with synthetic tools,
  explicit skills and a bounded host before picking what ships.

## When to revisit

These are options beyond the ordered slices. Keep experiments isolated
until a real use case and its acceptance test justify a change.

| Option | Revisit when |
| --- | --- |
| Scoped helpers or parallel reads | Isolation is needed for untrusted input or a private route, or independent reads improve verified results. Compare with one procedure. Reserve budget, pass cancellation and return evidence references. |
| Independent agent identities | A real job needs separate ownership of memory, approvals, deletion and concurrent work. Bring those product choices to the founder first. |
| Profile files and editor | Two fixtures pass P2 and a user needs to edit or exchange settings. Start with versioned data referencing reviewed nodes. |
| Withdrawing a source | A person can withdraw an authorised source. Recheck the task's sources at each call, as tool grants are, and mark summaries that used it stale. |
| Tool discovery, richer extensions and transports | A larger catalog or named integration demonstrates a gap. Compare with fixed scoped tools, first-party Rust adapters and pinned MCP. |
| Model handoff during long jobs | A task boundary cannot serve the use case. Try a checkpoint and a fresh scoped task with compatible evidence. Keep one route per task. |
| Adaptive approval prompts | Repeated safe previews show a usability problem. Compare prompting rules by person, resource and operation. Preserve mandatory releases and denials. |
| Routine file | A person approves a routine outside tests. Name a reviewed procedure, its trigger and zone, route and profile; read the system zone. Variables such as `today` must follow the slot: today they are fixed when the routine is registered. A routine that waits for a change needs one for what it has already seen. The person also sets how often June may speak first and the quiet hours; research supports about three times a day. |
| Token estimate per route | Runs end `oversized` well before a provider's window. Measure bytes per token on each route and replace the three-byte estimate. |
| More crates or services | A second consumer needs an independent dependency graph, or a measured isolation or deployment need warrants a process boundary. |
| Encrypted replication or remote coordination | A second device requires it and ownership, conflicts and erasure have a tested design. Keep the local vault usable offline. |

The [feature map](features.md#features-map) retains longer-term
product ideas. A timing change does not cancel a feature.
