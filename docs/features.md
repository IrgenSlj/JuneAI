# June: what it is and what it does

Product direction and future options. See [current status](../PLAN.md#status),
[architecture](architecture.md) and [safety checks](alignment.md).

## Description

**June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation.**

June is for students, young professionals and anyone balancing work,
people and everyday routines. The aim is to bring the agenda, meals,
habits, sleep and small admin together on a native desk. The person
owns the files and can work offline with a local model.

| Pillar | What it means for the user |
| --- | --- |
| Privacy | Everything lives on your computer in files you own. Check which requests left the device using receipts that keep the contents private. Sensitive work can stay on a local model. |
| Alignment | June works for you and only you. It asks before acting on the outside world, explains itself, can be corrected, and every safety check is listed in the open. |
| Efficiency | No tokens or money spent for nothing. Events and schedules run cheap pre-checks. A quiet day needs no model calls. |
| Performance | The Rust engine starts quickly and recovers saved work after a crash. |
| Customisation | Skills, routines, voice and look are plain files you can edit, share or delete. Coding, cooking or smart home are skill packs like any other. |

What it refuses to be, by construction:

- **No idle burn.** Nothing runs on a timer just to look busy.
- **No surprise spending.** Paid calls and purchases have budgets per day,
  routine and task, shown live; a spending tool always names the amount.
- **No slop.** Claims point to a source. Routines may stay silent. Drafts
  are short and in the user's voice. Checks can send an answer back.

## One June, different ways of working

A daily planning profile can use the calendars the person has approved.
A study profile can limit the same brief to classes. June keeps the
conversation visible and explains when a task starts with fresh context.
Changing the style or display leaves permissions alone. See the
[profile contract](harness-development.md#agent-profiles).

| What the person can do | What the engine must provide |
| --- | --- |
| Inspect a plan | Show the selected sources, destination, tools and budget before execution. |
| Steer or stop | Accept a command for the active task and report what actually finished. |
| Verify a claim | Link an answer to a source or a confirmed host result. Distinguish a proposal from an action. |
| Approve or decline | Show the exact change. Ask again if the target or proposal changes. |
| Correct, remember or forget | Preserve edits, request consent for durable memory and invalidate obsolete evidence. |
| Reconnect or undo | Restore committed items and pending decisions. Use the owning application's undo when available. |

## Features map

E means engine, L daily life, R reach and X later options. These are
planning groups. [PLAN.md](../PLAN.md#next-in-order) sets the work order.

### Days

| Feature | What it does | Phase |
| --- | --- | --- |
| Agenda | Classes, shifts, deadlines and plans in one calendar view; conflicts flagged | L |
| Day page | One page a day: plan, log, reflection, written together | L |
| Morning and evening | A short brief at wake and a reflection at night; both skippable | L |
| Study and deadlines | Exams, assignments and projects broken into steps with reminders that respect focus time | L |
| Errands and admin | Bills, renewals, forms and bookings, with spending rules | R |
| Reminders | At a time, at a place, or when something happens | L |
| Attention budget | A daily allowance of interruptions; quiet hours hold | E |

### Health and balance

| Feature | What it does | Phase |
| --- | --- | --- |
| Habits | Tracked kindly: no streaks, no guilt, trends over weeks | L |
| Food | Meals from a photo or a sentence; patterns, recipes and shopping lists, not calorie policing | L |
| Sleep and movement | Sleep, steps and workouts from Apple Health and wearable exports | R |
| Meditation and breath | Guided sessions and a timer; no gamification | L |
| Balance | A weekly look at time across study or work, people, body and rest | L |
| Check-ins | Short mood and energy notes, only if the user wants them | L |

### People and mind

| Feature | What it does | Phase |
| --- | --- | --- |
| People | Who matters, last contact, birthdays, what they care about | L |
| Research | Multi-source study with citations saved to notes | L |
| Writing partner | Edits in the user's voice; never writes for publication unasked | L |
| Reading and ideas | Highlights, notes and links between ideas | R |
| Decisions | A decision log with reasons, revisited on schedule | R |
| Imported history | Past AI conversations searchable and citable | E |

### Skill packs

All the same size and weight; none is the default.

| Pack | Examples | Phase |
| --- | --- | --- |
| Kitchen | Recipes from what is in the fridge, meal plans, shopping lists | L |
| Study | Flashcards, exam plans, reading summaries | L |
| Fitness | Plans, logs, recovery days | L |
| Money | Budgets, subscriptions, shared costs | R |
| Home | Smart-home control (Alexa, HomeKit, Home Assistant) | R |
| Travel | Plans, bookings, packing lists | R |
| Code | Small scripts and automations for the user's own setup | R |

### Agency

| Feature | What it does | Phase |
| --- | --- | --- |
| Terminal and files | Shell, files and processes through the `Env` port | E |
| Web | Search and read the web; act on pages in an isolated browser later | R |
| Connectors | Calendar, mail, contacts, health, files synced to local copies June reads offline; changes wake routines | L-R |
| MCP client | Configured servers supply scoped tools through the same dispatcher | E |
| Door for other programs | `june mcp`: another AI program on this computer uses June's tools under June's rules, while the person has it open | E |
| Tool scripts | Bounded general-purpose scripts combine scoped tools and return a small result | E |
| Telegram | First external messaging channel, paired to the owner and scheduled [last](../PLAN.md#last) | X |
| More channels | iMessage, Signal, mail, voice | X |
| Outbox | Hold sends, posts, payments and deletions for human release. Offer cancellation and track the result. | L |
| Helpers | A scoped child run, conditional on a verified improvement over one run | X |
| Computer use | Drive native apps by screenshot and input | X |

### Engine

| Feature | What it does | Phase |
| --- | --- | --- |
| Agent profiles | Different styles and permitted sources for one assistant, with scoped continuation | E |
| Agent loop | Steering, follow-ups, ordered batches and explicit outcomes. Parallel reads when measured. | E |
| Kernel | Drives effects with one active owner per conversation and owns receipts and policy execution | E |
| Durable runs | Distinguish drafts from saved items. Recover committed work and reconcile uncertain actions before retrying. | E |
| Checkpoints | Save a restore point before installing an approved edit to skills, routines or memory | L |
| Stable prompt | Compiled instructions and tool schemas have a stable ID for the run | E |
| Compaction | Foreground when context fills. Preserve constraints, verified progress and source provenance. | E |
| Skills | Agent Skills spec, progressive disclosure, re-attached after compaction | E |
| Routines | An approved procedure with an event or schedule, active hours, pre-check, budget and typed outcome | E–L |
| Tool search | Deferred discovery if it beats a fixed scoped set on larger catalogs | R |
| Model choice | Switch supported models between tasks after checking history and destination. Extend provider coverage as needed. | E–R |
| Model router | Prefer local decisions. Choose a remote route only within explicit permissions and limits. | L |
| Usage ledger | Tokens and money per turn, routine and day; budgets; cache hits shown | E |
| Long projects | A progress file the agent reads first and advances one step at a time | L |
| Doctor | One command checks health, migrates formats, explains problems | L |
| Embeddable | The engine as crates or a headless service for other apps | E |

### Memory

| Feature | What it does | Phase |
| --- | --- | --- |
| `me/` | Readable notes about the user: load permitted index entries and topic files on demand | L |
| June's files | Its character, principles and a dated daily log | E |
| Memory promotion | Propose verified facts for user-governed memory after running the task | L |
| Recall | Full-text search first, local embeddings later, recency decay | L |
| Consolidation | A quiet-hour pass proposes a memory diff the user accepts | L |
| Provenance | Memories from untrusted input are tagged and held apart | L |
| Forgetting | See, correct and delete any memory | E |

### Privacy and trust

| Feature | What it does | Phase |
| --- | --- | --- |
| Plain files | Vault and journals are Markdown and JSONL the user owns | E |
| Egress receipts | Record each outbound attempt before sending and verify the chain | E |
| Tool evidence | Verify committed calls and results against host evidence. Add signed receipts if an independent consumer needs proof. | E–R |
| Local models | Sensitive work can stay on a local model | E |
| Untrusted wrapping | Mail, web and messages enter the prompt marked as data | E |
| No open port | Loopback only, with a per-launch token | E |
| Local skills | Skills come from files the user placed; no remote registry | E |
| Labels | Origin, trust and sensitivity on every piece of data | R |
| Placeholders | Names and numbers swapped before a remote model sees them, restored locally | R |
| Safety locks | Added from sandbox findings, listed in [alignment.md](alignment.md) | after sandbox |

### Interface

| Feature | What it does | Phase |
| --- | --- | --- |
| The desk | A native Rust screen: a stage for what the task needs and a rail of tiles (calendar, eye, held, outside and the person's cells) that June places on any edge, with one undo | E |
| The eye | June's eye shows eleven states, each a real loop state; its housing and blades take the colour of what lies behind it and only the iris carries colour; never a feeling without a state, never to push | E |
| Moments | White or charcoal as the computer is, or colour families by the time of day; night (the black eye), a console for watching June work, the split stage while several outputs run, and period screens as share filters or a chosen look | E |
| A living desk (parked) | Light follows the real sun; residents fed by on-device signals; parked until the founder reopens the desk scene (U4) | X |
| Cards | Tool results render as index cards from `details`, at zero tokens | E |
| Type and sound | Bitmap-inspired type, dithered charts, quiet clicks | E |
| One protocol | Threads, turns, items; steer and interrupt; resume after a drop | E |
| CLI | Same protocol; print and JSON modes; headless mode | E |
| TUI | A terminal desk on the same protocol | X |
| Notifications | Few, batched, quiet hours respected | L |

## Product decisions

[Decisions](decisions.md#product-decisions) records what the founder decided.
Keep coding as one skill pack among many. A paired Telegram bot uses long
polling. Explain its privacy limits at pairing. The [later options](decisions.md#when-to-revisit)
cover delegation, extensibility and reuse by independent hosts.
