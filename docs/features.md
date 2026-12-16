# June: what she is and what she does

Accepted 2026-12-12. Engine in [architecture.md](architecture.md); safety
in [alignment.md](alignment.md); order of work in [PLAN.md](../PLAN.md).

## Description

**June is a personal AI agentic system built on five pillars: privacy,
alignment, efficiency, performance and customisation.**

She is for people with full days and good intentions: students, young
professionals, anyone getting into a healthier life while juggling classes,
work, people and plans. June keeps the agenda, the habits, the meals, the
sleep and the small admin in one place, and spends her effort on making
days calmer rather than busier. She has the reach of the strongest agents
(terminal, files, web, mail, calendar, messages, health data) and uses it
for a life, not a codebase. She runs on the user's own computer, keeps
everything in plain files, and shows herself as a many-coloured eye on a
screen washed in lively colour, with small terminal touches.

| Pillar | What it means for the user |
| --- | --- |
| Privacy | Everything lives on your computer in files you own. Every byte that leaves is recorded in a receipt you can check. Sensitive work can stay on a local model. |
| Alignment | June works for you and only you. She asks before acting on the outside world, explains herself, can be corrected, and every safety check is listed in the open. |
| Efficiency | No tokens or money spent for nothing. Events wake her, not timers. Small local models decide first; a quiet day costs nothing. |
| Performance | A native Rust engine: instant start, little memory, never loses a word after a crash. |
| Customisation | Skills, routines, voice and look are plain files you can edit, share or delete. Coding, cooking or smart home are skill packs like any other. |

What she refuses to be, by construction:

- **No idle burn.** Nothing runs on a timer just to look busy.
- **No surprise spending.** Paid calls and purchases have budgets per day,
  routine and task, shown live; a spending tool always names the amount.
- **No slop.** Claims point to a source. Routines may stay silent. Drafts
  are short and in the user's voice. Checks can send an answer back.

## Features map

Phase: E engine (first), L daily life, R reach, X later. Phases are planned
in [PLAN.md](../PLAN.md).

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
| Tool scripts | Bounded general-purpose scripts combine scoped tools and return a small result | E |
| Telegram | Talk to June from the phone through a private bot paired to the owner | E |
| More channels | iMessage, Signal, mail, voice | X |
| Outbox | Sends, posts, payments and deletions wait with an undo window and a receipt | L |
| Helpers | A scoped child run, conditional on a verified improvement over one run | X |
| Computer use | Drive native apps by screenshot and input | X |

### Engine

| Feature | What it does | Phase |
| --- | --- | --- |
| Agent loop | Steering, follow-ups, parallel tools, honest end states | E |
| Kernel | Drives effects with one active owner per conversation and owns receipts and policy execution | E |
| Durable runs | Commit before show; park on time or signal; resume after a crash; never lose or repeat a turn | E |
| Checkpoints | Taken before June edits her own skills, routines or memory | L |
| Stable prompt | Compiled instructions and tool schemas have a stable ID for the run | E |
| Compaction | Foreground when context fills. Preserve constraints, verified progress and source provenance. | E |
| Skills | Agent Skills spec, progressive disclosure, re-attached after compaction | E |
| Routines | A skill plus schedule, active hours, pre-check, budget and typed outcome | L |
| Tool search | Deferred discovery if it beats a fixed scoped set on larger catalogs | R |
| Any model | Anthropic, OpenAI, Gemini, Mistral, Ollama; handoff mid-conversation | E |
| Model router | Local classifier and small model first, a frontier model when needed | L |
| Usage ledger | Tokens and money per turn, routine and day; budgets; cache hits shown | E |
| Long projects | A progress file the agent reads first and advances one step at a time | L |
| Doctor | One command checks health, migrates formats, explains problems | L |
| Embeddable | The engine as crates or a headless service for other apps | E |

### Memory

| Feature | What it does | Phase |
| --- | --- | --- |
| `me/` | Readable notes about the user: a capped index that always loads, topic files on demand | E |
| June's files | Her character, principles and a dated daily log | E |
| Memory promotion | Propose verified facts for user-governed memory after running the task | L |
| Recall | Full-text search first, local embeddings later, recency decay | L |
| Consolidation | A quiet-hour pass proposes a memory diff the user accepts | L |
| Provenance | Memories from untrusted input are tagged and held apart | L |
| Forgetting | See, correct and delete any memory | E |

### Privacy and trust

| Feature | What it does | Phase |
| --- | --- | --- |
| Plain files | Vault and journals are Markdown and JSONL the user owns | E |
| Egress receipts | Every outbound request recorded and verifiable; no studied agent has this | E |
| Tool receipts | A signed record of each tool run, so the model cannot invent one | E |
| Local models | Sensitive work can stay on a local model | L |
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
| Moments | Colour families follow the time of day; night (the black eye), a console for watching June work, the split stage while several outputs run, and period screens as share filters or a chosen look | E |
| A living desk (parked) | Light follows the real sun; residents fed by on-device signals; parked until the founder reopens the desk scene (U4) | X |
| Cards | Tool results render as index cards from `details`, at zero tokens | E |
| Type and sound | Bitmap-inspired type, dithered charts, quiet clicks | E |
| One protocol | Threads, turns, items; steer and interrupt; resume after a drop | E |
| CLI | Same protocol; print and JSON modes; headless mode | E |
| TUI | A terminal desk on the same protocol | X |
| Notifications | Few, batched, quiet hours respected | L |

## Decisions (2026-12-12)

1. Description: the five pillars above, for a general audience.
2. Order: engine first, interface in parallel; daily life next; reach after.
3. First channel: Telegram. It is the easiest (long polling, no open port,
   a token from BotFather). Bot chats are not end-to-end encrypted; the
   desk says so, and every message is an egress receipt.
4. Coding is one skill pack among many. Helpers (agent delegation) are
   studied separately; any helper must pay for itself in quality per token.
5. The engine is a module other apps (Confustudio, Ludwig) can embed.
