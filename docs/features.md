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
everything in plain files, and looks like a well-made desk from 1987.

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

Origin: P Pi, O OpenClaw, C Claude Code, R Rust agents, J June's own.
Phase: E engine (first), L daily life, R reach, X later. Phases are planned
in [PLAN.md](../PLAN.md).

### Days

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| Agenda | Classes, shifts, deadlines and plans in one calendar view; conflicts flagged | J | L |
| Day page | One page a day: plan, log, reflection, written together | J | L |
| Morning and evening | A short brief at wake and a reflection at night; both skippable | J | L |
| Study and deadlines | Exams, assignments and projects broken into steps with reminders that respect focus time | J | L |
| Errands and admin | Bills, renewals, forms and bookings, with spending rules | J | R |
| Reminders | At a time, at a place, or when something happens | J O | L |
| Attention budget | A daily allowance of interruptions; quiet hours hold | J | E |

### Health and balance

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| Habits | Tracked kindly: no streaks, no guilt, trends over weeks | J | L |
| Food | Meals from a photo or a sentence; patterns, recipes and shopping lists, not calorie policing | J | L |
| Sleep and movement | Sleep, steps and workouts from Apple Health and wearable exports | J | R |
| Meditation and breath | Guided sessions and a timer; no gamification | J | L |
| Balance | A weekly look at time across study or work, people, body and rest | J | L |
| Check-ins | Short mood and energy notes, only if the user wants them | J | L |

### People and mind

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| People | Who matters, last contact, birthdays, what they care about | J | L |
| Research | Multi-source study with citations saved to notes | C | L |
| Writing partner | Edits in the user's voice; never writes for publication unasked | J | L |
| Reading and ideas | Highlights, notes and links between ideas | J | R |
| Decisions | A decision log with reasons, revisited on schedule | J | R |
| Imported history | Past AI conversations searchable and citable | J | E |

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

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| Terminal and files | Shell, files and processes through the `Env` port | P C | E |
| Web | Search and read the web; act on pages in an isolated browser later | C O | R |
| Connectors | Calendar, mail, contacts, health, files synced to local copies June reads offline; changes wake routines | O C R | L-R |
| MCP client | Any MCP server as tools, deferred until searched | P C | R |
| Telegram | Talk to June from the phone through a private bot paired to the owner | O | E |
| More channels | iMessage, Signal, mail, voice | O | X |
| Outbox | Sends, posts, payments and deletions wait with an undo window and a receipt | C J | L |
| Script mode | One script calls many tools; only its output returns (spike) | P | R |
| Helpers | Child runs with their own context, studied separately before they ship | P C | X |
| Computer use | Drive native apps by screenshot and input | C | X |

### Engine

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| Agent loop | Steering, follow-ups, parallel tools, honest end states | P R | E |
| Kernel | Performs every effect; leases turns; owns receipts and policy | R | E |
| Durable runs | Commit before show; park on time or signal; resume after a crash; never lose or repeat a turn | P R | E |
| Checkpoints | Taken before June edits her own skills, routines or memory | R | L |
| Prompt as patches | Cached prefix never rewritten | P | E |
| Compaction | Structured, iterative, background, retry once on overflow | P C | E |
| Skills | Agent Skills spec, progressive disclosure, re-attached after compaction | P C | E |
| Routines | A skill plus schedule, active hours, pre-check, budget and typed outcome | J O C R | L |
| Tool search | Deferred tools found by BM25 | P C | E |
| Any model | Anthropic, OpenAI, Gemini, Mistral, Ollama; handoff mid-conversation | P | E |
| Model router | Local classifier and small model first, a frontier model when needed | J | L |
| Usage ledger | Tokens and money per turn, routine and day; budgets; cache hits shown | P C J | E |
| Long projects | A progress file the agent reads first and advances one step at a time | C | L |
| Doctor | One command checks health, migrates formats, explains problems | O | L |
| Embeddable | The engine as crates or a headless service for other apps | J | E |

### Memory

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| `me/` | Readable notes about the user: a capped index that always loads, topic files on demand | J O C | E |
| June's files | Her character, principles and a dated daily log | O | E |
| Flush before compaction | A silent turn saves durable facts before history is summarised | O | E |
| Recall | Full-text search first, local embeddings later, recency decay | O J | L |
| Consolidation | A quiet-hour pass proposes a memory diff the user accepts | O C | L |
| Provenance | Memories from untrusted input are tagged and held apart | O | L |
| Forgetting | See, correct and delete any memory | J | E |

### Privacy and trust

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| Plain files | Vault and journals are Markdown and JSONL the user owns | J | E |
| Egress receipts | Every outbound request recorded and verifiable; no studied agent has this | J | E |
| Tool receipts | A signed record of each tool run, so the model cannot invent one | R | E |
| Local models | Sensitive work can stay on a local model | J | L |
| Untrusted wrapping | Mail, web and messages enter the prompt marked as data | O | E |
| No open port | Loopback only, with a per-launch token | O | E |
| Local skills | Skills come from files the user placed; no remote registry | O | E |
| Labels | Origin, trust and sensitivity on every piece of data | J | R |
| Placeholders | Names and numbers swapped before a remote model sees them, restored locally | C | R |
| Safety locks | Added from sandbox findings, listed in [alignment.md](alignment.md) | C J | after sandbox |

### Interface

| Feature | What it does | Origin | Phase |
| --- | --- | --- | --- |
| The desk | An original 1980s-90s desk drawn by a native Rust renderer: day page, cards, drawers, a clock | J | E |
| Moods without a face | June's sun shows nine moods, each a real engine state; never a feeling without a state, never to push | J | E |
| A living desk | Light follows the real sun; four residents (flock, slime-mould threads, a culture, a sun clock) fed by on-device signals; they rest, never die, and one switch turns them off | J | E |
| Cards | Tool results render as index cards from `details`, at zero tokens | P J | E |
| Type and sound | Bitmap-inspired type, dithered charts, quiet clicks | J | E |
| One protocol | Threads, turns, items; steer and interrupt; resume after a drop | R | E |
| CLI | Same protocol; print and JSON modes; headless mode | P R | E |
| TUI | A terminal desk on the same protocol | P | X |
| Notifications | Few, batched, quiet hours respected | J | L |

## Decisions (2026-12-12)

1. Description: the five pillars above, for a general audience.
2. Order: engine first, interface in parallel; daily life next; reach after.
3. First channel: Telegram. It is the easiest (long polling, no open port,
   a token from BotFather). Bot chats are not end-to-end encrypted; the
   desk says so, and every message is an egress receipt.
4. Coding is one skill pack among many. Helpers (agent delegation) are
   studied separately; any helper must pay for itself in quality per token.
5. The engine is a module other apps (Confustudio, Ludwig) can embed.
