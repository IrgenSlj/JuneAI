# The desk

The window of June: `june-desk` draws, `june-screen` decides. What is still to build is in the
[plan](../PLAN.md#desk).

A native Rust client drawn with egui and egui-wgpu, no web engine. It
attaches to the running daemon, or starts one as a child and holds its
stdin open, so that daemon exits with it. `june serve` writes its port,
token and protocol to `endpoint.json` in June's config folder, readable by
its owner alone, and holds `endpoint.lock` beside it; a client believes the
file only while the lock is held, and waits while the lock is held with no
file: that daemon starts or ends. The desk's link is a thread with a
blocking HTTP client of its own: it passes on each event once and in order,
and when the stream is cut it looks for the daemon again and resumes after
the last event. `june-screen`'s `Conversation` turns the events into items.
The desk never calls a model or touches the vault: what it shows comes from protocol
v1, and what it changes goes back as a protocol call. `june-screen` holds
everything it decides (the eye, colour, layout); `june-desk` only draws.

The conversation is one column on the stage, at most 640 points wide, that
stays at its foot while words arrive. Only the blocks in view are laid out;
the rest are known by their height. It opens on the last 200 blocks, and a
step back adds 200 without moving the words in view. A tool call is one line
with its state, and its result under it folds to three rows. In a
reply bold, slanted words, headings, lists and code are drawn as such; a table
or a link stays as the model wrote it. What is copied reads as it is shown. A
sign that is open shows only once the reply is whole. Until the fonts
are chosen, the desk reads the platform's own: PT Sans and PT Mono on macOS.

The screen is a stage and a rail. The stage shows what the task needs:
mostly one clean view, split only while several outputs run. The rail is a
row of tiles along the bottom or top, or a column on a side; every tile has
the same grammar (a label, one value, one line, a dot where there is
meaning), and pane heads use it too. The eye has its own rail cell, or sits
in the stage corner nearest that cell or the centre.

| From the loop | On the desk |
| --- | --- |
| Cues | The eye's state: idle, listening, thinking, working (open tool calls), waiting on the person, held (count), error (code), quiet; a passed check shows confident for 0.9 s |
| Text items and live text | The conversation |
| Tool calls and results | Cards drawn from the result's `details` |
| Held items | A card in the conversation: Approve, Change (each word and number in a field) or Decline |
| Receipts | The receipts drawer, read from the log with `GET /api/receipts?thread={id}`, and the console. Protocol v1's `receipt` item stays unused: the log is the one record |
| Settings | One place for every choice of the person's, from a button at the foot. One list that scrolls, under tabs that stay in sight: a press on a tab leads to its part, and the tab of the part at the top is filled. In it: the background, how much of June's work shows, how long the answers are, the colours, moving or still, what June notes of the person, the calendar, the web search, the door for other programs, skills, tools of one's own and the June file, models and keys. How much shows is the daemon's `transparency`; whatever it is, a step that failed, waits for the person or can be undone shows |
| Layout proposals | Shown only after `june-screen`'s solver accepts them |
| News | The newest above the field, and how many more, with a button that opens its conversation in place of the open one; "Back" returns. It is seen once its conversation shows how it ended and nothing in it waits for the person |
| Notices | A line on the stage |
| The day | The bar: four cells along the rail beside the eye, always there (founder, 2026-12-31). Today: what comes next, or how many reminders to tick. Health: what the person did today. Agents: a visiting program, June's work in another conversation, or the next routine. Waiting for you: the changes to decide. A cell is quiet while it has nothing to say, and has a stronger edge and a dot when it wants the person. A press leads to its part of one page in place of the conversation, a second press back. With "Show my calendar" in the settings, the computer's own appointments stand among the reminders. Read with `GET /api/today`; a folded rail shows the eye alone |

Three eye inputs belong to the desk: typing shows listening, privacy is
the person closing the eye, and sleep the machine sleeping; sleep wins
over privacy, and privacy over typing. A confident moment they hide is
lost, and a catch-up replay never shows one. The eye never shows a state
the loop is not in.

June arranges the screen. Rules in `june-screen` pick the rail's edge from
the screen's shape and the content: the bottom by default; the leading
side for tall content or a screen wider than 2:1; the top when the
content's controls sit along its bottom. The stage keeps at least 80 × 24
cells; where no edge leaves that, the rail folds to the eye alone. June
moves the rail only when the content changes, never during input, at most
once every 2 minutes, and never off an edge the person pinned; a loop's
layout proposal passes the same rules. Each change shows a cue on the
rail's layout cell for 10 s; Cmd+Z or the cue undoes it, and the layout
history keeps it after the cue fades. These specifics are platform
defaults until the founder's UI studies.

June opens in white when the computer is in its bright mode and in charcoal, the
soft dark of a terminal, when it is dark, and changes with it (founder, 2026-12-30); colour is left to what
carries meaning: the eye, a held change, a state, and the red of the button that closes the door to other programs. Three palette families by
time of day (ceramic, smoked amber, observatory) are there to be chosen, with
text at WCAG 4.5:1 and graphics
at 3:1. Ink follows a lightness rule, secondary ink mixes toward its tile
as far as 4.5:1 allows, and the meaning colours (accent, accent 2, cool,
held, now) are fitted to each surface by lightness alone. The eye merges
with its ground: housing, blades and interior are lightness steps on the
ground's colour, and only the iris carries colour, at 3:1 against
everything it touches. Its hues stay between 47° and 328°, so it is never
red, and its chroma at 0.07 or as much as sRGB allows, so it is never
white. By default it is warm, its hues 47° to 100°: the states differ by
expression, and error's low chroma makes it the cream-white one; June may
choose the design file's green, teal and blue instead. Black (night), the console, the split stage and the period screens
are moments with a trigger. Only the eye and a showing cue animate, and
nothing does while the desk is hidden or settled.

