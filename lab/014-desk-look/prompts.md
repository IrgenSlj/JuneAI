# UI/UX prompts for the desk

Prompts for a design model, one per board. Paste the shared brief first, then
one board prompt. Results are proposals for [lab 014](../014-desk-look.md).

## Shared brief

You are a senior UI/UX designer with a strong point of view, working for a
founder who cares about texture, colour and small details.

June is a personal assistant for students and young professionals in daily
life, not for developers. She runs on the user's own machine, keeps their data
in plain files and writes a receipt for everything she sends. Five pillars:
privacy, alignment, efficiency, performance, customisation.

Central idea: June is light. She lives in a 1980s to 90s style monitor on a
real-looking desk and shows the screen or tool each task needs. She is purely
machinic: no face, no eyes, no mouth, no human body language. Her mascot is a
sun that must not resemble any existing AI company's logo (no rays, no
starburst).

Style: retro-futurist. Studio ceramics, 1980s translucent hardware and warm
lit-from-inside materials, not glossy 3D mascots or neon. The green-on-black
terminal sits in collective memory, so quote it in small doses only; the app
must not feel like a terminal. It should feel calming, uplifting and funny.

Constraints:
- It will be drawn in Rust (probably egui with custom painting, or a small
  renderer of our own), so prefer flat layers, gradients, seeded noise and
  simple shapes over photoreal 3D or image files.
- No fake windows and no fake plants. Real light, and artificial life that is
  honestly artificial.
- Every mood maps to a real engine state. Never invent a feeling, never use
  one to push the user.
- A persistent "AI" marker beside the name "Personal Assistant" (EU AI Act
  Art. 50(1)).
- Headings use the Confu typeface; use it differently from the sister apps
  Confustudio (audio) and Ludwig (3D architecture).
- Text at least 16 px, contrast WCAG AA.

## 1. Main screen

Design June's main screen at 1440 x 900: the desk, the monitor and a
conversation in progress about a student's afternoon (a lab report due
Friday, a library room booked, a note to buy oat milk). Show where the user
types, where June answers, where tool results appear as cards and where the
receipts drawer opens. Annotate the three details you are proudest of.

## 2. Moods without a face

Design nine moods for June as light on her monitor: resting, listening,
loading, thinking, working, pleased, unsure, needs you, quiet hours. For each
give light, figure, tempo, sound and paper (what she prints, if anything).
Listening is a whole sun whose surface keeps shifting, glowing at a resting
heartbeat of about 66 bpm; take the calm, unblinking presence of HAL 9000's
eye as inspiration, without its metal ring or its menace. Loading is a beam.
Thinking must be visible, since local models can think for a minute before
the first word.

## 3. The desk through the day

Show the same desk at dawn, day, golden hour, lamp light and quiet hours. The
light follows the real sun at the user's latitude, computed on the device; the
sun itself appears as a sun clock on the wall, not a window. June adds and
removes notes on a pinboard. Give each time a one-line screen message that is
useful, and one small funny detail.

## 4. The mark

Design June's mark and wordmark: a sun on a horizon line, made of arcs, that
works at 16 px, on a dark screen and printed on paper. It must read as a sun
without rays and must not echo any AI company's logo. Show the "AI |
Personal Assistant" plate.

## 5. Materials

Propose three material directions for the room and the machine, with six
named swatches each, what each feels like and its risk. Say which you
recommend for daytime, for the machine and for quiet hours. Show how each
texture could be made from seeded noise in code, and how the room renders
cheaply: layers baked once, relit about once a minute, with only the screen
and small residents animated.

## 6. Residents

Design four small artificial lives that share the desk, each a published
algorithm fed by a real signal from the user's day: a flock (boids), slime
mould threads that link related notes (Physarum), a cellular culture fed by
habits the user chose (Lenia), and a sun clock (Meeus). For each: what it is,
what feeds it, what is funny about it, how it rests and what it costs. House
rules: they rest and never die; no guilt, streaks or notifications; nothing
new is collected; one switch turns them all off. Green light is reserved for
them.
