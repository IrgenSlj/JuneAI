# 014 What should the desk look like?

Status: design proposals 2026-12-12, revised once after the founder's notes.
The boards and a ten-slide consultant brief are private design files in the
founder's account; the prompts behind them are in
[014-desk-look/prompts.md](014-desk-look/prompts.md).

## Question

What look gives June a character that is machinic, not human, and calm,
uplifting and funny, on a desk that changes with the user's day, without a
face, a terminal look or fake windows and plants?

## Hypothesis

A retro monitor as June's body, a sun as her only figure, light as her only
emotional channel and small published algorithms as artificial life will read
as alive without a face. The room can be a 2.5D diorama of baked noise layers,
so only small areas move and idle CPU stays near zero between changes.

## Experiment

Wrote the UI/UX prompts, then drew six boards as an HTML canvas: main screen,
moods, the desk through the day, the mark, materials and residents. Rendered
each and reviewed it for overlaps, legibility and claims. The founder's notes
(2026-12-12) drove one revision:

- The old listening animation becomes loading: a beam.
- Listening becomes a whole sun whose surface keeps shifting, glowing at a
  resting heartbeat (66 bpm). HAL 9000's eye is the inspiration, without its
  ring; later, opt-in, the pulse follows the user's watch, read on device.
- Desk, monitor casing, background and objects redrawn; the screen kept.
- No window and no plants: the real sun appears as a sun clock, and life is
  the residents below.
- The plate reads "AI | Personal Assistant". The AI marker stays for
  Art. 50(1) ([lab 012](012-eu-rules.md)).

## Result

- Founder kept the screen graphics, the sun and the logo.
- Moods: nine, each a real engine state: resting, listening, loading,
  thinking, working, pleased, unsure, needs you, quiet hours. June never shows
  a feeling she has no state for, and never uses one to push.
- Residents, the only green on the desk: motes (boids, Reynolds 1987),
  threads (Physarum, Jones 2010) that link related notes, a culture (Lenia,
  Chan 2019) fed by habits the user chose, and a sun clock (Meeus). They rest
  and never die; no streaks, no notifications; fed only by what is already on
  the device; seeded per install; one switch turns them off.
- Materials: A, daylight ceramic for the room (limewash, felt, celadon,
  birch, brass); B, smoked amber for the machine; C, night observatory only
  in quiet hours. Every texture is seeded noise, not image files.
- Rendering: room layers baked and relit about once a minute; the screen and
  residents animate small regions at 10 to 15 fps, none when hidden or in
  quiet hours. These costs are estimates, not measurements.
- Conflict: the founder now says "probably egui". Confustudio and Ludwig use
  egui, but egui with wgpu brings a large dependency graph, which needs the
  founder's approval (AGENTS.md); [lab 011](011-desk-renderer.md) is 464 KiB
  with 45 crates but means writing our own widgets.

## Decision

Proposed, pending the founder: adopt this direction as the U0 target. Before
U0, pick the renderer, then a spike on it measures idle CPU and battery with
the light and all four residents running. PLAN.md edit: none until the
founder picks.
