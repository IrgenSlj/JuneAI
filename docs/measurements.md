# Measurements and lessons

What was measured or learned by trying, and still decides something. What each finished step
did is in its commit message; how June works now is in the other pages. Counts are right
answers of all asked, by a real model on the founder's Mac.

## Models

- **Default on this computer**: `qwen3:8b` then (M1, 2026-12-17), `gemma4:e4b` now; the first was the only one with faithful briefs
  (5 of 6 complete, thinking on). `qwen3.5:9b` picks tools best (20 of 20) but narrates
  actions that never ran.
- **Thinking off** for a message (M1b, 2026-12-19): 2.1 s a brief against 12 to 16 s, with the
  same 2 of 2 passes.
- **Procedure or tools** (E4, 2026-12-21): success ties (22 and 26 of 30); the procedure needs
  about half the prompt tokens and 40% of the model time, so it stays. Given only the date and
  the city, the arm with tools invented a brief 3 of 3.
- **Picking a skill** (F6): a model elsewhere picks from a list; for one on this computer June's
  code picks, 22 of 24 right on `qwen3.5:4b` and 24 of 24 on `qwen3:8b`.

## What a small model gets wrong, and what June's code does about it

- **Facts told in every request** (F1), such as the date and what June cannot do: false claims
  in 20 answers fell from 16 to 1.
- **Refusing an easy question** when tools are offered (M2f): 9 of 22 for Gemma, and 0 of 22
  without tools. June asks once more without them: 57 of 78 right became 73. Two clearer
  wordings of the first request made no sure difference.
- **Saving**: the model made up a time for a reminder in 6 of 6 tries, so June sets none that the
  person did not say (B4a). It left out "yesterday" in 2 of 2 (B4b), and after midnight made "this
  morning" into tomorrow; code reads the day from the person's words. Changing what is saved:
  28 of 28 on `qwen3:8b` (B4).
- **A correction** such as "it was 3 coffees, not 2" (L4): 0 of 6 by the model, 6 of 6 by June's
  code, in 1 s instead of 3 to 5.
- **A change that waits** (L5): "Did you note it?" got a false yes in 8 of 8. With the fact before
  the preview, in none. A call to a tool that is gone comes back as nothing, so June asks again.
- **Facts about the person** (F5): code cuts the message to their own words, the model names facts,
  code keeps those said and lasting. Gemma 4 E4B: 78 of 79 facts and 0 of 64 traps on the sets
  the rules were tuned on; 20 of 25 and 0 of 20 in the real program on the last set. Private ones
  let through on unread sentences: Gemma 1 of 22, `qwen3:8b` 3 of 22. A list of words did worse than
  a kind that the model names. Used where they fit: 69 of 78, and never where they had no place.
- **A long talk** (C2): with a summary `qwen3:8b` answered 12 of 12 questions about the part left
  out, and 2 without.

## Speed and size

- **Journal**: five syncs for the brief, three for a quiet day (R0).
- **A confined child** starts in 22 ms against 4 ms; of 25 things it tries, the 18 that lead out
  fail (E7a).
- **Window**: first frame 143 ms (median), nearly all of it the window toolkit's; 5.4 to 8.5% of a
  core while the eye breathes, none when settled or minimised (U0c). A frame's layout takes 0.05 ms
  with 5,000 blocks (U1b); the receipts drawer opens in 0.45 s on 36,000 receipts (U1c2).
- **Time zones**: June's reader agreed with a reference on 5,166 readings in 418 zones (E6a).
- **CI's limit**: about twice the slowest of ten green runs (G3).
