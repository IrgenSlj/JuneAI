# 011 Can our own winit + softbuffer renderer carry the desk?

Status: spike built 2026-12-12; measurements below; the look is waiting for
the founder's eyes. Code: `lab/011-desk-renderer/` (standalone Cargo
project, its own empty `[workspace]`, not part of the root workspace).

## Question

Can a renderer we write ourselves on `winit` and `softbuffer`, with no UI or
font crate, draw the desk (bevels, dithering, a bitmap type, cards, a text
field with IME) within the budgets: first frame under 150 ms, idle CPU zero?

## Hypothesis

Yes. Only two direct dependencies, a transitive graph under 50 crates, a
release binary under 1 MB, first frame near 100 ms, idle CPU 0.0% because
the loop sleeps in `Wait` and only a focused, recently used window runs a
blink timer.

## Experiment

`cargo run --release --manifest-path lab/011-desk-renderer/Cargo.toml`

- `gfx.rs`: a canvas over the softbuffer pixel slice. Coordinates are art
  pixels; each is an `s` x `s` block of device pixels, `s` from
  `scale_factor` rounded (2 on Retina). Fill rect, 1 px lines, frames,
  raised and sunken two-tone bevels, 4x4 Bayer dither (17 levels), glyph
  blit.
- `font.rs`: original 8x16 type, printable ASCII plus é, è, ë, à, ç, ü, ö,
  ñ and their capitals.
- `desk.rs`: the 16-colour palette (one `pal` module), title strip, a Today
  card (Water 2/8 glasses, Walk after lunch, Call Mum on Sunday), a
  conversation card with two bubbles, and a one-line input with a caret.
- `input.rs`: line editing state (insert, Backspace, Enter clears, IME
  preedit), unit-tested. `main.rs`: `ApplicationHandler`, `ControlFlow::Wait`,
  redraw on input, resize, focus and scale change.
- Caret blink: `WaitUntil` only while the window is focused and the last
  input is under 10 s old; after that the loop returns to pure `Wait` and the
  caret parks solid.
- Text comes from `WindowEvent::Ime` (`set_ime_allowed(true)`, preedit
  underlined, candidate box placed with `set_ime_cursor_area`). Keyboard text
  is only used if no IME event has ever arrived, to avoid typing twice.

Glyph design note. The type is drawn by hand as string art: each glyph is
8 columns by 8 art rows, and the blitter draws every row two pixels tall,
giving the 8x16 cell. The grid has a fixed anatomy (row 0 free for capital
accents, capitals on rows 1-6, lowercase body rows 2-6, descenders rows 6-7)
and strokes are one column wide with two-pixel horizontals, which gives a
tall, quiet, slightly formal shape. Each letter was constructed from that
anatomy and its own proportions, not from a reference font; nothing was
traced or copied. Accented letters are composed at startup: a base glyph plus
one of five original marks (acute, grave, diaeresis, tilde, cedilla), with a
one-row variant for capitals. Anything else draws as a plain box.

## Result

Machine: this Mac (Darwin 25, Apple Silicon assumed, not recorded), rustc/cargo
1.95.0, winit 0.30.13, softbuffer 0.4.8.

| Measure | Result | Budget |
| --- | --- | --- |
| Direct dependencies | 2: `winit`, `softbuffer` | |
| Transitive crates (`cargo tree -e normal --prefix none \| sort -u \| wc -l`) | 46 lines, 45 crates plus the spike (several crates appear at two versions); mostly `objc2*`, `core-foundation`, `core-graphics`, `tracing`, `bitflags`, `smol_str`, `raw-window-handle`, `dpi`; `syn`, `quote`, `proc-macro2` come in as build-time macro crates | |
| Release binary (root profile: opt-level "s", lto, cgu 1, strip, abort) | 475,488 bytes (464 KiB) | |
| Time to first frame (main start to first `present()`, 5 runs) | 201.2, 136.9, 129.4, 140.1, 139.8 ms; median 139.8 ms (the first run was cold) | under 150 ms |
| Idle CPU (`ps -o %cpu`, 10 samples over 10 s, after the 10 s blink window) | 0.0% in every sample; `top` showed 0.13 s total CPU time since launch | zero |
| Memory RSS | about 112 MB at idle (framebuffer 1920x1280x4 is about 9.8 MB; the rest is AppKit and system frameworks) | |
| Full release rebuild (`cargo clean` then `cargo build --release`) | 9.3 s wall, 18 s user | |
| Tests, clippy `-D warnings`, rustfmt | 4 tests pass; clean | |

Surprises and caveats, first:

- First frame sits at 130-140 ms, close to the 150 ms budget; window creation
  and the first AppKit run-loop turn probably dominate, not our drawing.
  Not profiled. A cold start cost 201 ms.
- Idle CPU being 0.0% is a measurement of a background-launched window that
  may not have had keyboard focus, so the blink timer may never have run.
  The zero is therefore proven for the unfocused and the post-10 s case, not
  while blinking. While focused the cost is one redraw per 530 ms for 10 s
  after each input; not measured.
- Nothing was typed into the window by the agent (no screen-recording or
  accessibility access to drive it), and the screenshot showed only the
  desktop. IME, dead keys and the look are untested by a human. What is
  verified: the code compiles against `WindowEvent::Ime`, the line editor
  and the font composition are unit-tested (e acute and N tilde differ from
  their bases; all printable ASCII is present).
- Accents: composed glyphs exist for all 16 required letters. Whether
  option-e then e arrives as `Ime::Preedit` then `Ime::Commit("e acute")`
  on macOS is expected but unconfirmed.
- Accessibility: winit and softbuffer give nothing. A softbuffer surface is
  an opaque bitmap with no accessibility tree, so VoiceOver reads only the
  window title. Doing it properly needs a parallel semantic tree. AccessKit
  (with its `accesskit_winit` adapter) is the candidate; it is not added.
  The desk would have to describe every card and the text field as nodes
  and keep them in step with drawing. Plan for this before the widget set
  grows.

## Decision

Proposed: take winit + softbuffer as the desk's window and pixel layer, and
keep the renderer ours (about 1,300 lines here, 150 of them the glyph
table), pending the founder's approval of the type and the first-pass
palette. Record the 45-crate cost
in [docs/rust.md](../docs/rust.md) when `june-desk` is created. Keep
`Wait` plus a focus-gated blink as the redraw rule. Do not add egui or a
font crate.

## Open questions

- Founder: do the type, palette and bevels read as warm, calm and human?
- Does the 8x8-doubled-vertically type read well at 1x as well as 2x?
- Does option-e on macOS work through `Ime` end to end; does a CJK input
  method place its candidate box correctly?
- Can first frame get comfortably under 150 ms (draw before showing the
  window, or create it hidden)?
- Idle CPU while focused and blinking, and a wakeup count.
- When to add AccessKit, and what the semantic tree for a card looks like.
