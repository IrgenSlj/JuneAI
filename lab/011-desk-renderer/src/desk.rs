//! The desk language, first pass: warm paper, ink, slate title strip, two-tone
//! bevels and a little dithering. Synthetic content only.

use crate::font::{Font, CELL_H, CELL_W};
use crate::gfx::Canvas;
use crate::input::LineEdit;

/// The whole palette, in one place (16 colours, 0xRRGGBB).
pub mod pal {
    pub const PAPER: u32 = 0xF5ECD7;
    pub const INK: u32 = 0x2A2320;
    pub const DESK: u32 = 0xD8C7A3;
    pub const DESK_DARK: u32 = 0xB9A887;
    pub const SHADOW: u32 = 0x7C6A52;
    pub const LIGHT: u32 = 0xFFF9EA;
    pub const TITLE: u32 = 0x3F5A73;
    pub const TITLE_HI: u32 = 0x5C7A96;
    pub const ACCENT: u32 = 0xC4553A;
    pub const SAGE: u32 = 0x7FA383;
    pub const SKY: u32 = 0xBCD3E0;
    pub const SUN: u32 = 0xE6B450;
    pub const BUBBLE_USER: u32 = 0xF0DDB0;
    pub const BUBBLE_JUNE: u32 = 0xD5E4D3;
    pub const MUTED: u32 = 0x6F6358;
    pub const FIELD: u32 = 0xFFFDF4;
}
use pal::*;

pub struct DeskState {
    pub input: LineEdit,
    pub focused: bool,
    pub caret_on: bool,
}

/// Where the caret ended up, in art pixels, so the IME popup can follow it.
pub struct CaretBox {
    pub x: i32,
    pub y: i32,
}

const TITLE_H: i32 = 28;
const MARGIN: i32 = 24;
const INPUT_H: i32 = 40;

pub fn draw(c: &mut Canvas, f: &Font, st: &DeskState) -> CaretBox {
    let (w, h) = (c.width(), c.height());
    c.dither(0, 0, w, h, (DESK, DESK_DARK), 3);
    title(c, f, w);

    let top = TITLE_H + MARGIN;
    let input_y = h - MARGIN - INPUT_H;
    let left_w = 360.min(w / 2 - MARGIN);
    today(c, f, MARGIN, top, left_w, 200.min(input_y - top - 16));
    let cx = MARGIN + left_w + MARGIN;
    conversation(c, f, cx, top, w - cx - MARGIN, input_y - top - 16);
    input_line(c, f, st, MARGIN, input_y, w - 2 * MARGIN)
}

fn title(c: &mut Canvas, f: &Font, w: i32) {
    c.fill_rect(0, 0, w, TITLE_H, TITLE);
    c.hline(0, TITLE_H - 1, w, INK);
    c.hline(0, TITLE_H - 2, w, TITLE_HI);
    // Calm stripes either side of the name, like a ruled desk blotter.
    let name = "June";
    let nx = (w - name.len() as i32 * CELL_W) / 2;
    for y in [8, 12, 16] {
        c.dither(10, y, nx - 28, 2, (TITLE, SUN), 12);
        c.dither(
            nx + 4 * CELL_W + 18,
            y,
            w - nx - 4 * CELL_W - 28,
            2,
            (TITLE, SUN),
            12,
        );
    }
    c.text(f, name, nx, (TITLE_H - CELL_H) / 2 - 1, PAPER);
}

fn card(c: &mut Canvas, f: &Font, x: i32, y: i32, w: i32, h: i32, title: &str) {
    c.dither(x + 5, y + 5, w, h, (DESK_DARK, SHADOW), 6);
    c.fill_rect(x, y, w, h, PAPER);
    c.frame(x, y, w, h, INK);
    c.bevel(x + 1, y + 1, w - 2, h - 2, (LIGHT, DESK_DARK), true);
    c.fill_rect(x + 3, y + 3, w - 6, 24, SKY);
    c.hline(x + 3, y + 27, w - 6, INK);
    c.text(f, title, x + 12, y + 7, INK);
}

fn today(c: &mut Canvas, f: &Font, x: i32, y: i32, w: i32, h: i32) {
    card(c, f, x, y, w, h, "Today");
    let items = [
        ("Water 2/8 glasses", false, true),
        ("Walk after lunch", false, false),
        ("Call Mum on Sunday", false, false),
    ];
    let mut ry = y + 42;
    for (label, done, bar) in items {
        let bx = x + 16;
        c.fill_rect(bx, ry, 16, 16, FIELD);
        c.bevel(bx, ry, 16, 16, (LIGHT, SHADOW), false);
        if done {
            c.hline(bx + 4, ry + 8, 3, ACCENT);
        }
        c.text(f, label, bx + 28, ry, INK);
        if bar {
            // 2 of 8 filled; the rest is a light dither so it reads as "room left".
            let (bw, by) = (160, ry + 22);
            c.dither(bx + 28, by, bw, 8, (FIELD, DESK_DARK), 5);
            c.fill_rect(bx + 28, by, bw / 4, 8, SAGE);
            c.bevel(bx + 28, by, bw, 8, (LIGHT, SHADOW), false);
        }
        ry += 48;
    }
}

fn wrap(text: &str, cols: usize) -> Vec<String> {
    let mut lines = vec![];
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let need = cur.chars().count() + word.chars().count() + usize::from(!cur.is_empty());
        if need > cols && !cur.is_empty() {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn bubble(
    c: &mut Canvas,
    f: &Font,
    x: i32,
    y: i32,
    max_w: i32,
    text: &str,
    (fill, right): (u32, bool),
) -> i32 {
    let cols = ((max_w - 24) / CELL_W).max(8) as usize;
    let lines = wrap(text, cols);
    let widest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) as i32;
    let (bw, bh) = (widest * CELL_W + 24, lines.len() as i32 * 20 + 16);
    let bx = if right { x + max_w - bw } else { x };
    c.fill_rect(bx, y, bw, bh, fill);
    // Outline with the four corner pixels left out: soft corners at pixel scale.
    c.hline(bx + 1, y, bw - 2, INK);
    c.hline(bx + 1, y + bh - 1, bw - 2, INK);
    c.vline(bx, y + 1, bh - 2, INK);
    c.vline(bx + bw - 1, y + 1, bh - 2, INK);
    c.fill_rect(bx, y, 1, 1, PAPER);
    c.fill_rect(bx + bw - 1, y, 1, 1, PAPER);
    c.fill_rect(bx, y + bh - 1, 1, 1, PAPER);
    c.fill_rect(bx + bw - 1, y + bh - 1, 1, 1, PAPER);
    for (i, line) in lines.iter().enumerate() {
        c.text(f, line, bx + 12, y + 9 + i as i32 * 20, INK);
    }
    bh
}

fn conversation(c: &mut Canvas, f: &Font, x: i32, y: i32, w: i32, h: i32) {
    card(c, f, x, y, w, h, "Conversation");
    let inner = w - 32;
    let mut by = y + 42;
    by += bubble(
        c,
        f,
        x + 16,
        by,
        inner * 3 / 4,
        "Good morning. Two small things today: a glass of water, and a walk after lunch.",
        (BUBBLE_JUNE, false),
    ) + 14;
    bubble(
        c,
        f,
        x + 16,
        by,
        inner * 3 / 4,
        "Thanks. Remind me to call Mum on Sunday.",
        (BUBBLE_USER, true),
    );
}

fn input_line(c: &mut Canvas, f: &Font, st: &DeskState, x: i32, y: i32, w: i32) -> CaretBox {
    c.fill_rect(x, y, w, INPUT_H, FIELD);
    c.frame(x, y, w, INPUT_H, INK);
    c.bevel(x + 1, y + 1, w - 2, INPUT_H - 2, (SHADOW, LIGHT), false);
    let (tx, ty) = (x + 12, y + (INPUT_H - CELL_H) / 2);
    let room = ((w - 28) / CELL_W) as usize;

    if st.input.text().is_empty() && st.input.preedit().is_empty() {
        c.text(f, "Say something...", tx, ty, MUTED);
        draw_caret(c, st, tx, ty);
        return CaretBox { x: tx, y: ty };
    }
    let all: Vec<char> = st
        .input
        .text()
        .chars()
        .chain(st.input.preedit().chars())
        .collect();
    // Show the tail so the caret never leaves the field.
    let start = all.len().saturating_sub(room);
    let committed = st.input.text().chars().count();
    let mut cx = tx;
    for (i, ch) in all.iter().enumerate().skip(start) {
        c.glyph(f, *ch, cx, ty, INK);
        if i >= committed {
            // Composing text is underlined until it commits.
            c.hline(cx, ty + CELL_H, CELL_W, ACCENT);
        }
        cx += CELL_W;
    }
    draw_caret(c, st, cx, ty);
    CaretBox { x: cx, y: ty }
}

fn draw_caret(c: &mut Canvas, st: &DeskState, x: i32, y: i32) {
    if st.focused && st.caret_on {
        c.fill_rect(x, y - 1, 2, CELL_H + 2, INK);
    }
}
