//! Pixel primitives. Every coordinate is in "art pixels"; one art pixel is an
//! `s` x `s` block of device pixels, so the same layout is crisp on 1x and
//! 2x (Retina) screens without any filtering.

use crate::font::Font;

pub struct Canvas<'a> {
    buf: &'a mut [u32],
    w: usize,
    h: usize,
    s: usize,
}

/// 4x4 ordered-dither thresholds; gives 17 evenly spread coverage levels.
const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

impl<'a> Canvas<'a> {
    pub fn new(buf: &'a mut [u32], w: usize, h: usize, scale: usize) -> Self {
        Self {
            buf,
            w,
            h,
            s: scale.max(1),
        }
    }

    pub fn width(&self) -> i32 {
        (self.w / self.s) as i32
    }

    pub fn height(&self) -> i32 {
        (self.h / self.s) as i32
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: u32) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width());
        let y1 = (y + h).min(self.height());
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let s = self.s;
        for py in (y0 as usize * s)..(y1 as usize * s) {
            let row = py * self.w;
            self.buf[row + x0 as usize * s..row + x1 as usize * s].fill(c);
        }
    }

    pub fn hline(&mut self, x: i32, y: i32, len: i32, c: u32) {
        self.fill_rect(x, y, len, 1, c);
    }

    pub fn vline(&mut self, x: i32, y: i32, len: i32, c: u32) {
        self.fill_rect(x, y, 1, len, c);
    }

    pub fn frame(&mut self, x: i32, y: i32, w: i32, h: i32, c: u32) {
        self.hline(x, y, w, c);
        self.hline(x, y + h - 1, w, c);
        self.vline(x, y, h, c);
        self.vline(x + w - 1, y, h, c);
    }

    /// Two-tone border. Raised: light on top and left. Sunken: the reverse.
    pub fn bevel(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        (light, dark): (u32, u32),
        raised: bool,
    ) {
        let (tl, br) = if raised { (light, dark) } else { (dark, light) };
        self.hline(x, y, w, tl);
        self.vline(x, y, h, tl);
        self.hline(x, y + h - 1, w, br);
        self.vline(x + w - 1, y, h, br);
    }

    /// Fill with `b` over `a` at `level` / 16 coverage (0 = all `a`).
    pub fn dither(&mut self, x: i32, y: i32, w: i32, h: i32, (a, b): (u32, u32), level: u8) {
        for py in y..y + h {
            for px in x..x + w {
                let t = BAYER[(py & 3) as usize][(px & 3) as usize];
                let c = if level > t { b } else { a };
                self.fill_rect(px, py, 1, 1, c);
            }
        }
    }

    /// Blit one glyph: each set bit of the 8x8 art becomes a 1x2 block, which
    /// is how the 8x8 design fills the 8x16 cell.
    pub fn glyph(&mut self, font: &Font, ch: char, x: i32, y: i32, c: u32) {
        for (r, bits) in font.rows(ch).iter().enumerate() {
            for col in 0..8 {
                if bits & (0x80 >> col) != 0 {
                    self.fill_rect(x + col, y + 2 * r as i32, 1, 2, c);
                }
            }
        }
    }

    /// Draw a line of text; returns the x after the last cell.
    pub fn text(&mut self, font: &Font, s: &str, x: i32, y: i32, c: u32) -> i32 {
        let mut cx = x;
        for ch in s.chars() {
            self.glyph(font, ch, cx, y, c);
            cx += crate::font::CELL_W;
        }
        cx
    }
}
