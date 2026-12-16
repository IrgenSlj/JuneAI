//! Colour in OKLab, the space the palette works in: mixes, the lens colour
//! spring and the family cross-fade happen here, and 8-bit sRGB is only for
//! input and output. Contrast is the WCAG 2.x ratio that palette pairs are
//! checked against.

use crate::motion::Spring;

/// How long the lens takes to reach a new surface colour, in seconds.
pub const LENS_SETTLE: f64 = 0.8;

/// An 8-bit sRGB colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgb(pub [u8; 3]);

/// A colour in OKLab: lightness 0 to 1, and the green-red and blue-yellow axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    pub l: f64,
    pub a: f64,
    pub b: f64,
}

impl Rgb {
    /// The colour written as `0xRRGGBB`.
    pub const fn hex(v: u32) -> Rgb {
        Rgb([(v >> 16) as u8, (v >> 8) as u8, v as u8])
    }

    /// Relative luminance as WCAG 2.x defines it.
    pub fn luminance(self) -> f64 {
        let [r, g, b] = self.linear();
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    pub fn oklab(self) -> Oklab {
        let [r, g, b] = self.linear();
        let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
        let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
        let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
        Oklab {
            l: 0.210_454_255_3 * l + 0.793_617_785 * m - 0.004_072_046_8 * s,
            a: 1.977_998_495_1 * l - 2.428_592_205 * m + 0.450_593_709_9 * s,
            b: 0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766 * s,
        }
    }

    /// Linear sRGB, each channel 0 to 1.
    pub(crate) fn linear(self) -> [f64; 3] {
        self.0.map(|v| {
            let v = f64::from(v) / 255.0;
            if v <= 0.040_45 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
    }
}

/// The WCAG 2.x contrast ratio of two colours, from 1 to 21, in either order.
pub fn contrast(x: Rgb, y: Rgb) -> f64 {
    let (a, b) = (x.luminance(), y.luminance());
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

impl Oklab {
    /// The colour at lightness `l`, chroma `c` and hue `hue` in degrees.
    pub fn from_lch(l: f64, c: f64, hue: f64) -> Oklab {
        let (sin, cos) = hue.to_radians().sin_cos();
        Oklab {
            l,
            a: c * cos,
            b: c * sin,
        }
    }

    /// The nearest 8-bit sRGB colour, each channel clamped to the gamut.
    pub fn rgb(self) -> Rgb {
        Rgb(self.linear().map(|v| {
            let v = v.clamp(0.0, 1.0);
            let v = if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            (v * 255.0).round() as u8
        }))
    }

    /// The colour `t` of the way from this one to `other`: 0 is this, 1 is `other`.
    pub fn mix(self, other: Oklab, t: f64) -> Oklab {
        Oklab {
            l: self.l + (other.l - self.l) * t,
            a: self.a + (other.a - self.a) * t,
            b: self.b + (other.b - self.b) * t,
        }
    }

    /// Distance from grey.
    pub fn chroma(self) -> f64 {
        self.a.hypot(self.b)
    }

    /// The hue angle in degrees, `[0, 360)`.
    pub fn hue(self) -> f64 {
        self.b.atan2(self.a).to_degrees().rem_euclid(360.0)
    }

    /// True when sRGB can show the colour without clamping a channel.
    pub fn in_gamut(self) -> bool {
        const SLACK: f64 = 1e-6;
        self.linear()
            .iter()
            .all(|v| (-SLACK..=1.0 + SLACK).contains(v))
    }

    fn linear(self) -> [f64; 3] {
        let l = (self.l + 0.396_337_777_4 * self.a + 0.215_803_757_3 * self.b).powi(3);
        let m = (self.l - 0.105_561_345_8 * self.a - 0.063_854_172_8 * self.b).powi(3);
        let s = (self.l - 0.089_484_177_5 * self.a - 1.291_485_548 * self.b).powi(3);
        [
            4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
            -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
            -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701 * s,
        ]
    }
}

/// A colour eased toward its target by one critically damped spring per
/// OKLab channel, as the lens follows the surface behind the eye. Under
/// reduce motion it cuts to the target.
#[derive(Clone, Copy, Debug)]
pub struct ColourSpring {
    channels: [Spring; 3],
    settle: f64,
    cut: bool,
}

impl ColourSpring {
    /// A spring at rest on `colour` that covers 98% of a change in `settle` seconds.
    pub fn new(colour: Oklab, settle: f64, reduce_motion: bool) -> ColourSpring {
        ColourSpring {
            channels: [colour.l, colour.a, colour.b].map(|v| Spring::new(v, settle)),
            settle,
            cut: reduce_motion,
        }
    }

    /// Aims at a new colour, keeping the current motion; under reduce motion
    /// the colour is there at once.
    pub fn set_target(&mut self, target: Oklab) {
        if self.cut {
            *self = ColourSpring::new(target, self.settle, true);
            return;
        }
        let [l, a, b] = &mut self.channels;
        l.set_target(target.l);
        a.set_target(target.a);
        b.set_target(target.b);
    }

    /// Moves on by `dt` seconds.
    pub fn step(&mut self, dt: f64) {
        for channel in &mut self.channels {
            channel.step(dt);
        }
    }

    pub fn value(&self) -> Oklab {
        let [l, a, b] = self.channels.map(|c| c.value());
        Oklab { l, a, b }
    }

    /// True once every channel is at rest on its target: nothing left to draw.
    pub fn is_settled(&self) -> bool {
        self.channels.iter().all(Spring::is_settled)
    }
}
