//! Colour in OKLab, the space the palette works in: mixes, the lens colour
//! spring and the family cross-fade happen here, and 8-bit sRGB is only for
//! input and output. Contrast is the WCAG 2.x ratio that palette pairs are
//! checked against.

use crate::motion::Spring3;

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
        Oklab::from_linear(self.linear())
    }

    /// Linear sRGB, each channel 0 to 1.
    pub fn linear(self) -> [f64; 3] {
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

/// The light of a black body at `kelvin` as linear sRGB with its largest
/// channel 1, the eye's light before any tint. The chromaticity is the
/// Planckian locus as Kang et al. (2002) fit it, from 1,667 to 25,000 K;
/// a temperature outside that range takes the nearest end.
pub fn blackbody(kelvin: f64) -> [f64; 3] {
    let t = kelvin.clamp(1667.0, 25_000.0);
    let x = if t <= 4000.0 {
        -0.266_123_9e9 / t.powi(3) - 0.234_358_9e6 / t.powi(2) + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / t.powi(3) + 2.107_037_9e6 / t.powi(2) + 0.222_634_7e3 / t + 0.240_390
    };
    let [c3, c2, c1, c0] = if t <= 2222.0 {
        [-1.106_381_4, -1.348_110_20, 2.185_558_32, -0.202_196_83]
    } else if t <= 4000.0 {
        [-0.954_947_6, -1.374_185_93, 2.091_370_15, -0.167_488_67]
    } else {
        [3.081_758_0, -5.873_386_70, 3.751_129_97, -0.370_014_83]
    };
    let y = ((c3 * x + c2) * x + c1) * x + c0;
    let (xx, zz) = (x / y, (1.0 - x - y) / y);
    let rgb = [
        3.240_454_2 * xx - 1.537_138_5 - 0.498_531_4 * zz,
        -0.969_266_0 * xx + 1.876_010_8 + 0.041_556_0 * zz,
        0.055_643_4 * xx - 0.204_025_9 + 1.057_225_2 * zz,
    ]
    .map(|v: f64| v.max(0.0));
    let max = rgb[0].max(rgb[1]).max(rgb[2]);
    rgb.map(|v| v / max)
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

    /// The colour of linear sRGB `[r, g, b]`, channels not clamped.
    pub fn from_linear([r, g, b]: [f64; 3]) -> Oklab {
        let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
        let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
        let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
        Oklab {
            l: 0.210_454_255_3 * l + 0.793_617_785 * m - 0.004_072_046_8 * s,
            a: 1.977_998_495_1 * l - 2.428_592_205 * m + 0.450_593_709_9 * s,
            b: 0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766 * s,
        }
    }

    /// The colour as linear sRGB, channels not clamped.
    pub fn linear(self) -> [f64; 3] {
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
pub struct ColourSpring(Spring3);

impl ColourSpring {
    /// A spring at rest on `colour` that covers 98% of a change in `settle` seconds.
    pub fn new(colour: Oklab, settle: f64, reduce_motion: bool) -> ColourSpring {
        ColourSpring(Spring3::new(
            [colour.l, colour.a, colour.b],
            settle,
            reduce_motion,
        ))
    }

    /// Aims at a new colour, keeping the current motion; under reduce motion
    /// the colour is there at once.
    pub fn set_target(&mut self, target: Oklab) {
        self.0.set_target([target.l, target.a, target.b]);
    }

    /// Moves on by `dt` seconds.
    pub fn step(&mut self, dt: f64) {
        self.0.step(dt);
    }

    pub fn value(&self) -> Oklab {
        let [l, a, b] = self.0.value();
        Oklab { l, a, b }
    }

    /// True once every channel is at rest on its target: nothing left to draw.
    pub fn is_settled(&self) -> bool {
        self.0.is_settled()
    }
}
