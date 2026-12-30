//! The iris: three bands inside the aperture, the ring at the visible edge,
//! the collar and a warm centre, with one colour set per state for each
//! palette family and for night. Every colour passes [`clamp`], which keeps
//! the iris from reading as white or red; the renderer applies it per pixel
//! too, after texture and pulse.

use crate::colour::{ColourSpring, LENS_SETTLE, Oklab, Rgb};
use crate::palette::{Family, GRAPHITE_8, Surface};
use crate::relief::smoothstep;
use crate::states::State;

/// The narrowest a ring may be, in output pixels.
pub const RING_MIN_PX: f64 = 5.5;
/// The chroma an iris colour keeps at least, where sRGB allows it.
pub const CHROMA_MIN: f64 = 0.07;
/// The hues an iris colour may take, in degrees: never red.
pub const HUES: [f64; 2] = [47.0, 328.0];
/// The hues a warm iris takes, in degrees: orange to yellow.
pub const WARM: [f64; 2] = [47.0, 100.0];
/// How much the heartbeat lifts the centre and collar, in OKLab lightness
/// per unit of pulse.
const PULSE_LIFT: f64 = 0.10;
/// Half the width of a band's soft edge, in units of `t`.
const BAND_SOFT: f64 = 0.10;
const BISECTIONS: u32 = 40;

/// Where the eye sits: on a palette family's surfaces by day, or on
/// graphite at night, in the black moment and the period screens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    White,
    Charcoal,
    Ceramic,
    SmokedAmber,
    Observatory,
    Night,
}

impl Setting {
    pub const ALL: [Setting; 6] = [
        Setting::White,
        Setting::Charcoal,
        Setting::Ceramic,
        Setting::SmokedAmber,
        Setting::Observatory,
        Setting::Night,
    ];

    /// The colours the eye may sit on: the rail, or in the corner and the
    /// centre, the ground or a text or conversation pane.
    pub fn grounds(self) -> Vec<Rgb> {
        let family = match self {
            Setting::White => Family::White,
            Setting::Charcoal => Family::Charcoal,
            Setting::Ceramic => Family::Ceramic,
            Setting::SmokedAmber => Family::SmokedAmber,
            Setting::Observatory => Family::Observatory,
            Setting::Night => return vec![GRAPHITE_8.rgb],
        };
        [
            Surface::Rail,
            Surface::Ground,
            Surface::Text,
            Surface::Conversation,
        ]
        .map(|s| family.surface(s).rgb)
        .to_vec()
    }

    /// The colours in [`SETS`]: white takes the day's and charcoal the observatory's.
    fn set(self) -> &'static [[u32; 3]; 11] {
        match self {
            Setting::White | Setting::Ceramic => &SETS[0],
            Setting::SmokedAmber => &SETS[1],
            Setting::Charcoal | Setting::Observatory => &SETS[2],
            Setting::Night => &SETS[3],
        }
    }
}

impl From<Family> for Setting {
    fn from(family: Family) -> Setting {
        match family {
            Family::White => Setting::White,
            Family::Charcoal => Setting::Charcoal,
            Family::Ceramic => Setting::Ceramic,
            Family::SmokedAmber => Setting::SmokedAmber,
            Family::Observatory => Setting::Observatory,
        }
    }
}

/// The hues an iris takes. Warm, the default (founder, 2026-12-17), keeps
/// the design file's orange, yellow and cream, and turns its green, teal
/// and blue to yellow at the same lightness and chroma: error's low chroma
/// makes it the cream-white one, and the states read by their expressions. June
/// may choose the design file's own hues.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hues {
    #[default]
    Warm,
    Spectrum,
}

impl Hues {
    pub const ALL: [Hues; 2] = [Hues::Warm, Hues::Spectrum];
}

/// An iris's three colours, from the visible edge inward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iris {
    pub ring: Oklab,
    pub collar: Oklab,
    pub centre: Oklab,
}

impl Iris {
    /// The design file's colours for `state` in `setting`, in `hues`,
    /// through [`clamp`].
    pub fn of(setting: Setting, hues: Hues, state: State) -> Iris {
        let [ring, collar, centre] = setting.set()[state as usize].map(|v| {
            let c = Rgb::hex(v).oklab();
            clamp(match hues {
                Hues::Warm => warm(c),
                Hues::Spectrum => c,
            })
        });
        Iris {
            ring,
            collar,
            centre,
        }
    }

    /// The colour at `t`, from 0 at the centre to 1 at the visible edge, for
    /// a ring that takes `ring` of the iris; `pulse` is the heartbeat, 1 at
    /// rest, and lifts the centre and collar but never the ring.
    pub fn at(&self, t: f64, ring: f64, pulse: f64) -> Oklab {
        let to_ring = 1.0 - ring;
        let to_collar = 0.4 * to_ring / 0.7;
        let w_ring = smoothstep(to_ring - BAND_SOFT, to_ring + BAND_SOFT, t);
        let w_collar = smoothstep(to_collar - BAND_SOFT, to_collar + BAND_SOFT, t);
        let mut c = self
            .centre
            .mix(self.collar, w_collar)
            .mix(self.ring, w_ring);
        c.l += PULSE_LIFT * (pulse - 1.0) * (1.0 - w_ring);
        clamp(c)
    }
}

/// How much of an iris `r_px` in visible radius the ring takes: 0.30 at
/// large sizes, never under 5.5 px, and at most 0.65.
pub fn ring_fraction(r_px: f64) -> f64 {
    (RING_MIN_PX / r_px).clamp(0.30, 0.65)
}

/// A hue in degrees moved to the nearer end of 47–328°; the eye's light
/// keeps this rule too.
pub fn clamp_hue(hue: f64) -> f64 {
    let [low, high] = HUES;
    if (low..=high).contains(&hue) {
        hue
    } else if (hue - high).rem_euclid(360.0) < (low - hue).rem_euclid(360.0) {
        high
    } else {
        low
    }
}

/// `colour` with its hue held to orange to yellow; lightness and chroma
/// stay.
fn warm(colour: Oklab) -> Oklab {
    let [low, high] = WARM;
    if (low..=high).contains(&colour.hue()) {
        colour
    } else {
        Oklab::from_lch(colour.l, colour.chroma(), colour.hue().clamp(low, high))
    }
}

/// The rule for every iris colour: the hue moves to the nearer end of
/// 47–328°, chroma rises to 0.07, and where sRGB cannot show that, chroma
/// drops only as far as it must. Lightness stays.
pub fn clamp(colour: Oklab) -> Oklab {
    let hue = clamp_hue(colour.hue());
    let l = colour.l.clamp(0.0, 1.0);
    let wanted = colour.chroma().max(CHROMA_MIN);
    if Oklab::from_lch(l, wanted, hue).in_gamut() {
        return Oklab::from_lch(l, wanted, hue);
    }
    let (mut shown, mut hidden) = (0.0, wanted);
    for _ in 0..BISECTIONS {
        let mid = (shown + hidden) / 2.0;
        if Oklab::from_lch(l, mid, hue).in_gamut() {
            shown = mid;
        } else {
            hidden = mid;
        }
    }
    Oklab::from_lch(l, shown, hue)
}

/// The iris's colours eased in OKLab over 0.8 s, as the eye's light is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IrisSpring([ColourSpring; 3]);

impl IrisSpring {
    pub(crate) fn new(iris: Iris, reduce_motion: bool) -> IrisSpring {
        let spring = |c| ColourSpring::new(c, LENS_SETTLE, reduce_motion);
        IrisSpring([spring(iris.ring), spring(iris.collar), spring(iris.centre)])
    }

    pub(crate) fn set_target(&mut self, iris: Iris) {
        let [ring, collar, centre] = &mut self.0;
        ring.set_target(iris.ring);
        collar.set_target(iris.collar);
        centre.set_target(iris.centre);
    }

    pub(crate) fn step(&mut self, dt: f64) {
        self.0.iter_mut().for_each(|c| c.step(dt));
    }

    pub(crate) fn value(&self) -> Iris {
        let [ring, collar, centre] = self.0.map(|c| c.value());
        Iris {
            ring,
            collar,
            centre,
        }
    }

    pub(crate) fn is_settled(&self) -> bool {
        self.0.iter().all(ColourSpring::is_settled)
    }
}

/// Ring, collar and centre for each state, in the order of [`State::ALL`],
/// for each design setting.
#[rustfmt::skip]
const SETS: [[[u32; 3]; 11]; 4] = [
    // Ceramic
    [
        [0x432B02, 0x9D6B08, 0xDDBF91], // idle
        [0x01381F, 0x1D8A52, 0xEABB78], // listening
        [0x3F2D02, 0x936F24, 0xD7C290], // thinking
        [0x01372B, 0x04896E, 0xD7C290], // working
        [0x532100, 0xB7581C, 0xEBB79D], // waiting
        [0x432B01, 0x9D6B01, 0xEABB78], // held
        [0x0A122A, 0x071033, 0xB0C3F3], // error
        [0x030000, 0x030000, 0x2D1B00], // quiet
        [0x522201, 0xA06A03, 0xDDBF91], // confident
        [0x030000, 0x030000, 0x2D1B00], // privacy
        [0x030000, 0x030000, 0x2D1B00], // sleep
    ],
    // Smoked amber
    [
        [0xE4B164, 0xFDC776, 0xFFE4BA], // idle
        [0x80C99E, 0x82E5A7, 0xFEDDAF], // listening
        [0xDCB465, 0xF2CB82, 0xFBE6B2], // thinking
        [0x27D1AA, 0x4BE8C0, 0xF5DFAC], // working
        [0xFEA472, 0xFEC5A8, 0xFFD9C6], // waiting
        [0xF7AB01, 0xFFC875, 0xFFE5C1], // held
        [0xACBADB, 0xBDD0FE, 0xCDDBFE], // error
        [0xD1B68E, 0xE5BC83, 0xF7C476], // quiet
        [0xFFA472, 0xFFC980, 0xFFE7C3], // confident
        [0xDCB37A, 0xEEBB6D, 0xFDC269], // privacy
        [0xD1B68E, 0xE5BC83, 0xF7C476], // sleep
    ],
    // Observatory
    [
        [0xD3A154, 0xECB666, 0xF1D3A4], // idle
        [0x75BD93, 0x77D99C, 0xFECF8B], // listening
        [0xCCA555, 0xE1BB73, 0xEBD6A3], // thinking
        [0x0CC7A1, 0x3EDEB7, 0xEBD6A3], // working
        [0xF28D53, 0xFEAA7D, 0xFFCBAF], // waiting
        [0xE19B05, 0xFDB00B, 0xFECF8B], // held
        [0x9DAACB, 0xADC0EF, 0xC6D7FF], // error
        [0xB29871, 0xC59E66, 0xD7A558], // quiet
        [0xFD853C, 0xF8B145, 0xF1D3A4], // confident
        [0xBC955D, 0xCD9B4E, 0xDCA348], // privacy
        [0xB29871, 0xC59E66, 0xD7A558], // sleep
    ],
    // Night
    [
        [0xD3A154, 0xECB666, 0xF1D3A4], // idle
        [0x75BD93, 0x77D99C, 0xFECF8B], // listening
        [0xCCA555, 0xE1BB73, 0xEBD6A3], // thinking
        [0x0CC7A1, 0x3EDEB7, 0xEBD6A3], // working
        [0xF28D53, 0xFEAA7D, 0xFFCBAF], // waiting
        [0xE19B05, 0xFDB00B, 0xFECF8B], // held
        [0x9DAACB, 0xADC0EF, 0xC6D7FF], // error
        [0x9C825C, 0xAE8850, 0xC08E40], // quiet
        [0xFD853C, 0xF8B145, 0xF1D3A4], // confident
        [0xA68048, 0xB78637, 0xC58D2E], // privacy
        [0x9C825C, 0xAE8850, 0xC08E40], // sleep
    ],
];
