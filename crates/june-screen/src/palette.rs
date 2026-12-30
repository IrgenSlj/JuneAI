//! The palette of design round 5 and its three families, and the two plain
//! ones June opens in. Housing, blades,
//! the rail and tiles may sit tone on tone with their ground because they
//! carry no meaning; everything that carries meaning meets the WCAG 2.x
//! ratios on every tile it is drawn on: ink by a rule, secondary ink by the
//! largest mix toward the tile that keeps 4.5:1, and the meaning colours by
//! lightness alone.

use crate::colour::{Oklab, Rgb, contrast};

/// The most secondary ink mixes toward its tile.
pub const INK2_MIX_MAX: f64 = 0.38;
/// Ink and its tile closer than this in OKLab lightness swap ink for paper
/// or the other way round.
const INK_MIN_GAP: f64 = 0.45;
const BISECTIONS: usize = 40;

/// A named palette colour with the OKLCH value the design gives it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swatch {
    pub name: &'static str,
    pub rgb: Rgb,
    /// Lightness, chroma and hue in degrees.
    pub oklch: [f64; 3],
}

const fn sw(name: &'static str, hex: u32, oklch: [f64; 3]) -> Swatch {
    Swatch {
        name,
        rgb: Rgb::hex(hex),
        oklch,
    }
}

/// How a colour is drawn, which sets the ratio it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    /// 24 px, or 18.66 px bold.
    Large,
    Graphic,
}

impl Kind {
    pub fn ratio(self) -> f64 {
        match self {
            Kind::Text => 4.5,
            Kind::Large | Kind::Graphic => 3.0,
        }
    }
}

/// The colours that carry meaning on a screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meaning {
    Accent,
    Accent2,
    Cool,
    Held,
    Now,
}

impl Meaning {
    pub const ALL: [Meaning; 5] = [
        Meaning::Accent,
        Meaning::Accent2,
        Meaning::Cool,
        Meaning::Held,
        Meaning::Now,
    ];
}

/// A family of colours: the plain two for a bright and a dark screen, and
/// three for a time of day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    White,
    /// The soft dark of a terminal, never pitch black (founder, 2026-12-30).
    Charcoal,
    /// Day: sunrise to an hour before sunset.
    Ceramic,
    /// Evening: an hour before sunset to quiet hours.
    SmokedAmber,
    /// Night: quiet hours, or whenever the room is dark.
    Observatory,
}

/// A surface text and meaning colours are drawn on: the ground, a pane by
/// what it shows, a part of a pane, or the rail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Ground,
    Text,
    Conversation,
    Calendar,
    Chart,
    Table,
    Image,
    Video,
    AsciiArt,
    Texture,
    Animation,
    Weather,
    /// The person's own messages.
    You,
    /// June's messages.
    June,
    Rail,
}

impl Surface {
    pub const ALL: [Surface; 15] = [
        Surface::Ground,
        Surface::Text,
        Surface::Conversation,
        Surface::Calendar,
        Surface::Chart,
        Surface::Table,
        Surface::Image,
        Surface::Video,
        Surface::AsciiArt,
        Surface::Texture,
        Surface::Animation,
        Surface::Weather,
        Surface::You,
        Surface::June,
        Surface::Rail,
    ];
}

struct Spec {
    ink: Swatch,
    meaning: [Swatch; 5],
    /// In the order of [`Surface::ALL`].
    surfaces: [Swatch; 15],
    chips: [Swatch; 5],
}

const WHITE_SPEC: Spec = Spec {
    ink: CHARCOAL,
    meaning: CERAMIC_SPEC.meaning,
    surfaces: plain(WHITE, WHITE_2, WHITE_3),
    chips: CERAMIC_SPEC.chips,
};

const CHARCOAL_SPEC: Spec = Spec {
    ink: WHITE_3,
    meaning: [TUBE_GLOW, CORAL_BODY, TEAL_3, HELD_AMBER, TUBE_GLOW],
    surfaces: plain(CHARCOAL, CHARCOAL_2, CHARCOAL_3),
    chips: OBSERVATORY_SPEC.chips,
};

/// Everything in `main`, June's words on `near` and the person's on `far`.
const fn plain(main: Swatch, near: Swatch, far: Swatch) -> [Swatch; 15] {
    let mut surfaces = [main; 15];
    surfaces[Surface::June as usize] = near;
    surfaces[Surface::You as usize] = far;
    surfaces
}

const CERAMIC_SPEC: Spec = Spec {
    ink: INK,
    meaning: [EMBER_4, TERRACOTTA_5, TEAL_5, BRASS_4, EMBER_4],
    surfaces: [
        LIMEWASH, BIRCH, CERAMIC, CERAMIC, TEAL_2, AMBER_1, CELADON_2, TEAL_7, CELADON, SAGE_FELT,
        TEAL_6, TEAL_2, CELADON_2, BIRCH, LINO,
    ],
    chips: [CELADON_2, AMBER_2, TERRACOTTA_2, TEAL_2, SAGE_2],
};

// The design puts terracotta 5 under images, ASCII art and the person's
// messages. Neither ink (3.3:1) nor paper (4.1:1) reads on it, and no
// colour with the meaning colours' chroma reaches 4.5:1 there, so the next
// ramp step stands in until a UI study settles it.
const SMOKED_AMBER_SPEC: Spec = Spec {
    ink: CERAMIC,
    meaning: [TUBE_GLOW, EMBER_3, TEAL_3, HELD_AMBER, TUBE_GLOW],
    surfaces: [
        INK,
        TERRACOTTA_6,
        GRAPHITE_7,
        SMOKED_AMBER,
        TEAL_7,
        GRAPHITE_7,
        TERRACOTTA_6,
        AMBER_8,
        TERRACOTTA_6,
        BRASS_6,
        EMBER_6,
        TEAL_7,
        TERRACOTTA_6,
        GRAPHITE_6,
        TERRACOTTA_7,
    ],
    chips: [TUBE_GLOW, TERRACOTTA_3, BRASS_3, EMBER_2, AMBER_2],
};

const OBSERVATORY_SPEC: Spec = Spec {
    ink: PAPER,
    meaning: [MINT_BODY, CORAL_BODY, TEAL_3, HELD_AMBER, MINT_BODY],
    surfaces: [
        NIGHT_INK,
        TEAL_LACQUER,
        DARK_GLASS,
        TEAL_7,
        CELADON_7,
        DARK_GLASS,
        TEAL_6,
        NIGHT_INK,
        TEAL_7,
        CELADON_6,
        TEAL_7,
        CELADON_7,
        TEAL_6,
        TEAL_7,
        TEAL_8,
    ],
    chips: [TEAL_3, CELADON_3, STEEL, SAGE_3, TEAL_2],
};

impl Family {
    pub const ALL: [Family; 5] = [
        Family::White,
        Family::Charcoal,
        Family::Ceramic,
        Family::SmokedAmber,
        Family::Observatory,
    ];

    /// The family of a screen the person keeps dark, or bright.
    pub fn plain(dark: bool) -> Family {
        if dark {
            Family::Charcoal
        } else {
            Family::White
        }
    }

    pub fn is_plain(self) -> bool {
        matches!(self, Family::White | Family::Charcoal)
    }

    pub fn is_dark(self) -> bool {
        !matches!(self, Family::White | Family::Ceramic)
    }

    fn spec(self) -> &'static Spec {
        match self {
            Family::White => &WHITE_SPEC,
            Family::Charcoal => &CHARCOAL_SPEC,
            Family::Ceramic => &CERAMIC_SPEC,
            Family::SmokedAmber => &SMOKED_AMBER_SPEC,
            Family::Observatory => &OBSERVATORY_SPEC,
        }
    }

    pub fn surface(self, surface: Surface) -> Swatch {
        self.spec().surfaces[surface as usize]
    }

    /// The five colours tags and chips take in turn.
    pub fn chips(self) -> [Swatch; 5] {
        self.spec().chips
    }

    /// The family's ink, unless it sits within 0.45 of the tile's OKLab
    /// lightness: then ink on tiles lighter than 0.6, paper on darker ones.
    pub fn ink_on(self, tile: Rgb) -> Rgb {
        let ink = self.spec().ink.rgb;
        let l = tile.oklab().l;
        if (ink.oklab().l - l).abs() >= INK_MIN_GAP {
            ink
        } else if l > 0.6 {
            INK.rgb
        } else {
            PAPER.rgb
        }
    }

    /// Secondary ink: the largest OKLab mix of ink toward the tile, up to
    /// 0.38, that keeps 4.5:1.
    pub fn ink2_on(self, tile: Rgb) -> Rgb {
        let (ink, to) = (self.ink_on(tile).oklab(), tile.oklab());
        let at = |t: f64| ink.mix(to, t).rgb();
        let passes = |t: f64| contrast(at(t), tile) >= Kind::Text.ratio();
        if passes(INK2_MIX_MAX) {
            return at(INK2_MIX_MAX);
        }
        let (mut lo, mut hi) = (0.0, INK2_MIX_MAX);
        for _ in 0..BISECTIONS {
            let mid = (lo + hi) / 2.0;
            if passes(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        at(lo)
    }

    /// The card of a held change on `tile`: the held colour, most of the way
    /// to the tile.
    pub fn held_card_on(self, tile: Rgb) -> Rgb {
        let held = self.spec().meaning[Meaning::Held as usize].rgb.oklab();
        let toward = if self.is_dark() { 0.82 } else { 0.72 };
        held.mix(tile.oklab(), toward).rgb()
    }

    /// A meaning colour as drawn on `tile`, fitted by lightness to the
    /// ratio its kind needs.
    pub fn meaning_on(self, meaning: Meaning, tile: Rgb, kind: Kind) -> Rgb {
        let swatch = self.spec().meaning[meaning as usize];
        fit_lightness(swatch.rgb.oklab(), tile, kind.ratio()).rgb()
    }
}

/// The colour with its OKLab lightness moved the least distance away from
/// `on` that reaches `ratio` against it; chroma and hue stay. A colour that
/// already reaches it comes back unchanged.
pub fn fit_lightness(colour: Oklab, on: Rgb, ratio: f64) -> Oklab {
    let at = |l: f64| Oklab { l, ..colour };
    let passes = |l: f64| contrast(at(l).rgb(), on) >= ratio;
    if passes(colour.l) {
        return colour;
    }
    let darker = contrast(Rgb([0; 3]), on) >= contrast(Rgb([255; 3]), on);
    let (mut fail, mut pass) = (colour.l, if darker { 0.0 } else { 1.0 });
    for _ in 0..BISECTIONS {
        let mid = (fail + pass) / 2.0;
        if passes(mid) {
            pass = mid;
        } else {
            fail = mid;
        }
    }
    at(pass)
}

/// Defines each swatch as a constant and lists them all in [`PALETTE`].
macro_rules! palette {
    ($($id:ident $name:literal $hex:literal $oklch:tt;)*) => {
        $(pub const $id: Swatch = sw($name, $hex, $oklch);)*
        /// Every colour of the round 5 palette, in the design file's order,
        /// then the plain ones.
        pub const PALETTE: &[Swatch] = &[$($id),*];
    };
}

palette! {
    LIMEWASH "limewash" 0xD6CEC0 [0.854, 0.021, 81.8];
    SAGE_FELT "sage_felt" 0x93A48E [0.699, 0.037, 138.6];
    CELADON "celadon" 0xA9C4B1 [0.795, 0.04, 154.7];
    BIRCH "birch" 0xEBD9B3 [0.89, 0.054, 85.6];
    LINO "lino" 0xC9B593 [0.781, 0.051, 80.9];
    SMOKED_AMBER "smoked_amber" 0xB8732E [0.617, 0.12, 61.9];
    TUBE_GLOW "tube_glow" 0xFFC46A [0.856, 0.127, 76.2];
    CERAMIC "ceramic" 0xEFE9DD [0.935, 0.017, 84.6];
    INK "ink" 0x1E1A16 [0.221, 0.01, 67.3];
    TEAL_LACQUER "teal_lacquer" 0x123A40 [0.323, 0.045, 208.9];
    STEEL "steel" 0x9AA3A8 [0.71, 0.013, 231.7];
    DARK_GLASS "dark_glass" 0x1D2426 [0.254, 0.011, 216.9];
    NIGHT_INK "night_ink" 0x0B1416 [0.183, 0.014, 213.0];
    PAPER "paper" 0xE9E4D8 [0.919, 0.017, 88.0];
    AMBER_1 "amber_1" 0xFFEFDA [0.959, 0.033, 74.8];
    AMBER_2 "amber_2" 0xFECF8B [0.881, 0.1, 76.1];
    AMBER_3 "amber_3" 0xE2AD5C [0.78, 0.116, 76.2];
    AMBER_4 "amber_4" 0xBE8625 [0.66, 0.126, 75.9];
    AMBER_5 "amber_5" 0x936404 [0.54, 0.112, 76.3];
    AMBER_6 "amber_6" 0x684502 [0.42, 0.087, 75.6];
    AMBER_7 "amber_7" 0x3F2901 [0.3, 0.062, 77.0];
    AMBER_8 "amber_8" 0x201300 [0.199, 0.042, 78.0];
    EMBER_2 "ember_2" 0xFFCBB0 [0.881, 0.07, 48.8];
    EMBER_3 "ember_3" 0xFF9A63 [0.78, 0.14, 48.3];
    EMBER_4 "ember_4" 0xE16C1A [0.66, 0.168, 48.9];
    EMBER_5 "ember_5" 0xAE4F04 [0.54, 0.143, 48.9];
    EMBER_6 "ember_6" 0x7C3601 [0.421, 0.112, 49.0];
    EMBER_7 "ember_7" 0x4C1F01 [0.3, 0.079, 49.3];
    TERRACOTTA_2 "terracotta_2" 0xFFCAB4 [0.88, 0.068, 43.7];
    TERRACOTTA_3 "terracotta_3" 0xE6A68A [0.779, 0.085, 44.6];
    TERRACOTTA_4 "terracotta_4" 0xC28062 [0.661, 0.093, 45.1];
    TERRACOTTA_5 "terracotta_5" 0x9B5C41 [0.54, 0.092, 43.6];
    TERRACOTTA_6 "terracotta_6" 0x713D25 [0.419, 0.082, 44.7];
    TERRACOTTA_7 "terracotta_7" 0x472211 [0.299, 0.063, 44.3];
    TERRACOTTA_8 "terracotta_8" 0x250F05 [0.199, 0.042, 45.8];
    BRASS_2 "brass_2" 0xF4D395 [0.881, 0.087, 82.8];
    BRASS_3 "brass_3" 0xD7B169 [0.779, 0.101, 82.3];
    BRASS_4 "brass_4" 0xB38B39 [0.659, 0.11, 82.5];
    BRASS_5 "brass_5" 0x8D680A [0.541, 0.108, 83.2];
    BRASS_6 "brass_6" 0x644800 [0.421, 0.087, 83.0];
    BRASS_7 "brass_7" 0x3D2A01 [0.3, 0.061, 81.5];
    BRASS_8 "brass_8" 0x1F1400 [0.2, 0.041, 83.2];
    SAGE_2 "sage_2" 0xCEDCCA [0.879, 0.029, 138.7];
    SAGE_3 "sage_3" 0xADBDA8 [0.78, 0.034, 138.2];
    SAGE_7 "sage_7" 0x283125 [0.301, 0.025, 137.9];
    CELADON_2 "celadon_2" 0xC8DECF [0.88, 0.031, 155.9];
    CELADON_3 "celadon_3" 0xA6BFAD [0.781, 0.037, 154.2];
    CELADON_4 "celadon_4" 0x809A88 [0.661, 0.039, 155.0];
    CELADON_6 "celadon_6" 0x3E5345 [0.42, 0.035, 155.4];
    CELADON_7 "celadon_7" 0x233228 [0.3, 0.027, 155.3];
    TEAL_2 "teal_2" 0xBEDFE4 [0.881, 0.035, 207.7];
    TEAL_3 "teal_3" 0x99BFC6 [0.779, 0.042, 210.0];
    TEAL_4 "teal_4" 0x729AA1 [0.659, 0.045, 209.5];
    TEAL_5 "teal_5" 0x50767C [0.54, 0.044, 208.3];
    TEAL_6 "teal_6" 0x325359 [0.419, 0.04, 210.3];
    TEAL_7 "teal_7" 0x1A3236 [0.299, 0.031, 209.2];
    TEAL_8 "teal_8" 0x0A191B [0.201, 0.021, 206.6];
    GRAPHITE_6 "graphite_6" 0x4C4C53 [0.419, 0.012, 285.9];
    GRAPHITE_7 "graphite_7" 0x2D2D32 [0.299, 0.009, 285.8];
    GRAPHITE_8 "graphite_8" 0x161618 [0.201, 0.004, 286.0];
    JUNE_AMBER_CORE "june_amber_core" 0xFFF1D0 [0.961, 0.046, 87.8];
    JUNE_AMBER_BODY "june_amber_body" 0xFFC46A [0.856, 0.127, 76.2];
    JUNE_AMBER_HALO "june_amber_halo" 0xE06A16 [0.656, 0.169, 48.7];
    SUNSET_CORE "sunset_core" 0xFFE3B8 [0.928, 0.064, 78.4];
    SUNSET_BODY "sunset_body" 0xFFB84D [0.831, 0.145, 74.2];
    SUNSET_HALO "sunset_halo" 0x7A2A06 [0.4, 0.119, 40.3];
    NEON_PLASMA_CORE "neon_plasma_core" 0xFFDEDD [0.928, 0.037, 19.9];
    NEON_PLASMA_BODY "neon_plasma_body" 0xFF3300 [0.646, 0.241, 32.6];
    NEON_PLASMA_HALO "neon_plasma_halo" 0x761200 [0.366, 0.136, 32.6];
    P1_GREEN_CORE "p1_green_core" 0xDDFFE9 [0.97, 0.046, 157.1];
    P1_GREEN_BODY "p1_green_body" 0x00FF9C [0.88, 0.211, 156.6];
    P1_GREEN_HALO "p1_green_halo" 0x007645 [0.498, 0.12, 156.4];
    P3_AMBER_CORE "p3_amber_core" 0xFFE5DD [0.941, 0.031, 37.8];
    P3_AMBER_BODY "p3_amber_body" 0xFF8500 [0.74, 0.183, 55.1];
    P3_AMBER_HALO "p3_amber_halo" 0x763A00 [0.418, 0.104, 55.0];
    P4_WHITE_CORE "p4_white_core" 0xFFFFFF [1.0, 0.0, 89.9];
    P4_WHITE_BODY "p4_white_body" 0xE8EEFF [0.95, 0.024, 270.3];
    P4_WHITE_HALO "p4_white_halo" 0x4A5570 [0.451, 0.047, 267.3];
    MINT_CORE "mint_core" 0xE2FFEC [0.974, 0.039, 156.9];
    MINT_BODY "mint_body" 0x9CFFC0 [0.922, 0.128, 155.1];
    MINT_HALO "mint_halo" 0x1F6B45 [0.471, 0.096, 157.3];
    CORAL_CORE "coral_core" 0xFFE1D3 [0.931, 0.038, 46.6];
    CORAL_BODY "coral_body" 0xFF9466 [0.771, 0.143, 43.5];
    CORAL_HALO "coral_halo" 0xC4553A [0.586, 0.149, 34.9];
    HELD_AMBER "held_amber" 0xFFB000 [0.812, 0.17, 76.4];
    VFD_TEAL "vfd_teal" 0x56F0C8 [0.864, 0.142, 172.3];
    WHITE "white" 0xFFFFFF [1.0, 0.0, 0.0];
    WHITE_2 "white_2" 0xF6F6F6 [0.973, 0.0, 0.0];
    WHITE_3 "white_3" 0xEAEAEA [0.937, 0.0, 0.0];
    CHARCOAL "charcoal" 0x282C34 [0.293, 0.016, 264.3];
    CHARCOAL_2 "charcoal_2" 0x323740 [0.336, 0.017, 262.3];
    CHARCOAL_3 "charcoal_3" 0x383E49 [0.363, 0.021, 262.6];
}
