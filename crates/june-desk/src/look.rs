//! The eye shader's inputs for one frame. Design round 5's reference
//! renderer works out these values once per frame and the rest per pixel;
//! the desk does the same, here on the CPU and in `eye.wgsl` on the GPU.
//! Lengths are in half the eye's box, as there.

use june_screen::Frame;
use june_screen::colour::{Oklab, Rgb, blackbody};
use june_screen::iris::clamp_hue;
use june_screen::palette::{MINT_BODY, SUNSET_BODY, Swatch, TEAL_3};
use june_screen::relief::{Headroom, relief_at, smoothstep, sun_at};
use std::f64::consts::PI;

/// The glass radius.
pub const GLASS: f64 = 0.88;
/// The iris blades.
pub const BLADES: u32 = 7;
/// Vec4s in the uniform block, in `eye.wgsl`'s order.
pub const BLOCK: usize = 20;
/// The block's row of blur radii, in samples, and glow levels.
pub const GLOW: usize = 13;
/// The largest eye drawn with 4 × 4 samples a pixel; larger ones take one.
pub const FINE_UP_TO: u32 = 128;

const PEAK: f64 = 1.6;
const TWIST: f64 = 0.25;
const GRAIN_CELLS: f64 = 7.0;
const LEAK: f64 = 0.05;
const GLINT_ANGLE: f64 = -152.0;
const GLINT_RHO: f64 = 0.50;
const GLINT_PARALLAX: f64 = 0.28;
const GLINT_R0: f64 = 0.035;
const GLINT_R1: f64 = 0.045;
const GLINT_I0: f64 = 0.04;
const GLINT_I1: f64 = 0.30;
/// How far the glint leaves the core's colour toward the lens, neutral here.
const GLINT_SURFACE: f64 = 0.45;
/// The glint's least OKLab chroma, and its hue when it has none.
const GLINT_CHROMA: f64 = 0.05;
const GLINT_HUE: f64 = 74.0;
/// The focus blur's sigma at focus 0.
const FOCUS_SIGMA: f64 = 0.16;
/// The halo's sigma: the first, plus the corona times the second.
const HALO_SIGMA: [f64; 2] = [0.06, 0.22];
/// The halo's source: the iris's colour times brightness times this.
const HALO_SOURCE: f64 = 0.30;
/// The ghosts, images of the aperture between the lens elements, from the
/// design file's `eye.reflection`: each centred at minus `g` times the
/// core's offset, `scale` times the aperture's apothem, with its
/// intensity and coating.
const GHOSTS: [(f64, f64, f64, Swatch); 3] = [
    (0.60, 1.35, 0.040, MINT_BODY),
    (-0.35, 0.50, 0.060, SUNSET_BODY),
    (1.30, 0.80, 0.030, TEAL_3),
];
const GHOST_COAT: f64 = 0.6;
/// The ghosts fade in as the core leaves the axis by this much.
const GHOST_SEPARATION: f64 = 0.12;
/// Each ghost turns this much further than the one before.
const GHOST_TURN: f64 = 0.18;

/// Where and how large the eye is drawn: `n` pixels square from `origin`,
/// at `scale` pixels a point, on a ground of `ground`. Relief and the sun
/// follow the size in points, the design's pixels. `encode` asks the shader
/// for sRGB-encoded output, for a target that does not encode itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub n: u32,
    pub scale: f64,
    pub origin: [u32; 2],
    pub ground: Rgb,
    pub encode: bool,
}

impl Target {
    /// Samples per pixel along each axis.
    pub fn samples(&self) -> u32 {
        if self.n <= FINE_UP_TO { 4 } else { 1 }
    }
}

/// The uniform block for `frame` drawn at `target`. `churn` is the churn
/// phase in turns, not wrapped, so the texture never jumps.
pub fn block(frame: &Frame, churn: f64, target: Target) -> [[f32; 4]; BLOCK] {
    let n = f64::from(target.n);
    let points = n / target.scale.max(1e-3);
    let ss = target.samples();
    let px = 2.0 / (n * f64::from(ss));
    let blades = f64::from(BLADES);
    let close = frame.close.clamp(0.0, 1.0);
    let ap = frame.aperture;
    let ra = ap * GLASS * (1.0 - close);
    let th = -PI / 2.0 + TWIST * (1.0 - ap * (1.0 - close)) * (2.0 * PI / blades);
    let apo = ra * (PI / blades).cos();
    let [gx, gy] = frame.gaze;
    let gl = gx.hypot(gy);
    let dir = if gl > 1e-5 {
        [gx / gl, gy / gl]
    } else {
        [1.0, 0.0]
    };
    let squash = (1.0 - gl * gl).max(0.05).sqrt();
    let rc = frame.core_size;
    let pulse = frame.pulse;
    let bri = frame.brightness / pulse;
    let light = bri * PEAK * pulse;
    let core = core_colour(frame.kelvin);
    let glint = glint_colour(core);
    let (gcx, gcy) = {
        let (sin, cos) = GLINT_ANGLE.to_radians().sin_cos();
        (
            GLINT_RHO * GLASS * cos - GLINT_PARALLAX * gx * GLASS,
            GLINT_RHO * GLASS * sin - GLINT_PARALLAX * gy * GLASS,
        )
    };
    let grad = (GLASS * (GLINT_R0 + GLINT_R1 * bri) * (1.0 - 0.3 * close)).max(0.9 * px);
    let glv = (GLINT_I0 + GLINT_I1 * (bri / 0.7).min(1.0)) * (1.0 - 0.5 * close);
    let ground = target.ground.linear();
    let lg = target.ground.oklab().l.max(0.02);
    let room = Headroom::of(target.ground);
    let iris = frame.iris;
    let ring_dark = if iris.ring.l < lg { 1.0 } else { 0.0 };
    let lab = |c: Oklab| [c.l, c.a, c.b];
    let sun = sun_at(points);
    let u = 1.0 / px;
    let focus_sigma = (1.0 - frame.focus.clamp(0.0, 1.0)) * FOCUS_SIGMA * u;
    let halo_sigma = focus_sigma.hypot((HALO_SIGMA[0] + HALO_SIGMA[1] * frame.corona) * u);
    let offset = [gx * GLASS, gy * GLASS];
    let ghost_level = if frame.reflection > 0.0 && ra > 0.5 * px {
        let wide = (ap * (1.0 - close) / 0.35).min(1.0);
        let apart = smoothstep(0.0, GHOST_SEPARATION, offset[0].hypot(offset[1]));
        frame.reflection * light * wide * apart * (1.0 - sun)
    } else {
        0.0
    };
    let ghosts: [[[f64; 4]; 2]; 3] = std::array::from_fn(|i| {
        let (g, scale, intensity, coat) = GHOSTS[i];
        let coat = normalise(coat.rgb.linear());
        let lit = |k: usize| {
            (core[k] * (1.0 - GHOST_COAT) + coat[k] * GHOST_COAT) * intensity * ghost_level
        };
        [
            [
                -g * offset[0],
                -g * offset[1],
                apo * scale,
                th + GHOST_TURN * i as f64,
            ],
            [lit(0), lit(1), lit(2), 0.006 + 0.02 * scale],
        ]
    });
    let rows: [[f64; 4]; BLOCK] = [
        [n, f64::from(ss), rc, blades],
        [ra, apo, th, close],
        [gx * GLASS, gy * GLASS, dir[0], dir[1]],
        [
            squash,
            GRAIN_CELLS / rc.max(0.05),
            LEAK * close * close,
            light,
        ],
        [ground[0], ground[1], ground[2], lg],
        [room.down, room.up, relief_at(points), sun],
        [core[0], core[1], core[2], frame.corona],
        [glint[0], glint[1], glint[2], glv],
        [gcx, gcy, grad, gcy.atan2(gcx)],
        with(lab(iris.ring), ring_dark),
        with(lab(iris.collar), churn),
        with(lab(iris.centre), pulse),
        [
            bri,
            if target.encode { 1.0 } else { 0.0 },
            f64::from(target.origin[0]),
            f64::from(target.origin[1]),
        ],
        [
            box_radius(focus_sigma),
            box_radius(halo_sigma),
            frame.brightness * HALO_SOURCE,
            ghost_level,
        ],
        ghosts[0][0],
        ghosts[0][1],
        ghosts[1][0],
        ghosts[1][1],
        ghosts[2][0],
        ghosts[2][1],
    ];
    rows.map(|row| row.map(|v| v as f32))
}

/// The radius of the box that, run three times, blurs like a Gaussian of
/// `sigma` samples; 0 below the reference renderer's least blur.
fn box_radius(sigma: f64) -> f64 {
    if sigma < 0.35 {
        return 0.0;
    }
    let width = (4.0 * sigma * sigma + 1.0).sqrt();
    ((width - 1.0) / 2.0 + 0.5).floor().max(1.0)
}

/// The block as the bytes the GPU reads: little-endian `f32`s.
pub fn bytes(block: &[[f32; 4]; BLOCK]) -> Vec<u8> {
    block
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn with([a, b, c]: [f64; 3], d: f64) -> [f64; 4] {
    [a, b, c, d]
}

/// The eye's light at `kelvin`, linear, its hue kept in 47–328°.
pub fn core_colour(kelvin: f64) -> [f64; 3] {
    let light = blackbody(kelvin);
    let ok = Oklab::from_linear(light);
    if ok.chroma() <= 1e-4 {
        return light;
    }
    Oklab::from_lch(ok.l, ok.chroma(), clamp_hue(ok.hue()))
        .linear()
        .map(|v| v.max(0.0))
}

/// The glint's colour: the core's light partly toward a neutral lens,
/// largest channel 1, never short of a little chroma.
pub fn glint_colour(core: [f64; 3]) -> [f64; 3] {
    let m = max(core);
    let mixed = core.map(|c| {
        let c = if m > 0.0 { c / m } else { 1.0 };
        c * (1.0 - GLINT_SURFACE) + GLINT_SURFACE
    });
    let mixed = normalise(mixed);
    let ok = Oklab::from_linear(mixed);
    if ok.chroma() >= GLINT_CHROMA {
        return mixed;
    }
    let hue = if ok.chroma() > 0.005 {
        ok.hue()
    } else {
        GLINT_HUE
    };
    normalise(
        Oklab::from_lch(ok.l, GLINT_CHROMA, hue)
            .linear()
            .map(|v| v.max(0.0)),
    )
}

fn max(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2])
}

fn normalise(c: [f64; 3]) -> [f64; 3] {
    let m = max(c);
    c.map(|v| v / m)
}
