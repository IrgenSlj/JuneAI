//! The merge: the eye is drawn in the colour under it. Housing, blades and
//! interior are OKLab lightness steps on that ground, so they keep their
//! depth on any surface while only the iris carries colour. The steps below
//! are at full relief; [`Headroom`] scales them to what the ground allows,
//! [`merge`] turns a step into a colour of the ground's hue, and the size
//! ladder fades the relief and grows the logo's sun as the eye gets small.

use crate::colour::{Oklab, Rgb};

// Full-relief steps, by the part of the eye that shows them. The renderer
// shapes each one per pixel; a shaped step goes through `Headroom::apply`.
pub const HOUSING_OCCLUSION: f64 = -0.18;
pub const HOUSING_RIM: f64 = 0.10;
pub const HOUSING_OUTER: f64 = 0.05;
/// Over everything behind the glass: blades and interior.
pub const GLASS_DEPTH: f64 = -0.04;
pub const GLASS_VIGNETTE: f64 = -0.06;
/// Light on a blade by its angle, from −1 to 1 of this.
pub const BLADE_LIGHT: f64 = 0.06;
/// Light along a blade, from −1 at the aperture to 1 at the glass.
pub const BLADE_RADIAL: f64 = 0.025;
/// Shadow where a blade passes under the one before it.
pub const BLADE_UNDER: f64 = -0.07;
pub const BLADE_SEAM: f64 = -0.13;
pub const BLADE_EDGE: f64 = 0.08;
/// The aperture's lit edge.
pub const BLADE_LIP: f64 = 0.09;
pub const INTERIOR: f64 = -0.08;
pub const INTERIOR_LIP: f64 = -0.05;
pub const GRAIN: f64 = 0.006;

/// How far a ground lets the relief go: darkening is scaled by `down`,
/// lightening by `up`. A dark ground has little room below it, so its
/// relief leans on light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Headroom {
    pub down: f64,
    pub up: f64,
}

impl Headroom {
    pub fn of(ground: Rgb) -> Headroom {
        let l = ground.oklab().l;
        let down = ((l - 0.05) / 0.25).clamp(0.35, 1.0);
        let up = ((0.99 - l) / 0.12).clamp(0.25, 1.0) * (1.0 + 0.6 * (1.0 - down));
        Headroom { down, up }
    }

    /// A shaped step scaled for this ground.
    pub fn apply(self, step: f64) -> f64 {
        if step < 0.0 {
            step * self.down
        } else {
            step * self.up
        }
    }
}

/// The ground moved `step` in OKLab lightness with its hue kept: linear sRGB
/// scaled as one, stopping short of the gamut's top and at black.
pub fn merge(ground: Rgb, step: f64) -> Oklab {
    let g = ground.oklab();
    let brightest = ground.linear().into_iter().fold(0.0, f64::max);
    if g.l <= 0.0 || brightest <= 0.0 {
        return g;
    }
    let scale = ((g.l + step) / g.l).clamp(0.0, (1.0 / brightest).cbrt());
    Oklab {
        l: g.l * scale,
        a: g.a * scale,
        b: g.b * scale,
    }
}

/// How much of its relief an eye `px` wide shows: all of it down to the
/// rail's 54 px, none by 20.
pub fn relief_at(px: f64) -> f64 {
    smoothstep(20.0, 54.0, px)
}

/// How far an eye `px` wide has become the logo's sun: the seven blades
/// hold down to 48 px, and by 24 px the aperture is the iris's disc.
pub fn sun_at(px: f64) -> f64 {
    1.0 - smoothstep(24.0, 48.0, px)
}

/// 0 below `from`, 1 above `to`, and an S-curve between.
pub(crate) fn smoothstep(from: f64, to: f64, x: f64) -> f64 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
