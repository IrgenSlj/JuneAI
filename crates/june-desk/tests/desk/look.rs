//! The eye shader and its inputs, without a GPU: the shader compiles and
//! validates, its constants are the design's, and the per-frame values keep
//! the design's rules.

use june_desk::gpu::SHADER;
use june_desk::look::{BLOCK, GLOW, Target, block, bytes, core_colour, glint_colour};
use june_screen::colour::{Oklab, Rgb};
use june_screen::palette::{Family, Surface};
use june_screen::relief;
use june_screen::{Eye, Frame};
use wgpu::naga;

#[test]
fn the_shader_parses_and_validates() {
    let module = naga::front::wgsl::parse_str(SHADER).expect("eye.wgsl parses");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("eye.wgsl validates");
    let fields = SHADER
        .split("struct Eye {")
        .nth(1)
        .and_then(|rest| rest.split('}').next())
        .expect("the uniform block")
        .matches("vec4<f32>")
        .count();
    assert_eq!(fields, BLOCK);
}

#[test]
fn the_shader_steps_are_the_relief_module_steps() {
    let constant = |name: &str| -> f64 {
        let line = SHADER
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: f32 = ")))
            .unwrap_or_else(|| panic!("const {name}"));
        line.split(" = ")
            .nth(1)
            .and_then(|v| v.trim_end_matches(';').parse().ok())
            .expect(name)
    };
    for (name, value) in [
        ("OCCLUSION", relief::HOUSING_OCCLUSION),
        ("RIM", relief::HOUSING_RIM),
        ("OUTER", relief::HOUSING_OUTER),
        ("DEPTH", relief::GLASS_DEPTH),
        ("VIGNETTE", relief::GLASS_VIGNETTE),
        ("BLADE", relief::BLADE_LIGHT),
        ("RADIAL", relief::BLADE_RADIAL),
        ("UNDER", relief::BLADE_UNDER),
        ("SEAM", relief::BLADE_SEAM),
        ("EDGE", relief::BLADE_EDGE),
        ("LIP", relief::BLADE_LIP),
        ("INTERIOR", relief::INTERIOR),
        ("INTERIOR_LIP", relief::INTERIOR_LIP),
        ("GRAIN", relief::GRAIN),
    ] {
        assert_eq!(constant(name), value, "{name}");
    }
}

fn frame() -> Frame {
    let mut eye = Eye::new(3, false);
    eye.tick(1.0 / 60.0)
}

fn target(n: u32, ground: Rgb) -> Target {
    Target {
        n,
        scale: 2.0,
        origin: [10, 20],
        ground,
        encode: true,
    }
}

#[test]
fn the_block_carries_the_frame_the_size_and_the_ground() {
    let rail = Family::Ceramic.surface(Surface::Rail).rgb;
    let small = block(&frame(), 0.25, target(108, rail));
    let large = block(&frame(), 0.25, target(1008, rail));
    assert_eq!(small[0][1], 4.0, "a rail eye takes 16 samples a pixel");
    assert_eq!(large[0][1], 1.0);
    assert_eq!(
        small[5][2],
        relief::relief_at(54.0) as f32,
        "relief follows points"
    );
    assert_eq!(small[5][3], relief::sun_at(54.0) as f32);
    assert_eq!(small[4][3], rail.oklab().l.max(0.02) as f32);
    assert_eq!(small[10][3], 0.25, "the churn is passed unwrapped");
    assert_eq!(
        small[12],
        [
            frame().brightness as f32 / frame().pulse as f32,
            1.0,
            10.0,
            20.0
        ]
    );
    assert_eq!(bytes(&small).len(), BLOCK * 16);
    assert_eq!(bytes(&small)[..4], 108f32.to_le_bytes());

    let mut shut = frame();
    shut.close = 1.0;
    let shut = block(&shut, 0.0, target(108, rail));
    assert_eq!(shut[1][0], 0.0, "shut blades leave no opening");
}

#[test]
fn the_glow_rows_carry_the_blurs_and_the_ghosts() {
    let rail = Family::Ceramic.surface(Surface::Rail).rgb;
    let mut eye = frame();
    eye.focus = 1.0;
    eye.corona = 0.0;
    eye.reflection = 0.0;
    eye.gaze = [0.0, 0.0];
    let still = block(&eye, 0.0, target(108, rail));
    assert_eq!(
        still[GLOW][0], 0.0,
        "in focus, the glass takes no blur pass"
    );
    assert_eq!(still[GLOW][3], 0.0, "no reflection, no ghosts");

    // 108 pixels at 4 samples a pixel give 216 samples a unit. Focus 0.85
    // blurs by 0.15 x 0.16 x 216 = 5.18 samples, three boxes of radius 5;
    // the halo adds 0.06 x 216, hypot 13.96, radius 13.
    eye.focus = 0.85;
    let soft = block(&eye, 0.0, target(108, rail));
    assert_eq!(soft[GLOW][..2], [5.0, 13.0]);

    eye.reflection = 0.5;
    let centred = block(&eye, 0.0, target(108, rail));
    assert_eq!(centred[GLOW][3], 0.0, "a centred core casts no ghost apart");
    eye.gaze = [0.3, -0.2];
    let aside = block(&eye, 0.0, target(108, rail));
    assert!(aside[GLOW][3] > 0.0);
    for (ghost, g) in [0.60f32, -0.35, 1.30].into_iter().enumerate() {
        let at = aside[GLOW + 1 + 2 * ghost];
        for axis in 0..2 {
            assert!(
                (at[axis] + g * aside[2][axis]).abs() < 1e-6,
                "ghost {ghost} mirrors the core through the centre"
            );
        }
        assert!(aside[GLOW + 2 + 2 * ghost][..3].iter().all(|&c| c > 0.0));
    }
}

#[test]
fn the_light_and_the_glint_keep_the_iris_hues() {
    for kelvin in [1800.0, 2700.0, 4000.0, 6500.0] {
        let core = Oklab::from_linear(core_colour(kelvin));
        let hue = core.hue();
        // Clipping a negative channel to 0 moves the hue a little.
        assert!(
            (47.0 - 0.01..=328.0 + 0.01).contains(&hue),
            "{kelvin} K at {hue}°"
        );
        let glint = glint_colour(core_colour(kelvin));
        assert!((glint.iter().cloned().fold(0.0, f64::max) - 1.0).abs() < 1e-9);
        // The floor of 0.05 comes before the last normalise, as in the
        // reference renderer, which takes a little from a near-white glint.
        let chroma = Oklab::from_linear(glint).chroma();
        assert!(chroma >= 0.045, "{kelvin} K glint at {chroma}");
    }
}
