use june_screen::colour::{ColourSpring, LENS_SETTLE, Oklab, Rgb, blackbody, contrast};

fn closed_form(t: f64, settle: f64) -> f64 {
    let w = 5.834 / settle;
    1.0 - (1.0 + w * t) * (-w * t).exp()
}

fn channels(c: Oklab) -> [f64; 3] {
    [c.l, c.a, c.b]
}

#[test]
fn srgb_primaries_land_on_the_published_oklab_values() {
    let cases = [
        (0xFF_FF_FF, [1.0, 0.0, 0.0]),
        (0xFF_00_00, [0.627_96, 0.224_86, 0.125_85]),
        (0x00_FF_00, [0.866_44, -0.233_89, 0.179_50]),
        (0x00_00_FF, [0.452_01, -0.032_46, -0.311_53]),
    ];
    for (hex, want) in cases {
        let got = channels(Rgb::hex(hex).oklab());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 5e-4, "{hex:06X}: {got:?} against {want:?}");
        }
    }
}

#[test]
fn every_grid_colour_survives_the_round_trip() {
    let steps: Vec<u8> = (0..=255).step_by(17).collect();
    for &r in &steps {
        for &g in &steps {
            for &b in &steps {
                let c = Rgb([r, g, b]);
                assert_eq!(c.oklab().rgb(), c);
            }
        }
    }
}

#[test]
fn mixing_is_in_oklab_not_srgb() {
    let black = Rgb::hex(0x00_00_00).oklab();
    let white = Rgb::hex(0xFF_FF_FF).oklab();
    // OKLab's mid grey; an sRGB mix would give 0x808080.
    assert_eq!(black.mix(white, 0.5).rgb(), Rgb::hex(0x63_63_63));
    let ink = Rgb::hex(0x3D_2A_01).oklab();
    let tile = Rgb::hex(0xC9_B5_93).oklab();
    assert_eq!(ink.mix(tile, 0.0).rgb(), Rgb::hex(0x3D_2A_01));
    assert_eq!(ink.mix(tile, 1.0).rgb(), Rgb::hex(0xC9_B5_93));
}

#[test]
fn contrast_matches_the_wcag_boundary() {
    let white = Rgb::hex(0xFF_FF_FF);
    assert!((contrast(Rgb::hex(0x00_00_00), white) - 21.0).abs() < 1e-9);
    // The darkest grey on white that passes AA body text, and the one after it.
    assert!(contrast(Rgb::hex(0x76_76_76), white) >= 4.5);
    assert!(contrast(Rgb::hex(0x77_77_77), white) < 4.5);
    let (x, y) = (Rgb::hex(0xDB_66_14), Rgb::hex(0xEF_E9_DD));
    assert_eq!(contrast(x, y), contrast(y, x));
}

#[test]
fn the_lens_eases_each_channel_on_the_spring_curve_without_overshoot() {
    let from = Rgb::hex(0xC9_B5_93).oklab();
    let to = Rgb::hex(0x47_22_11).oklab();
    for dt in [0.001, 0.016] {
        let mut lens = ColourSpring::new(from, LENS_SETTLE, false);
        lens.set_target(to);
        let ticks = (3.0 / dt) as usize;
        for tick in 1..=ticks {
            lens.step(dt);
            let t = tick as f64 * dt;
            let share = closed_form(t, LENS_SETTLE);
            for ((now, a), b) in channels(lens.value())
                .iter()
                .zip(channels(from))
                .zip(channels(to))
            {
                assert!((now - (a + (b - a) * share)).abs() < 1e-9, "t {t}");
                assert!((now - a).abs() <= (b - a).abs() + 1e-12, "overshoot at {t}");
            }
        }
        assert!(lens.is_settled());
        assert_eq!(lens.value().rgb(), to.rgb());
    }
}

#[test]
fn a_new_surface_mid_move_bends_the_path_without_a_jump() {
    let mut lens = ColourSpring::new(Rgb::hex(0xC9_B5_93).oklab(), LENS_SETTLE, false);
    lens.set_target(Rgb::hex(0x47_22_11).oklab());
    for _ in 0..20 {
        lens.step(0.016);
    }
    let before = lens.value();
    lens.set_target(Rgb::hex(0x0A_19_1B).oklab());
    assert_eq!(lens.value(), before);
    lens.step(0.016);
    let moved = channels(lens.value())
        .iter()
        .zip(channels(before))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(moved < 0.02, "moved {moved} in one frame");
    assert!(!lens.is_settled());
}

#[test]
fn reduce_motion_cuts_to_the_new_colour() {
    let to = Rgb::hex(0x47_22_11).oklab();
    let mut lens = ColourSpring::new(Rgb::hex(0xC9_B5_93).oklab(), LENS_SETTLE, true);
    lens.set_target(to);
    assert_eq!(lens.value(), to);
    assert!(lens.is_settled());
}

#[test]
fn black_body_light_sits_on_the_published_planckian_locus() {
    // CIE 1931 chromaticities of the Planckian locus.
    let cases = [
        (2000.0, [0.5267, 0.4133]),
        (3000.0, [0.4369, 0.4041]),
        (5000.0, [0.3451, 0.3516]),
    ];
    for (kelvin, want) in cases {
        let [r, g, b] = blackbody(kelvin);
        let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
        let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175 * b;
        let z = 0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b;
        let got = [x / (x + y + z), y / (x + y + z)];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-3, "{kelvin} K: {got:?} against {want:?}");
        }
        assert_eq!(r.max(g).max(b), 1.0, "{kelvin} K is not normalised");
    }
    assert_eq!(blackbody(1000.0), blackbody(1667.0));
}
