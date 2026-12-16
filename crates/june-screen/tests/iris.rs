use june_screen::State;
use june_screen::colour::{Oklab, Rgb, contrast};
use june_screen::iris::{CHROMA_MIN, HUES, Iris, Setting, clamp, ring_fraction};
use june_screen::palette::{LINO, NIGHT_INK};
use june_screen::relief::{
    BLADE_LIGHT, BLADE_LIP, BLADE_RADIAL, BLADE_UNDER, GLASS_DEPTH, Headroom, INTERIOR,
    INTERIOR_LIP, merge, relief_at, sun_at,
};

/// The states whose ring is narrower than the focus blur, so the collar
/// shows at the edge too.
const NARROW: [State; 4] = [State::Error, State::Quiet, State::Privacy, State::Sleep];

/// Everything the ring meets on `ground`: the ground itself below 54 px,
/// the darkest and lightest blade body beside the aperture, the lit lip on
/// each, and the interior.
fn touching(ground: Rgb) -> [Rgb; 6] {
    let h = Headroom::of(ground);
    let glass = h.apply(GLASS_DEPTH) + h.apply(-BLADE_RADIAL);
    let darkest = glass + h.apply(-BLADE_LIGHT) + h.apply(BLADE_UNDER);
    let lightest = glass + h.apply(BLADE_LIGHT);
    let lip = h.apply(BLADE_LIP);
    let interior = h.apply(GLASS_DEPTH) + h.apply(INTERIOR) + h.apply(INTERIOR_LIP);
    [
        0.0,
        darkest,
        lightest,
        darkest + lip,
        lightest + lip,
        interior,
    ]
    .map(|s| merge(ground, s).rgb())
}

fn near(x: Oklab, y: Oklab) -> bool {
    (x.l - y.l).abs() + (x.a - y.a).abs() + (x.b - y.b).abs() < 1e-9
}

#[test]
fn the_ring_meets_three_to_one_on_everything_it_touches() {
    // Anchors: the design file's own colours for these parts.
    let lino = [0xC9B593, 0x887A62, 0xC7B392, 0xA69578, 0xE7D0A9, 0x908168];
    let night = [0x0B1416, 0x010202, 0x121E21, 0x0D1719, 0x283C40, 0x010303];
    assert_eq!(touching(LINO.rgb), lino.map(Rgb::hex));
    assert_eq!(touching(NIGHT_INK.rgb), night.map(Rgb::hex));

    let mut pairs = 0;
    for setting in Setting::ALL {
        for ground in setting.grounds() {
            for state in State::ALL {
                let iris = Iris::of(setting, state);
                let mut bands = vec![("ring", iris.ring)];
                if NARROW.contains(&state) {
                    bands.push(("collar", iris.collar));
                }
                for (band, colour) in bands {
                    for part in touching(ground) {
                        let ratio = contrast(colour.rgb(), part);
                        assert!(
                            ratio >= 3.0,
                            "{band} {setting:?} {state:?} on {part:?}: {ratio}"
                        );
                        pairs += 1;
                    }
                }
            }
        }
    }
    assert_eq!(pairs, 6 * (11 + 4) * (4 + 4 + 4 + 1));
}

#[test]
fn no_iris_colour_is_white_or_red() {
    let [low, high] = HUES;
    for setting in Setting::ALL {
        for state in State::ALL {
            let iris = Iris::of(setting, state);
            for (band, c) in [
                ("ring", iris.ring),
                ("collar", iris.collar),
                ("centre", iris.centre),
            ] {
                let at = format!("{band} {setting:?} {state:?}");
                assert!(
                    (low - 1e-9..=high + 1e-9).contains(&c.hue()),
                    "{at}: {}",
                    c.hue()
                );
                assert!(c.in_gamut(), "{at}");
                // Below 0.07 only where sRGB has no more chroma to give.
                let more = Oklab::from_lch(c.l, c.chroma() + 1e-3, c.hue());
                assert!(c.chroma() >= CHROMA_MIN - 1e-9 || !more.in_gamut(), "{at}");
            }
        }
    }
    // Red moves to the nearer allowed hue; lightness stays.
    for (hue, to) in [(29.0, 47.0), (5.0, 328.0), (340.0, 328.0), (120.0, 120.0)] {
        let c = clamp(Oklab::from_lch(0.6, 0.1, hue));
        assert!(
            (c.hue() - to).abs() < 1e-9 && (c.l - 0.6).abs() < 1e-12,
            "{hue}"
        );
    }
    let grey = clamp(Oklab::from_lch(0.6, 0.0, 200.0));
    assert!((grey.chroma() - CHROMA_MIN).abs() < 1e-12);
}

#[test]
fn the_merge_keeps_hue_and_stays_in_gamut() {
    for setting in Setting::ALL {
        for ground in setting.grounds() {
            let g = ground.oklab();
            for i in -50..=50 {
                let step = f64::from(i) / 100.0;
                let m = merge(ground, step);
                assert!(m.in_gamut(), "{ground:?} {step}");
                assert!(m.l <= (g.l + step).max(0.0) + 1e-12, "{ground:?} {step}");
                if m.l > 0.0 {
                    assert!((m.hue() - g.hue()).abs() < 1e-9, "{ground:?} {step}");
                }
            }
            // A step the gamut allows lands exactly.
            assert!((merge(ground, -0.03).l - (g.l - 0.03)).abs() < 1e-12);
        }
    }
    // A dark ground has little room below it, so its relief leans on light.
    let h = Headroom::of(NIGHT_INK.rgb);
    assert!(
        (h.down - 0.533).abs() < 1e-3 && (h.up - 1.28).abs() < 1e-3,
        "{h:?}"
    );
    assert_eq!(Headroom::of(LINO.rgb), Headroom { down: 1.0, up: 1.0 });
}

#[test]
fn relief_fades_and_the_sun_grows_down_the_size_ladder() {
    let ladder = [
        (512.0, 1.0, 0.0),
        (54.0, 1.0, 0.0),
        (40.0, 0.631, 0.259),
        (32.0, 0.286, 0.741),
        (24.0, 0.038, 1.0),
        (20.0, 0.0, 1.0),
    ];
    for (px, relief, sun) in ladder {
        assert!((relief_at(px) - relief).abs() < 5e-4, "relief at {px}");
        assert!((sun_at(px) - sun).abs() < 5e-4, "sun at {px}");
    }
}

#[test]
fn the_ring_is_never_under_five_and_a_half_pixels() {
    assert_eq!(ring_fraction(512.0), 0.30);
    for r in 9..=512 {
        let r = f64::from(r);
        let ring = ring_fraction(r);
        assert!(
            ring * r >= 5.5 - 1e-9 && (0.30..=0.65).contains(&ring),
            "{r}"
        );
    }
    let iris = Iris::of(Setting::Ceramic, State::Working);
    for r in [9.0, 18.0, 60.0, 512.0] {
        let ring = ring_fraction(r);
        assert!(near(iris.at(1.0, ring, 1.0), iris.ring), "edge at {r}");
        assert!(near(iris.at(0.0, ring, 1.0), iris.centre), "middle at {r}");
        // The heartbeat lifts the centre and leaves the ring.
        assert!((iris.at(0.0, ring, 1.08).l - iris.centre.l - 0.008).abs() < 1e-9);
        assert!(near(iris.at(1.0, ring, 1.08), iris.ring));
    }
}
