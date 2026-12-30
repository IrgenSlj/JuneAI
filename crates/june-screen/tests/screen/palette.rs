use june_screen::colour::{Oklab, Rgb, contrast};
use june_screen::palette::{
    CERAMIC, CHARCOAL, EMBER_4, Family, INK, INK2_MIX_MAX, Kind, Meaning, PALETTE, PAPER,
    SMOKED_AMBER, Surface, Swatch, TEAL_7, TERRACOTTA_5, TERRACOTTA_6, TUBE_GLOW, WHITE,
    fit_lightness,
};

/// Every surface and chip of a family: all that text sits on.
fn tiles(family: Family) -> Vec<Swatch> {
    let surfaces = Surface::ALL.map(|s| family.surface(s));
    surfaces.into_iter().chain(family.chips()).collect()
}

#[test]
fn every_swatch_matches_its_oklch() {
    assert_eq!(PALETTE.len(), 92);
    for (i, s) in PALETTE.iter().enumerate() {
        assert!(PALETTE[..i].iter().all(|o| o.name != s.name), "{}", s.name);
        let [l, c, h] = s.oklch;
        let got = s.rgb.oklab();
        let (a, b) = (c * h.to_radians().cos(), c * h.to_radians().sin());
        let off = (got.l - l).hypot(got.a - a).hypot(got.b - b);
        assert!(off <= 0.002, "{}: {off}", s.name);
    }
}

#[test]
fn every_role_meets_its_ratio_on_every_tile_in_every_family() {
    let mut pairs = 0;
    for family in Family::ALL {
        for tile in tiles(family) {
            let on = |c: Rgb| contrast(c, tile.rgb);
            let at = format!("{family:?} on {}", tile.name);
            assert!(on(family.ink_on(tile.rgb)) >= 4.5, "ink, {at}");
            assert!(on(family.ink2_on(tile.rgb)) >= 4.5, "ink2, {at}");
            for meaning in Meaning::ALL {
                for kind in [Kind::Text, Kind::Large, Kind::Graphic] {
                    let ratio = on(family.meaning_on(meaning, tile.rgb, kind));
                    assert!(ratio >= kind.ratio(), "{meaning:?} as {kind:?}, {at}");
                }
            }
            pairs += 17;
        }
    }
    assert_eq!(pairs, 17 * 20 * 5);
}

#[test]
fn a_fixed_secondary_mix_fails_smoked_amber_and_the_solved_one_mixes_as_far_as_it_can() {
    let family = Family::SmokedAmber;
    let fixed = |tile: Rgb| {
        let ink = family.ink_on(tile).oklab();
        contrast(ink.mix(tile.oklab(), INK2_MIX_MAX).rgb(), tile)
    };
    let failing: Vec<&str> = tiles(family)
        .iter()
        .filter(|t| fixed(t.rgb) < 4.5)
        .map(|t| t.name)
        .collect();
    assert!(!failing.is_empty());

    // Where the full mix keeps 4.5:1 the solved ink is that mix; elsewhere
    // it stands nearer the ink, and a little further toward the tile fails.
    for tile in tiles(family) {
        let solved = family.ink2_on(tile.rgb);
        let ink = family.ink_on(tile.rgb).oklab();
        if fixed(tile.rgb) >= 4.5 {
            assert_eq!(solved, ink.mix(tile.rgb.oklab(), INK2_MIX_MAX).rgb());
        } else {
            let t = ((solved.oklab().l - ink.l) / (tile.rgb.oklab().l - ink.l)).abs();
            assert!(t < INK2_MIX_MAX, "{}: {t}", tile.name);
            let further = ink.mix(tile.rgb.oklab(), t + 0.02).rgb();
            assert!(contrast(further, tile.rgb) < 4.5, "{}: {t}", tile.name);
        }
    }
}

#[test]
fn ink_follows_the_rule_and_the_designs_named_exceptions() {
    let amber = Family::SmokedAmber;
    assert_eq!(amber.ink_on(INK.rgb), CERAMIC.rgb);
    assert_eq!(amber.ink_on(SMOKED_AMBER.rgb), INK.rgb);
    assert_eq!(amber.ink_on(TUBE_GLOW.rgb), INK.rgb);
    assert_eq!(Family::Ceramic.ink_on(TEAL_7.rgb), PAPER.rgb);
    assert_eq!(Family::Observatory.ink_on(TEAL_7.rgb), PAPER.rgb);

    // Neither ink nor paper reads on terracotta 5, so where the design puts
    // it the evening family takes the next ramp step.
    let tile = TERRACOTTA_5.rgb;
    assert!(contrast(PAPER.rgb, tile) < 4.5 && contrast(INK.rgb, tile) < 4.5);
    for surface in [Surface::Image, Surface::AsciiArt, Surface::You] {
        assert_eq!(amber.surface(surface), TERRACOTTA_6);
    }
}

#[test]
fn fitting_moves_lightness_only_and_leaves_a_passing_colour_alone() {
    let ember = EMBER_4.rgb.oklab();
    for tile in [CERAMIC.rgb, INK.rgb, TEAL_7.rgb, SMOKED_AMBER.rgb] {
        for ratio in [3.0, 4.5] {
            let fitted = fit_lightness(ember, tile, ratio);
            assert_eq!((fitted.a, fitted.b), (ember.a, ember.b));
            assert!(contrast(fitted.rgb(), tile) >= ratio);
            if contrast(EMBER_4.rgb, tile) >= ratio {
                assert_eq!(fitted, ember);
            } else {
                let back = Oklab {
                    l: fitted.l + (ember.l - fitted.l) * 0.02,
                    ..fitted
                };
                assert!(contrast(back.rgb(), tile) < ratio, "{tile:?} {ratio}");
            }
        }
    }
}

#[test]
fn a_held_card_reads_and_stands_out_in_every_family() {
    for family in Family::ALL {
        let tile = family.surface(Surface::Conversation).rgb;
        let card = family.held_card_on(tile);
        assert!(contrast(family.ink_on(card), card) >= 4.5, "{family:?}");
        assert!(contrast(family.ink2_on(card), card) >= 4.5, "{family:?}");
        let edge = family.meaning_on(Meaning::Held, tile, Kind::Graphic);
        assert!(contrast(edge, tile) >= 3.0, "{family:?}");
        assert_ne!(card, tile);
    }
}

#[test]
fn a_bright_screen_is_white_and_a_dark_one_charcoal_behind_everything_but_the_messages() {
    for (dark, main) in [(false, WHITE), (true, CHARCOAL)] {
        let family = Family::plain(dark);
        assert_eq!(family.is_dark(), dark);
        for surface in Surface::ALL {
            let is_message = matches!(surface, Surface::You | Surface::June);
            assert_eq!(family.surface(surface) == main, !is_message, "{surface:?}");
        }
        assert_ne!(family.surface(Surface::You), family.surface(Surface::June));
    }
}
