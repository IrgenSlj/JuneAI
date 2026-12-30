//! The whole window, drawn without a screen: its colours.

use eframe::App;
use eframe::egui::epaint::Shape;
use eframe::egui::{Color32, Context, Pos2, RawInput, Rect, Theme, Vec2};
use june_desk::app::{Desk, Opens, Options};
use june_desk::replay::Replay;
use june_screen::iris::Hues;
use june_screen::palette::{CHARCOAL, Family, LIMEWASH, WHITE};

const DAY: &str = include_str!("../../../../tests/fixtures/desk/day.events.jsonl");
const SIZE: Vec2 = Vec2::new(1200.0, 720.0);

/// The colour behind the window's words after a frame under each of `themes`.
fn grounds(family: Option<Family>, themes: &[Option<Theme>]) -> Vec<Color32> {
    let ctx = Context::default();
    let options = Options {
        family,
        hues: Hues::Warm,
        reduce_motion: true,
        seed: 1,
        stats: None,
    };
    let creation = eframe::CreationContext::_new_kittest(ctx.clone());
    let opens = Opens::Recording(Replay::parse(DAY).unwrap());
    let mut desk = Desk::new(&creation, opens, options);
    let mut frame = eframe::Frame::_new_kittest();
    let mut time = 0.0;
    let ground = |theme: &Option<Theme>| {
        time += 0.1;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SIZE)),
            time: Some(time),
            system_theme: *theme,
            ..RawInput::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            desk.logic(ui.ctx(), &mut frame);
            desk.ui(ui, &mut frame);
        });
        output.textures_delta.clear();
        let behind = output.shapes.iter().find_map(|shape| match &shape.shape {
            Shape::Rect(rect) if rect.rect.width() >= SIZE.x => Some(rect.fill),
            _ => None,
        });
        behind.expect("a colour behind it all")
    };
    themes.iter().map(ground).collect()
}

#[test]
fn the_window_is_white_or_charcoal_as_the_computer_is_and_changes_with_it() {
    let colour = |swatch: june_screen::palette::Swatch| {
        let [r, g, b] = swatch.rgb.0;
        Color32::from_rgb(r, g, b)
    };
    let (white, dark) = (colour(WHITE), colour(CHARCOAL));
    let themes = [
        None,
        Some(Theme::Dark),
        Some(Theme::Dark),
        Some(Theme::Light),
    ];
    assert_eq!(grounds(None, &themes), [white, dark, dark, white]);
    assert_eq!(grounds(None, &[Some(Theme::Dark)]), [dark]);
    let day = grounds(Some(Family::Ceramic), &[Some(Theme::Dark)]);
    assert_eq!(day, [colour(LIMEWASH)]);
}
