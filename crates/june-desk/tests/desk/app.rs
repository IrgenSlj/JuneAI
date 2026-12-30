//! The whole window, drawn without a screen: its colours.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use eframe::App;
use eframe::egui::epaint::Shape;
use eframe::egui::{Color32, Context, Pos2, RawInput, Rect, Theme, Vec2, ViewportId};
use june_daemon::catalog::Catalog;
use june_daemon::clock;
use june_desk::app::{Desk, Opens, Options};
use june_desk::link::daemon::{Daemon, serve};
use june_desk::replay::Replay;
use june_screen::iris::Hues;
use june_screen::palette::{CHARCOAL, Family, LIMEWASH, Surface, WHITE};

use crate::link::host::{Host, TempDir, scripted};

const DAY: &str = include_str!("../../../../tests/fixtures/desk/day.events.jsonl");
const SIZE: Vec2 = Vec2::new(1200.0, 720.0);

struct Window {
    ctx: Context,
    desk: Desk,
    time: f64,
}

impl Window {
    fn new(opens: Opens, family: Option<Family>, clock: fn() -> SystemTime) -> Self {
        let ctx = Context::default();
        let options = Options {
            family,
            hues: Hues::Warm,
            reduce_motion: true,
            clock,
            seed: 1,
            stats: None,
        };
        let creation = eframe::CreationContext::_new_kittest(ctx.clone());
        let desk = Desk::new(&creation, opens, options);
        let time = 0.0;
        Self { ctx, desk, time }
    }

    /// The colour behind the words after a frame, on a computer in `theme`,
    /// and the seconds until the window draws again by itself.
    fn ground(&mut self, theme: Option<Theme>) -> (Color32, f64) {
        self.time += 0.1;
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SIZE)),
            time: Some(self.time),
            system_theme: theme,
            ..RawInput::default()
        };
        let mut frame = eframe::Frame::_new_kittest();
        let mut output = self.ctx.run_ui(input, |ui| {
            self.desk.logic(ui.ctx(), &mut frame);
            self.desk.ui(ui, &mut frame);
        });
        output.textures_delta.clear();
        let behind = output.shapes.iter().find_map(|shape| match &shape.shape {
            Shape::Rect(rect) if rect.rect.width() >= SIZE.x => Some(rect.fill),
            _ => None,
        });
        let rest = output.viewport_output[&ViewportId::ROOT].repaint_delay;
        (behind.expect("a colour behind it all"), rest.as_secs_f64())
    }
}

/// The colour behind the window's words after a frame under each of `themes`.
fn grounds(family: Option<Family>, themes: &[Option<Theme>]) -> Vec<Color32> {
    let opens = Opens::Recording(Replay::parse(DAY).unwrap());
    let mut window = Window::new(opens, family, SystemTime::now);
    let ground = |theme: &Option<Theme>| window.ground(*theme).0;
    themes.iter().map(ground).collect()
}

/// The colour behind it all in `family`.
fn behind(family: Family) -> Color32 {
    let [r, g, b] = family.surface(Surface::Ground).rgb.0;
    Color32::from_rgb(r, g, b)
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

/// What the clock on the wall of the test reads: minutes since midnight.
static WALL: AtomicU64 = AtomicU64::new(0);

/// The time of day `WALL`, on this computer's zone.
fn wall() -> SystemTime {
    let now = clock::now_ms();
    let offset = (clock::local_ms().unwrap_or(now) - now + 1_000) / 60_000;
    let minutes = 2 * 24 * 60 + WALL.load(Ordering::Relaxed) as i64 - offset;
    SystemTime::UNIX_EPOCH + Duration::from_secs(60 * minutes as u64)
}

#[test]
fn a_chosen_family_is_there_in_the_first_frame_and_the_hours_change_it_by_the_clock() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let config = root.config().join("config.json");
    let choose = |colours: &str| {
        let text = std::fs::read_to_string(&config).unwrap();
        let mut held: serde_json::Value = serde_json::from_str(&text).unwrap();
        held["colours"] = colours.into();
        std::fs::write(&config, held.to_string()).unwrap();
    };
    let opens = || {
        let june = serve(&root.june(), &root.config());
        Opens::Live(Box::new(Daemon::new(root.config(), june)), None)
    };
    choose("observatory");
    let mut window = Window::new(opens(), None, wall);
    let theme = Some(Theme::Light);
    assert_eq!(window.ground(theme).0, behind(Family::Observatory));

    if clock::local_ms().is_none() {
        return; // On Windows June does not know the hour yet.
    }
    choose("hours");
    let mut window = Window::new(opens(), None, wall);
    for (minute, family) in [
        (17 * 60 + 58, Family::Ceramic),
        (18 * 60, Family::SmokedAmber),
        (22 * 60, Family::Observatory),
        (6 * 60, Family::Ceramic),
    ] {
        WALL.store(minute, Ordering::Relaxed);
        let began = Instant::now();
        // The first time, June has yet to tell which zone this is.
        while window.ground(theme).0 != behind(family) {
            assert!(began.elapsed() < Duration::from_secs(10), "{minute}");
            std::thread::sleep(Duration::from_millis(5));
        }
        let rest = window.ground(theme).1;
        assert!(rest <= 600.0, "it looks at the clock again: {rest}");
    }
}
