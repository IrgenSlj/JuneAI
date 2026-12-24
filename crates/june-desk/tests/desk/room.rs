//! The words and the eye share the desk without touching.

use eframe::egui::Pos2;
use june_desk::app::{Room, points};
use june_screen::Placement;
use june_screen::rail::{self, Content, Edge, Screen};

/// At every size the window can have, the eye's place on the rail and the one
/// in the corner, where that is taken, lie beside the words.
#[test]
fn the_eye_never_covers_the_words() {
    for width_px in (720..=1600).step_by(8) {
        for height_px in (450..=1000).step_by(10) {
            let screen = Screen {
                width_px,
                height_px,
            };
            let edge = rail::choose(screen, Content::default()).unwrap_or(Edge::Bottom);
            let arrangement = rail::arrange(screen, edge, &[]);
            let room = Room::of(Pos2::ZERO, &arrangement);
            let clear = |place| {
                let eye = points(Pos2::ZERO, arrangement.eye_box(place));
                !eye.shrink(0.5).intersects(room.words)
            };
            let size = format!("{width_px}x{height_px}");
            assert!(clear(Placement::Rail), "{size}: on the rail");
            assert!(!room.beside || clear(Placement::Corner), "{size}: beside");
        }
    }
}
