//! The bar: four cells along the rail beside the eye, each with one line of
//! the person's day. They stay quiet until one has something for the person,
//! and a press leads to its part of the day's page.

use eframe::egui::{
    CornerRadius, CursorIcon, Id, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2, WidgetInfo,
    accesskit::Role,
};
use june_screen::day::{Part, Tone};
use june_screen::palette::Family;

use crate::ink::{Look, On, SMALL_LINE, colour, lay_out};
use crate::talk::Talk;

/// Between a cell's words and its edge.
const INSIDE: f32 = 12.0;
const RADIUS: u8 = 10;
/// The dot of a cell that has something for the person.
const DOT: f32 = 3.5;

#[derive(Debug)]
pub struct Bar {
    look: Look,
}

impl Bar {
    pub fn new(family: Family) -> Self {
        Self {
            look: Look::new(family),
        }
    }

    /// Draws in the colours of `family` from now on.
    pub fn wear(&mut self, family: Family) {
        self.look = Look::new(family);
    }

    /// Draws the cells in `tiles`, one for each part, and does what the
    /// person asks there. Before a vault is open there are none.
    pub fn show(&self, ui: &Ui, tiles: &[Rect], talk: &mut Talk) {
        let Some(day) = talk.day() else {
            return;
        };
        let here = talk.day_page().map(|page| page.part);
        let cells: Vec<_> = Part::ALL
            .into_iter()
            .map(|part| (part, day.cell(part, talk.thread())))
            .collect();
        for ((part, (words, tone)), tile) in cells.into_iter().zip(tiles) {
            if self.cell(ui, *tile, part, &words, tone, here == Some(part)) {
                talk.press_part(part);
            }
        }
    }

    fn cell(&self, ui: &Ui, at: Rect, part: Part, words: &str, tone: Tone, here: bool) -> bool {
        let look = &self.look;
        let (ink, faint) = (look.ink[On::Tile as usize], look.faint[On::Tile as usize]);
        let body = at.shrink2(Vec2::new(0.0, 3.0));
        let edge = match (here, tone) {
            (true, _) => Stroke::new(1.5, ink),
            (_, Tone::Wants) => Stroke::new(1.0, faint),
            _ => Stroke::new(1.0, faint.gamma_multiply(0.4)),
        };
        let radius = CornerRadius::same(RADIUS);
        let painter = ui.painter();
        painter.rect(body, radius, colour(look.tile), edge, StrokeKind::Inside);
        let room = body.width() - 2.0 * INSIDE;
        let label = lay_out(
            ui,
            &part.name().to_uppercase(),
            look.label(On::Tile),
            room,
            1,
        );
        let mut line = look.aside();
        line.color = if tone == Tone::Quiet { faint } else { ink };
        let line = lay_out(ui, words, line, room, 1);
        let high = SMALL_LINE - 3.0 + line.size().y;
        let top = Pos2::new(body.min.x + INSIDE, body.center().y - high / 2.0);
        painter.galley(top, label, faint);
        painter.galley(top + Vec2::new(0.0, SMALL_LINE - 3.0), line, ink);
        if tone == Tone::Wants {
            let dot = Pos2::new(body.max.x - INSIDE, top.y + SMALL_LINE / 2.0);
            painter.circle_filled(dot, DOT, look.now);
        }
        let press = ui.interact(body, Id::unique(("bar", part)), Sense::click());
        let name = format!("{}: {words}", part.name());
        press.widget_info(|| WidgetInfo::labeled(Role::Button, true, &name));
        if press.has_focus() {
            let ring = Stroke::new(2.0, look.now);
            painter.rect_stroke(body.expand(2.0), radius, ring, StrokeKind::Outside);
        }
        press.on_hover_cursor(CursorIcon::PointingHand).clicked()
    }
}
