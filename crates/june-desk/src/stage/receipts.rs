//! The receipts drawer: the open conversation's receipts, in its place.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use eframe::egui::text::TextFormat;
use eframe::egui::{Id, Pos2, Rect, ScrollArea, Ui, UiBuilder, Vec2};
use june_screen::receipts::{Line, age};

use super::{MARK, Stage, mark_at};
use crate::ink::{self, BODY_LINE, Button, GAP, On, PAD, Weight, lay_out};
use crate::talk::Receipts;

/// The room for a request's age.
const AGE: f32 = 96.0;
/// The way to the steps June took.
const BEHIND: &str = "Look behind the cover";

impl Stage {
    /// Draws the receipts in `at`, the part of the tile that the
    /// conversation leaves to them. True when the person asks to look behind
    /// the cover.
    pub(super) fn receipts(&mut self, ui: &mut Ui, at: Rect, receipts: &Receipts) -> bool {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let (left, width) = ink::column(at.min.x, at.max.x);
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let mut top = Pos2::new(left, at.min.y + 2.0 * PAD.y);
        let record = match &receipts.read {
            None => {
                let small = self.look.small(On::Tile);
                self.say(&ui, "Reading the receipts", small, &mut top, width);
                return false;
            }
            Some(Err(why)) => {
                let body = self.look.body(On::Tile);
                self.say(&ui, why, body, &mut top, width);
                return false;
            }
            Some(Ok(record)) => record,
        };
        let body = self.look.body(On::Tile);
        self.say(&ui, &record.sum, body.clone(), &mut top, width);
        let proof = if record.proof.holds {
            self.look.aside()
        } else {
            body
        };
        self.say(&ui, &record.proof.words, proof, &mut top, width);
        let way = Button::new(&ui, &self.look, On::Tile, Weight::Quiet, BEHIND);
        let height = way.size().y;
        let behind = way.show(&ui, Id::unique("behind"), top);
        top.y += height + GAP / 2.0;
        let rows = Rect::from_min_max(Pos2::new(at.min.x, top.y + GAP), at.max);
        self.requests(&mut ui, rows, &record.lines);
        behind
    }

    /// Words from `top` down, which moves past them.
    pub(super) fn say(&self, ui: &Ui, words: &str, format: TextFormat, top: &mut Pos2, width: f32) {
        let ink = format.color;
        let galley = lay_out(ui, words, format, width, usize::MAX);
        let height = galley.size().y;
        ui.painter().galley(*top, galley, ink);
        top.y += height + GAP / 2.0;
    }

    /// One row for each request; only those in view are laid out.
    fn requests(&self, ui: &mut Ui, at: Rect, lines: &[Line]) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.map_or(0, |since| since.as_millis() as i64);
        let (left, width) = ink::column(at.min.x, at.max.x);
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.spacing_mut().item_spacing = Vec2::ZERO;
        let area = ScrollArea::vertical()
            .id_salt("receipts")
            .auto_shrink(false);
        let soonest = area.show_rows(&mut ui, BODY_LINE, lines.len(), |ui, rows| {
            let mut soonest: Option<Duration> = None;
            for line in &lines[rows] {
                let (_, row) = ui.allocate_space(Vec2::new(ui.available_width(), BODY_LINE));
                let left = self.request(ui, Pos2::new(left, row.min.y), width, line, now);
                soonest = Some(soonest.map_or(left, |soonest| soonest.min(left)));
            }
            soonest
        });
        // An age changes with the time alone.
        if let Some(left) = soonest.inner {
            ui.ctx().request_repaint_after(left);
        }
    }

    /// One request's row. Returns how long its age stays true.
    pub(super) fn request(&self, ui: &Ui, at: Pos2, width: f32, line: &Line, now: i64) -> Duration {
        let mut format = self.look.small(On::Tile);
        if line.away {
            // What left the computer stands out, with a dot and in full ink.
            format.color = self.look.ink[On::Tile as usize];
            let mark = mark_at(at + Vec2::new(MARK, 0.0));
            ui.painter().circle_filled(mark, 3.5, format.color);
        }
        let ink = format.color;
        let (words, left) = age(line.at, now);
        let when = lay_out(ui, &words, format.clone(), AGE, 1);
        let size = lay_out(ui, &line.size, format.clone(), f32::INFINITY, 1);
        let room = width - MARK - AGE - size.size().x - GAP;
        let to = lay_out(ui, &line.to, format, room, 1);
        let end = at.x + width - size.size().x;
        for (x, words) in [(MARK, when), (MARK + AGE, to), (end - at.x, size)] {
            ui.painter().galley(at + Vec2::new(x, 0.0), words, ink);
        }
        left
    }
}
