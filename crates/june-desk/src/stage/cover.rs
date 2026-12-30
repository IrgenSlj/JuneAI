//! The plate behind the cover: one request as a line of steps, what the model
//! could choose from, and what left the computer. It only shows.

use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{Color32, Id, Pos2, Rect, ScrollArea, Stroke, Ui, UiBuilder, Vec2};
use june_screen::receipts::{Line, Record};
use june_screen::steps::{Run, State, Step};

use super::{MARK, Stage, mark_at};
use crate::ink::{self, BODY_LINE, Button, GAP, On, PAD, SMALL_LINE, Weight, lay_out};
use crate::talk::{Behind, Cover, Receipts};

/// The room for a step's name, and the narrowest column that has it beside
/// the step's words instead of above them.
const NAME: f32 = 136.0;
const BESIDE: f32 = 420.0;
/// The most rows of one step's words, and of the person's.
const ROWS: usize = 4;
/// The most requests shown; the receipts hold them all.
const SENT: usize = 50;

impl Stage {
    /// Draws the plate in `at`, and moves to the request before or after
    /// when the person asks.
    pub(super) fn cover(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        cover: &mut Cover,
        behind: Option<&Behind>,
    ) {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let (left, width) = ink::column(at.min.x, at.max.x);
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let Some(behind) = behind else {
            let mut top = Pos2::new(left, at.min.y + 2.0 * PAD.y);
            let words = "June has done nothing here yet";
            self.say(&ui, words, self.look.body(On::Tile), &mut top, width);
            return;
        };
        ui.spacing_mut().item_spacing = Vec2::ZERO;
        let area = ScrollArea::vertical()
            .id_salt(("cover", behind.place))
            .auto_shrink(false);
        let turned = area.show(&mut ui, |ui| {
            let from = ui.cursor().min.y;
            let mut top = Pos2::new(left, from + 2.0 * PAD.y);
            let turned = self.places(ui, behind, &mut top, width);
            if let Some(asked) = &behind.run.asked {
                self.rows(ui, asked, &mut top, width);
            }
            self.title(ui, "RUN", &mut top, width);
            for step in &behind.run.steps {
                self.step(ui, step, &mut top, width);
            }
            self.title(ui, "CHOICE", &mut top, width);
            self.chosen(ui, &behind.run, &mut top, width);
            self.title(ui, "OUTSIDE, THE WHOLE CONVERSATION", &mut top, width);
            self.outside(ui, &cover.receipts, &mut top, width);
            let height = top.y - from + 2.0 * PAD.y;
            ui.allocate_space(Vec2::new(ui.available_width(), height));
            turned
        });
        cover.back = match turned.inner {
            Some(Turned::Earlier) => cover.back + 1,
            Some(Turned::Later) => cover.back - 1,
            None => cover.back,
        };
    }

    /// Which message this is, and the ways to the ones beside it.
    fn places(&self, ui: &Ui, behind: &Behind, top: &mut Pos2, width: f32) -> Option<Turned> {
        let place = match behind.all {
            1 => "The one message".to_owned(),
            all => format!("Message {} of {all}", behind.place),
        };
        let small = self.look.small(On::Tile);
        let ink = small.color;
        let place = lay_out(ui, &place, small, width, 1);
        ui.painter().galley(*top, place, ink);
        let ways = [
            (behind.place < behind.all, "Later", Turned::Later),
            (behind.place > 1, "Earlier", Turned::Earlier),
        ];
        let (mut end, mut turned) = (top.x + width, None);
        for (_, words, way) in ways.into_iter().filter(|(there, ..)| *there) {
            let button = Button::new(ui, &self.look, On::Tile, Weight::Quiet, words);
            end -= button.size().x;
            if button.show(ui, Id::unique(("cover", words)), Pos2::new(end, top.y)) {
                turned = Some(way);
            }
            end -= GAP;
        }
        top.y += SMALL_LINE + GAP / 2.0;
        turned
    }

    /// The person's words, a few rows of them.
    fn rows(&self, ui: &Ui, words: &str, top: &mut Pos2, width: f32) {
        let body = self.look.body(On::Tile);
        let ink = body.color;
        let words = lay_out(ui, words, body, width, ROWS);
        let height = words.size().y;
        ui.painter().galley(*top, words, ink);
        top.y += height;
    }

    fn title(&self, ui: &Ui, words: &str, top: &mut Pos2, width: f32) {
        top.y += GAP;
        self.say(ui, words, self.look.label(On::Tile), top, width);
    }

    fn step(&self, ui: &Ui, step: &Step, top: &mut Pos2, width: f32) {
        self.mark(ui, mark_at(*top + Vec2::new(MARK, 0.0)), step.state);
        self.named(ui, step.what.name(), &step.words, ROWS, top, width);
    }

    /// A step's state as a shape as well as a colour: a dot for done, a ring
    /// while it runs or waits, a cross for what did not go through.
    fn mark(&self, ui: &Ui, at: Pos2, state: State) {
        const REACH: f32 = 3.5;
        let painter = ui.painter();
        let ring = |ink: Color32| painter.circle_stroke(at, REACH, Stroke::new(1.5, ink));
        match state {
            State::Done => painter.circle_filled(at, REACH, self.look.done),
            State::Now => ring(self.look.now),
            State::Waits => ring(self.look.held_edge),
            State::Failed => {
                let line = Stroke::new(1.5, self.look.failed);
                let (down, up) = (Vec2::splat(REACH), Vec2::new(REACH, -REACH));
                painter.line_segment([at - down, at + down], line);
                painter.line_segment([at - up, at + up], line)
            }
        };
    }

    /// A name and what belongs to it, after the room for a mark: beside it,
    /// or below in a narrow column.
    fn named(&self, ui: &Ui, name: &str, words: &str, rows: usize, at: &mut Pos2, width: f32) {
        let small = self.look.small(On::Tile);
        let (faint, ink) = (small.color, self.look.ink[On::Tile as usize]);
        let beside = width >= BESIDE;
        let from = *at + Vec2::new(MARK, 0.0);
        let width = width - MARK;
        let name = lay_out(ui, name, small.clone(), width, 1);
        ui.painter().galley(from, name, faint);
        let mut height = SMALL_LINE;
        if !words.is_empty() {
            let mut full = small;
            full.color = ink;
            let (over, down) = if beside {
                (NAME, 0.0)
            } else {
                (0.0, SMALL_LINE)
            };
            let words = lay_out(ui, words, full, width - over, rows);
            height = down + words.size().y;
            ui.painter()
                .galley(from + Vec2::new(over, down), words, ink);
        }
        at.y += height + GAP / 3.0;
    }

    /// What the model was offered, what it picked, and what a rule stopped.
    fn chosen(&self, ui: &Ui, run: &Run, top: &mut Pos2, width: f32) {
        let offered = match &run.offered {
            None => "June did not write it down then".to_owned(),
            Some(tools) if tools.is_empty() => "no tools".to_owned(),
            Some(tools) => tools.join(", "),
        };
        let picked = match run.picked.is_empty() {
            true => "none: it answered in words".to_owned(),
            false => run.picked.join(", "),
        };
        self.named(ui, "Offered", &offered, usize::MAX, top, width);
        self.named(ui, "Picked", &picked, usize::MAX, top, width);
        if run.refused.is_empty() {
            self.named(ui, "Refused", "nothing", 1, top, width);
        }
        for refusal in &run.refused {
            let words = format!("{}: {}", refusal.tool, refusal.rule);
            self.named(ui, "Refused", &words, usize::MAX, top, width);
        }
    }

    /// The conversation's requests that left the computer, the newest first.
    fn outside(&self, ui: &Ui, receipts: &Receipts, top: &mut Pos2, width: f32) {
        let small = self.look.small(On::Tile);
        let record: &Record = match &receipts.read {
            None => return self.say(ui, "Reading the receipts", small, top, width),
            Some(Err(why)) => return self.say(ui, why, self.look.body(On::Tile), top, width),
            Some(Ok(record)) => record,
        };
        self.say(ui, &record.sum, self.look.aside(), top, width);
        if !record.proof.holds {
            self.say(
                ui,
                &record.proof.words,
                self.look.body(On::Tile),
                top,
                width,
            );
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.map_or(0, |since| since.as_millis() as i64);
        let gone = record.lines.iter().filter(|line| line.away);
        let more = gone.clone().count().saturating_sub(SENT);
        for line in gone.take(SENT) {
            let line = Line {
                to: format!("{} · receipt {}", line.to, line.seq),
                ..line.clone()
            };
            let left = self.request(ui, *top, width, &line, now);
            // An age changes with the time alone.
            ui.ctx().request_repaint_after(left);
            top.y += BODY_LINE;
        }
        if more > 0 {
            self.say(ui, &format!("and {more} older"), small, top, width);
        }
    }
}

/// The way the person turned.
#[derive(Clone, Copy, Debug)]
enum Turned {
    Earlier,
    Later,
}
