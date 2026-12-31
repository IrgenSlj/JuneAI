//! The page of the person's day, in place of the conversation: one list with
//! the four parts that the bar's cells lead to.

use eframe::egui::{Id, Pos2, Rect, ScrollArea, Ui, UiBuilder};
use june_screen::day::{Act, Day, Part};

use super::Stage;
use crate::ink::{self, BODY_LINE, Button, GAP, On, PAD, Weight, lay_out};
use crate::talk::DayPage;

impl Stage {
    /// Draws `day` in `at`, from the part its `page` goes to. Returns the
    /// part at the top now, and what the person asks for.
    pub(super) fn day(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        page: DayPage,
        day: Option<&Day>,
        failed: Option<&str>,
    ) -> (Part, Option<Act>) {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let mut area = ScrollArea::vertical().id_salt("day").auto_shrink(false);
        // Where the parts begin is known once they have been drawn.
        let to = self.day_parts.iter().find(|(part, _)| *part == page.part);
        if page.goes
            && let Some((_, to)) = to
        {
            area = area.vertical_scroll_offset(*to);
        }
        let (mut tops, mut asked) = (Vec::new(), None);
        let scrolled = area.show_viewport(&mut ui, |ui, viewport| {
            let origin = ui.min_rect().min;
            let (left, width) = ink::column(origin.x, origin.x + ui.available_width());
            let mut top = Pos2::new(left, origin.y);
            if let Some(why) = failed {
                top.y += PAD.y;
                self.say(ui, why, self.look.body(On::Tile), &mut top, width);
            }
            for part in Part::ALL {
                tops.push((part, top.y - origin.y));
                top.y += 2.0 * PAD.y;
                let label = self.look.label(On::Tile);
                self.say(ui, &part.name().to_uppercase(), label, &mut top, width);
                if let Some(day) = day {
                    self.part(ui, day, part, &mut asked, &mut top, width);
                }
            }
            // The last part comes to the top too, however short it is.
            let last = tops.last().map_or(0.0, |(_, top)| origin.y + top);
            ui.expand_to_include_y((top.y + PAD.y).max(last + viewport.height()));
        });
        let first = self.day_parts.is_empty();
        self.day_parts = tops;
        if first && page.goes {
            // The next frame goes there.
            ui.ctx().request_repaint();
            return (page.part, asked);
        }
        let read_to = scrolled.state.clamped_offset().y + PAD.y;
        let mut above = self.day_parts.iter().filter(|(_, top)| *top <= read_to);
        let here = above.next_back().map_or(Part::ALL[0], |(part, _)| *part);
        (here, asked)
    }

    /// The lines of one part, under the days they belong to.
    fn part(
        &self,
        ui: &Ui,
        day: &Day,
        part: Part,
        asked: &mut Option<Act>,
        top: &mut Pos2,
        width: f32,
    ) {
        let lines = day.lines(part);
        if lines.is_empty() {
            self.say(ui, part.when_empty(), self.look.aside(), top, width);
        }
        // Its own name stands above it already.
        let mut before = part.name().to_owned();
        for (n, line) in lines.into_iter().enumerate() {
            if line.day != before {
                self.say(ui, &line.day, self.look.aside(), top, width);
                before = line.day;
            }
            let button = line.act.as_ref().map(|act| {
                let words = match act {
                    Act::Done(_) => "Done",
                    Act::Open(_) => "Open",
                };
                Button::new(ui, &self.look, On::Tile, Weight::Small, words)
            });
            let beside = button.as_ref().map_or(0.0, |button| button.size().x + GAP);
            let body = self.look.body(On::Tile);
            let ink = body.color;
            let words = lay_out(ui, &line.words, body, width - beside, usize::MAX);
            let height = words.size().y.max(BODY_LINE);
            ui.painter().galley(*top, words, ink);
            if let Some(button) = button {
                let down = (BODY_LINE - Button::SMALL_HEIGHT) / 2.0;
                let at = Pos2::new(top.x + width - button.size().x, top.y + down);
                if button.show(ui, Id::unique(("day", part, n)), at) {
                    *asked = line.act;
                }
            }
            top.y += height + GAP / 2.0;
        }
    }
}
