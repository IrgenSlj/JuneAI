//! The programs the person adds to June, in the settings: each with a way to
//! remove it, and a new one from its line to the card that says what it can
//! do.

use eframe::egui::{Align, Label, Pos2, Rect, Stroke, StrokeKind, Ui, Vec2};

use super::Stage;
use super::settings::Ask;
use crate::ink::{self, BODY_LINE, Button, CARD_RADIUS, GAP, On, PAD, Weight, colour, lay_out};
use crate::talk::{NewTool, Tools};

const OWN: &str = "Tools of your own";
const WHAT: &str = "Add a program on this computer that offers tools over MCP. June first shows you what it can do. It reads its own folder and the one you name, and changes something there only when you approve it. It asks the internet only through June, at the addresses it names, once you say yes.";
const LINE: &str = "The line that starts it, such as: node ~/tools/plants/index.js";
const FOLDER: &str = "A folder it may work in, or nothing";
const LOOKS: &str = "One moment. June starts it behind walls and asks what it can do.";
const MOMENT: &str = "One moment.";

impl Stage {
    pub(super) fn tools(
        &self,
        ui: &mut Ui,
        tools: &mut Tools,
        asked: &mut Option<Ask>,
        top: &mut Pos2,
        width: f32,
    ) {
        self.say(ui, OWN, self.look.body(On::Tile), top, width);
        self.say(ui, WHAT, self.look.aside(), top, width);
        let id = ui.scope_id().with("own tools");
        let can = |weight| if tools.busy { Weight::Off } else { weight };
        for program in &tools.added {
            self.say(ui, &program.name, self.look.body(On::Tile), top, width);
            self.say(ui, &program.words, self.look.aside(), top, width);
            if program.asks_out {
                let words = format!("Ask me again before {} goes online", program.name);
                let button = Button::new(ui, &self.look, On::Tile, can(Weight::Outlined), &words);
                if button.show(ui, id.with((&program.name, "again")), *top) {
                    *asked = Some(Ask::ForgetYes(program.name.clone()));
                }
                top.y += Button::HEIGHT + GAP;
            }
            let words = format!("Remove {}", program.name);
            let button = Button::new(ui, &self.look, On::Tile, can(Weight::Outlined), &words);
            if button.show(ui, id.with(&program.name), *top) {
                *asked = Some(Ask::RemoveTool(program.name.clone()));
            }
            top.y += Button::HEIGHT + GAP;
        }
        if let Some(said) = &tools.said {
            self.say(ui, said, self.look.body(On::Tile), top, width);
        }
        let Some(new) = &mut tools.new else {
            let words = "Add a tool";
            let add = Button::new(ui, &self.look, On::Tile, can(Weight::Outlined), words);
            if add.show(ui, id.with("add"), *top) {
                tools.new = Some(NewTool::default());
                ui.memory_mut(|memory| memory.request_focus(id.with(LINE)));
                let opens = Rect::from_min_size(*top, Vec2::new(width, 6.0 * Button::HEIGHT));
                ui.scroll_to_rect(opens, None);
            }
            top.y += Button::HEIGHT + GAP;
            return;
        };
        let end = match &new.review {
            Some(review) => {
                let head = format!("BEFORE YOU ADD {}", review.name.to_uppercase());
                let from = *top;
                self.review(ui, &head, &review.words, top, width);
                if !std::mem::replace(&mut new.shown, true) {
                    let card = Rect::from_min_max(from, Pos2::new(from.x + width, top.y));
                    ui.scroll_to_rect(card, Some(Align::Min));
                }
                if tools.busy {
                    self.say(ui, MOMENT, self.look.aside(), top, width);
                }
                self.two(ui, "Add it", !tools.busy, top)
            }
            None => {
                let mut entered = self.line(ui, LINE, &mut new.line, top, width);
                entered |= self.line(ui, FOLDER, &mut new.folder, top, width);
                if tools.busy {
                    self.say(ui, LOOKS, self.look.aside(), top, width);
                }
                let written = !tools.busy && !new.line.trim().is_empty();
                let end = self.two(ui, "Look at it", written, top);
                end.or((entered && written).then_some(true))
            }
        };
        match (end, new.review.is_some()) {
            (Some(true), true) => *asked = Some(Ask::AddTool),
            (Some(true), false) => *asked = Some(Ask::LookAtTool),
            (Some(false), _) => (tools.new, tools.said) = (None, None),
            (None, _) => {}
        }
    }

    /// A field under its name. True when Enter ends it.
    fn line(&self, ui: &mut Ui, name: &str, text: &mut String, top: &mut Pos2, width: f32) -> bool {
        let id = ui.scope_id().with("own tools").with(name);
        let words = lay_out(ui, name, self.look.small(On::Tile), width, usize::MAX);
        let above = Rect::from_min_size(*top, words.size());
        let label = ui.put(above, Label::new(words).selectable(false));
        top.y = above.max.y;
        let body = self.look.body(On::Tile);
        let high = ink::field_height(ui, text, &body, width);
        let at = Rect::from_min_size(*top, Vec2::new(width, high));
        let edge = self.look.faint[On::Tile as usize];
        ink::field(ui, id, at, text, &body, edge).labelled_by(label.id);
        top.y += high + GAP;
        let entered = text.contains('\n');
        text.retain(|letter| letter != '\n');
        entered
    }

    /// What June saw, on a card like that of a change that waits.
    fn review(&self, ui: &Ui, head: &str, words: &str, top: &mut Pos2, width: f32) {
        let look = &self.look;
        let wrap = width - 2.0 * PAD.x;
        let head = lay_out(ui, head, look.label(On::Held), wrap, 1);
        let words = lay_out(ui, words, look.body(On::Held), wrap, usize::MAX);
        let below = PAD.y + head.size().y + 2.0;
        let high = below + words.size().y + PAD.y;
        let card = Rect::from_min_size(*top, Vec2::new(width, high.max(BODY_LINE)));
        let painter = ui.painter();
        painter.rect_filled(card, CARD_RADIUS, colour(look.held));
        let edge = Stroke::new(1.0, look.held_edge);
        painter.rect_stroke(card, CARD_RADIUS, edge, StrokeKind::Inside);
        let ink = look.body(On::Held).color;
        painter.galley(*top + PAD, head, ink);
        painter.galley(*top + Vec2::new(PAD.x, below), words, ink);
        top.y += card.height() + GAP;
    }

    /// The button that goes on and the one that does not. Whether they go on.
    fn two(&self, ui: &Ui, goes: &str, can: bool, top: &mut Pos2) -> Option<bool> {
        let id = ui.scope_id().with("own tools");
        let weight = if can { Weight::Filled } else { Weight::Off };
        let go = Button::new(ui, &self.look, On::Tile, weight, goes);
        let beside = Vec2::new(go.size().x + GAP, 0.0);
        let go = go.show(ui, id.with(goes), *top);
        let not = Button::new(ui, &self.look, On::Tile, Weight::Outlined, "Cancel");
        let not = not.show(ui, id.with("cancel"), *top + beside);
        top.y += Button::HEIGHT + GAP;
        (go || not).then_some(go)
    }
}
