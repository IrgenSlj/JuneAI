//! The foot of the conversation's tile, where the person talks to June: the
//! field with its button, what the daemon needs before that, what came of
//! the last act, and the mark that says June is an AI.

use eframe::egui::{
    Event, Frame, Id, Key, KeyboardShortcut, Modifiers, Pos2, Rect, ScrollArea, Stroke, StrokeKind,
    TextBuffer, TextEdit, TextFormat, Ui, UiBuilder, Vec2,
};
use june_screen::page;
use june_screen::palette::Family;

use crate::ink::{
    self, BODY_LINE, Button, CARD_RADIUS, GAP, Look, On, PAD, SMALL_LINE, Weight, colour, lay_out,
};
use crate::link::News;
use crate::talk::{Drawer, Model, Phase, Sent, Talk};

/// The most rows the field grows to; more scroll inside it. A sent message
/// shows as many.
const ROWS: usize = 6;
/// Between a line of small words and the card.
const NEAR: f32 = 6.0;

/// Said wherever a conversation begins (AI Act, Art. 50(1)).
const NOTICE: &str =
    "June is an AI program, not a person. What it says can be wrong: check what matters.";
/// Said under a message for the task that runs.
const WAITS: &str = "June reads this after its current step";
const NEEDS_MODEL: &str = "June needs a model to answer you: one that runs on this computer, or one at a provider where you have a key.";
/// Said at all times.
const MARK: &str = "June · AI";

#[derive(Debug)]
pub struct Composer {
    look: Look,
    typing: bool,
}

impl Composer {
    pub fn new(family: Family) -> Self {
        Self {
            look: Look::new(family),
            typing: false,
        }
    }

    /// Whether the person is writing a message now.
    pub fn is_typing(&self) -> bool {
        self.typing
    }

    /// Draws the foot of `tile` and does what the person asks there.
    /// Returns its height.
    pub fn show(&mut self, ui: &mut Ui, tile: Rect, talk: &mut Talk) -> f32 {
        let (left, width) = ink::column(tile.min.x, tile.max.x);
        let mut foot = tile.max.y - PAD.y;
        foot -= SMALL_LINE;
        self.mark(ui, Pos2::new(left, foot), width, talk);
        foot -= NEAR;
        self.typing = false;
        foot = match talk.phase().clone() {
            Phase::NeedsFolder(folder) => {
                let words = format!(
                    "June keeps your conversations and notes in one folder on this computer: {folder}"
                );
                let at = Pos2::new(left, foot);
                let (top, pressed) = self.ask(ui, at, width, &words, "Use this folder");
                if pressed {
                    talk.use_folder(&folder);
                }
                top
            }
            Phase::Stuck(why) | Phase::Waits(_, why) => {
                let (top, pressed) = self.ask(ui, Pos2::new(left, foot), width, &why, "Try again");
                // The person may have repaired it elsewhere.
                let back = |event: &Event| matches!(event, Event::WindowFocused(true));
                if pressed || ui.input(|input| input.events.iter().any(back)) {
                    talk.open();
                }
                top
            }
            Phase::NeedsModel => {
                let open = talk.models().is_some();
                let answer = if open { "Look again" } else { "Choose a model" };
                let at = Pos2::new(left, foot);
                let (top, pressed) = self.ask(ui, at, width, NEEDS_MODEL, answer);
                if pressed && open {
                    talk.look_again();
                } else if pressed {
                    talk.open_models();
                }
                top
            }
            Phase::Opening | Phase::Ready(_) => self.field(ui, Pos2::new(left, foot), width, talk),
        };
        if let Some(note) = talk.note() {
            let small = self.look.small(On::Tile);
            foot = self.say(ui, &note, small, Pos2::new(left, foot - NEAR), width);
        }
        let newest = talk.news().next().cloned();
        if let Some(newest) = newest {
            let more = talk.news().count() - 1;
            let at = Pos2::new(left, foot - GAP);
            let (top, pressed) = self.news(ui, at, width, &newest, more, talk.can_turn());
            if pressed {
                talk.open_news(&newest.thread);
            }
            foot = top;
        }
        if let Some(sent) = talk.sent() {
            foot = self.sent(ui, sent, Pos2::new(left, foot - GAP), width);
        }
        if talk.conversation().items().is_empty() {
            let aside = self.look.aside();
            foot = self.say(ui, NOTICE, aside, Pos2::new(left, foot - NEAR), width);
        }
        tile.max.y - foot + GAP
    }

    /// The mark, where June runs and the model that answers, which a press
    /// opens to choose another; at the end, the ways to the receipts, to a
    /// new conversation and back from the news.
    fn mark(&self, ui: &Ui, at: Pos2, width: f32, talk: &mut Talk) {
        let mut words = MARK.to_owned();
        if let Phase::Ready(model) | Phase::Waits(model, _) = talk.phase() {
            words = format!("{words} · {}", runs(model));
        }
        let mut room = width;
        let mut quiet = |words: &str, id| {
            let button = Button::new(ui, &self.look, On::Tile, Weight::Quiet, words);
            room -= button.size().x;
            let at = Pos2::new(at.x + room, at.y);
            room -= GAP;
            button.show(ui, Id::unique(id), at)
        };
        let close = talk.drawer().map(|drawer| match drawer {
            Drawer::Receipts(_) => "Close receipts",
            Drawer::Models(_) => "Close models",
        });
        if let Some(close) = close {
            let escape = ui.input(|input| input.key_pressed(Key::Escape));
            if quiet(close, "receipts") || escape {
                talk.close_drawer();
            }
        } else if !talk.conversation().items().is_empty() && quiet("Receipts", "receipts") {
            talk.open_receipts();
        }
        if talk.can_begin() && quiet("New conversation", "new conversation") {
            talk.begin();
        }
        if talk.has_left() && talk.can_turn() && quiet("Back", "back") {
            talk.go_back();
        }
        if talk.can_open_models() && talk.models().is_none() {
            let mark = Button::within(ui, &self.look, On::Tile, Weight::Quiet, &words, room);
            if mark.show(ui, Id::unique("mark"), at) {
                talk.open_models();
            }
        } else {
            let galley = lay_out(ui, &words, self.look.small(On::Tile), room, 1);
            ui.painter()
                .galley(at, galley, self.look.faint[On::Tile as usize]);
        }
    }

    /// The newest thing June has told of, and how many `more` there are, in
    /// a card that ends at `foot` with a button that opens it. Returns its
    /// top, and whether the button was pressed.
    fn news(
        &self,
        ui: &Ui,
        foot: Pos2,
        width: f32,
        told: &News,
        more: usize,
        on: bool,
    ) -> (f32, bool) {
        let weight = if on { Weight::Outlined } else { Weight::Off };
        let open = Button::new(ui, &self.look, On::June, weight, "Open");
        let card = above(foot, Vec2::new(width, Button::HEIGHT + 2.0 * PAD.y));
        ui.painter()
            .rect_filled(card, CARD_RADIUS, colour(self.look.june));
        let at = card.right_top() + Vec2::new(-PAD.x - open.size().x, PAD.y);
        let more = match more {
            0 => String::new(),
            more => format!("and {more} more"),
        };
        let more = lay_out(ui, &more, self.look.small(On::June), f32::INFINITY, 1);
        let from = card.min.x + PAD.x;
        let room = at.x - from - more.size().x - 2.0 * GAP;
        let title = lay_out(ui, &told.title, self.look.body(On::June), room, 1);
        let beside = from + title.size().x + GAP;
        for (x, words, ink) in [
            (from, title, self.look.ink),
            (beside, more, self.look.faint),
        ] {
            let down = card.center().y - words.size().y / 2.0;
            ui.painter()
                .galley(Pos2::new(x, down), words, ink[On::June as usize]);
        }
        (card.min.y, open.show(ui, Id::unique("news"), at))
    }

    /// Words in `format` that end at `foot`. Returns their top.
    fn say(&self, ui: &Ui, words: &str, format: TextFormat, foot: Pos2, width: f32) -> f32 {
        let ink = format.color;
        let galley = lay_out(ui, words, format, width, usize::MAX);
        let at = Pos2::new(foot.x, foot.y - galley.size().y);
        ui.painter().galley(at, galley, ink);
        at.y
    }

    /// A message on its way, as the conversation will show it, in a card that
    /// ends at `foot`. Returns its top.
    fn sent(&self, ui: &Ui, sent: &Sent, mut foot: Pos2, width: f32) -> f32 {
        if sent.waits {
            let small = self.look.small(On::Tile);
            let words = lay_out(ui, WAITS, small, width, 1);
            foot.y -= words.size().y;
            let at = Pos2::new(foot.x + width - words.size().x, foot.y);
            let faint = self.look.faint[On::Tile as usize];
            ui.painter().galley(at, words, faint);
            foot.y -= NEAR;
        }
        let words = ink::yours(ui, &self.look, &sent.text, width, ROWS);
        let size = words.size() + 2.0 * PAD;
        let card = above(foot, size).translate(Vec2::new(width - size.x, 0.0));
        let painter = ui.painter();
        painter.rect_filled(card, CARD_RADIUS, colour(self.look.you));
        painter.galley(card.min + PAD, words, self.look.ink[On::You as usize]);
        card.min.y
    }

    /// A question from June in a card that ends at `foot`, with one answer
    /// under it. Returns the card's top, and whether the answer was pressed.
    fn ask(&self, ui: &Ui, foot: Pos2, width: f32, words: &str, answer: &str) -> (f32, bool) {
        let wrap = width - 2.0 * PAD.x;
        let galley = lay_out(ui, words, self.look.body(On::June), wrap, usize::MAX);
        let button = Button::new(ui, &self.look, On::June, Weight::Filled, answer);
        let height = galley.size().y + GAP + Button::HEIGHT + 2.0 * PAD.y;
        let card = above(foot, Vec2::new(width, height));
        let painter = ui.painter();
        painter.rect_filled(card, CARD_RADIUS, colour(self.look.june));
        painter.galley(card.min + PAD, galley, self.look.ink[On::June as usize]);
        let at = card.left_bottom() + Vec2::new(PAD.x, -PAD.y - Button::HEIGHT);
        (card.min.y, button.show(ui, Id::unique(answer), at))
    }

    /// The field with its buttons, in an outline that ends at `foot`. Returns
    /// its top.
    fn field(&mut self, ui: &mut Ui, foot: Pos2, width: f32, talk: &mut Talk) -> f32 {
        let running = page::is_running(talk.conversation());
        let weight = if talk.can_send() {
            Weight::Filled
        } else {
            Weight::Off
        };
        let send = Button::new(ui, &self.look, On::Tile, weight, "Send");
        let stop = running.then(|| {
            let weight = Weight::Outlined;
            Button::new(ui, &self.look, On::Tile, weight, "Stop")
        });
        let beside = stop.as_ref().map_or(0.0, |stop| stop.size().x + NEAR);
        let wrap = width - 2.0 * PAD.x - send.size().x - beside - GAP;
        let written = lay_out(ui, &talk.draft, self.look.body(On::Tile), wrap, usize::MAX);
        let rows = written.rows.len().clamp(1, ROWS);
        let size = Vec2::new(wrap, rows as f32 * BODY_LINE);
        let card = above(foot, Vec2::new(width, size.y + 2.0 * PAD.y));
        let edge = Stroke::new(1.0, self.look.faint[On::Tile as usize]);
        ui.painter()
            .rect_stroke(card, CARD_RADIUS, edge, StrokeKind::Inside);

        let field = Id::unique("message");
        let has_keys = ui.memory(|memory| memory.has_focus(field));
        let sends = has_keys && takes_enter(ui);
        let words = Rect::from_min_size(card.min + PAD, size);
        self.write(ui, field, words, &mut talk.draft);

        let down = (Button::HEIGHT - BODY_LINE) / 2.0;
        let at = card.right_bottom() - PAD - send.size() + Vec2::new(0.0, down);
        let mut pressed = send.show(ui, Id::unique("send"), at);
        if sends || pressed {
            talk.send();
        }
        if let Some(stop) = stop {
            let at = at - Vec2::new(beside, 0.0);
            if stop.show(ui, Id::unique("stop"), at) {
                talk.stop();
                pressed = true;
            }
        }
        // A press beside the field leaves nothing with the keys: it takes
        // them back, so that words typed next are not lost.
        if pressed || ui.memory(|memory| memory.focused().is_none()) {
            ui.memory_mut(|memory| memory.request_focus(field));
        }
        self.typing = has_keys && !talk.draft.is_empty();
        card.min.y
    }

    /// The words being written, in `at`; more rows than it has scroll.
    fn write(&self, ui: &mut Ui, field: Id, at: Rect, draft: &mut String) {
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        let body = self.look.body(On::Tile);
        ink::caret(&mut ui, body.color);
        let faint = TextFormat {
            color: self.look.faint[On::Tile as usize],
            ..body.clone()
        };
        let hint = lay_out(&ui, "Message June", faint, at.width(), 1);
        let mut lay = |ui: &Ui, text: &dyn TextBuffer, wrap: f32| {
            lay_out(ui, text.as_str(), body.clone(), wrap, usize::MAX)
        };
        let field = TextEdit::multiline(draft)
            .id(field)
            .hint_text(hint)
            .layouter(&mut lay)
            .frame(Frame::NONE)
            .margin(Vec2::ZERO)
            .desired_width(at.width())
            .desired_rows(1)
            .return_key(KeyboardShortcut::new(Modifiers::SHIFT, Key::Enter));
        ScrollArea::vertical()
            .id_salt("draft")
            .max_height(at.height())
            .show(&mut ui, |ui| ui.add(field));
    }
}

/// A box of `size` whose lower left corner is `foot`.
fn above(foot: Pos2, size: Vec2) -> Rect {
    Rect::from_min_size(Pos2::new(foot.x, foot.y - size.y), size)
}

/// Where the model runs, and its name last: a line too long loses its end.
fn runs(model: &Model) -> String {
    let name = &model.choice.model;
    if model.leaves_device {
        format!("outside this computer, at {} · {name}", model.provider)
    } else {
        format!("on this computer · {name}")
    }
}

/// Takes the Enter that sends, so that the field does not see it. One with
/// Shift, or any other key held, is the field's.
fn takes_enter(ui: &Ui) -> bool {
    ui.input_mut(|input| {
        let before = input.events.len();
        input.events.retain(|event| {
            !matches!(event, Event::Key { key: Key::Enter, pressed: true, modifiers, .. }
                if modifiers.is_none())
        });
        input.events.len() < before
    })
}
