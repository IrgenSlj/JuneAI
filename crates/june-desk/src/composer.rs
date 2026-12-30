//! The foot of the conversation's tile, where the person talks to June: the
//! field with its button, what the daemon needs before that, what came of
//! the last act, and the mark that says June is an AI.

use eframe::egui::text::{CCursor, CCursorRange};
use eframe::egui::text_edit::TextEditState;
use eframe::egui::{
    Event, Frame, Id, Key, KeyboardShortcut, Modifiers, Pos2, Rect, ScrollArea, Stroke, StrokeKind,
    TextBuffer, TextEdit, TextFormat, Ui, UiBuilder, Vec2,
};
use june_screen::page;
use june_screen::palette::Family;

use crate::ink::{
    self, BODY_LINE, Button, CARD_RADIUS, GAP, Look, On, PAD, SMALL_LINE, Weight, colour, lay_out,
};
use crate::link::{Kind, News};
use crate::talk::{Drawer, Model, Phase, Sent, Talk};
use crate::turn::Card;

/// The most rows the field grows to; more scroll inside it. A sent message
/// shows as many.
const ROWS: usize = 6;
/// Between a line of small words and the card.
const NEAR: f32 = 6.0;

/// Said wherever a conversation begins (AI Act, Art. 50(1)).
const BEGIN: &str = "New conversation";
/// The same where the mark needs the room.
const BEGIN_SHORT: &str = "New";
/// The least of a model's name that the mark shows.
const NAME: &str = "a-name";
const NOTICE: &str =
    "June is an AI program, not a person. What it says can be wrong: check what matters.";
/// Said under a message for the task that runs.
const WAITS: &str = "June reads this after its current step";
/// How an answer to June's hello begins.
const NAMED: &str = "My name is ";
/// Said at all times.
const MARK: &str = "June · AI";

#[derive(Debug)]
pub struct Composer {
    look: Look,
    typing: bool,
    /// June wrote how an answer begins: the caret goes after it.
    at_end: bool,
}

impl Composer {
    pub fn new(family: Family) -> Self {
        Self {
            look: Look::new(family),
            typing: false,
            at_end: false,
        }
    }

    /// Draws in the colours of `family` from now on.
    pub fn wear(&mut self, family: Family) {
        self.look = Look::new(family);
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
        let mut gap = 0.0;
        if matches!(talk.phase(), Phase::Opening | Phase::Ready(_)) {
            foot = self.field(ui, Pos2::new(left, foot), width, talk);
            gap = GAP;
        } else if talk.looks_on_return() {
            // The person may have repaired it elsewhere.
            let back = |event: &Event| matches!(event, Event::WindowFocused(true));
            if ui.input(|input| input.events.iter().any(back)) {
                talk.open();
            }
        }
        if let Some(turn) = talk.turn().filter(|_| !talk.turn_joins()) {
            let card = Card::new(ui, &self.look, &turn, width);
            foot -= card.height() + gap;
            if let Some(act) = card.show(ui, &self.look, Pos2::new(left, foot)) {
                talk.act(act);
            }
            if let Some(kept) = talk.kept() {
                foot = self.bubble(ui, kept, Pos2::new(left, foot - GAP), width);
            }
        }
        if let Some(note) = talk.note() {
            let small = self.look.small(On::Tile);
            foot = self.say(ui, &note, small, Pos2::new(left, foot - NEAR), width);
        }
        if let Some(words) = talk.visitors() {
            let (top, pressed) = self.visitors(ui, &words, Pos2::new(left, foot - NEAR), width);
            if pressed {
                talk.let_in(false);
            }
            foot = top;
        }
        let newest = talk.news().next().cloned();
        if let Some(mut newest) = newest {
            if newest.kind == Kind::Hello
                && let Phase::Ready(model) = talk.phase()
            {
                newest.title = hello(model);
                NAMED.clone_into(&mut newest.thread);
            }
            let more = talk.news().count() - 1;
            let on = match newest.kind {
                // An answer does not write over their words.
                Kind::Hello | Kind::Question => talk.draft.trim().is_empty(),
                _ => talk.can_turn(),
            };
            let at = Pos2::new(left, foot - GAP);
            let (top, pressed, left) = self.news(ui, at, width, &newest, more, on);
            match newest.kind {
                Kind::Fact { .. } if left || pressed => {
                    talk.answer_fact(&newest.thread, pressed);
                }
                Kind::Hello | Kind::Question if left => talk.answer_question(None),
                Kind::Hello | Kind::Question if pressed => {
                    talk.answer_question(Some(&newest.thread));
                    self.at_end = true;
                }
                _ if left => talk.leave(&newest.thread),
                _ if !pressed => {}
                Kind::Reminder => talk.tick(&newest.thread),
                Kind::Skipped => talk.run_skipped(&newest.thread),
                Kind::Ended => talk.open_news(&newest.thread),
                Kind::Fact { .. } | Kind::Hello | Kind::Question | Kind::Visitor => {}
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
    /// opens to choose another; at the end, the ways to the receipts, the
    /// settings, a new conversation and back from the news.
    fn mark(&self, ui: &Ui, at: Pos2, width: f32, talk: &mut Talk) {
        let (mut words, mut place) = (MARK.to_owned(), 0.0);
        if let Phase::Ready(model) | Phase::Waits(model, _) = talk.phase() {
            let runs = format!("{words} · {}", runs(model));
            words = format!("{runs} · {}", model.choice.model);
            // Where the words go, and enough of the name to be told by.
            let least = format!("{runs} · {NAME}");
            let small = self.look.small(On::Tile);
            place = lay_out(ui, &least, small, f32::INFINITY, 1).size().x;
        }
        let mut room = width;
        let mut quiet = |words: &str, id| {
            let mut button = Button::new(ui, &self.look, On::Tile, Weight::Quiet, words);
            if words == BEGIN && room - button.size().x - GAP < place {
                button = Button::new(ui, &self.look, On::Tile, Weight::Quiet, BEGIN_SHORT);
            }
            room -= button.size().x;
            let at = Pos2::new(at.x + room, at.y);
            room -= GAP;
            button.show(ui, Id::unique(id), at)
        };
        let close = talk.drawer().map(|drawer| match drawer {
            Drawer::Receipts(_) => "Close receipts",
            Drawer::Cover(_) => "Close cover",
            Drawer::Settings(_) => "Close settings",
            Drawer::Carry(_) => "Close file",
        });
        if let Some(close) = close {
            let escape = ui.input(|input| input.key_pressed(Key::Escape));
            if quiet(close, "receipts") || escape {
                talk.close_drawer();
            }
        } else if !talk.conversation().items().is_empty() && quiet("Receipts", "receipts") {
            talk.open_receipts();
        }
        let can = talk.can_open_settings() && talk.models().is_none();
        if can && quiet("Settings", "settings") {
            talk.open_settings();
        }
        if talk.can_begin() && quiet(BEGIN, "new conversation") {
            talk.begin();
        }
        if talk.has_left() && talk.can_turn() && quiet("Back", "back") {
            talk.go_back();
        }
        if can {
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
    /// a card that ends at `foot` with a button that opens it, runs it, keeps
    /// it or, for a reminder, says that it is done. Returns its top, whether
    /// the button was pressed, and whether the one that turns it down was.
    fn news(
        &self,
        ui: &Ui,
        foot: Pos2,
        width: f32,
        told: &News,
        more: usize,
        on: bool,
    ) -> (f32, bool, bool) {
        let (word, on, rows) = match told.kind {
            Kind::Reminder => ("Done", true, 4),
            Kind::Skipped => ("Run now", on, 4),
            Kind::Fact { waits: true } => ("Keep", true, 4),
            Kind::Fact { waits: false } => ("Good", true, 4),
            Kind::Ended | Kind::Visitor => ("Open", on, 1),
            Kind::Hello | Kind::Question => ("Answer", on, 4),
        };
        let other = match told.kind {
            Kind::Skipped => Some("Leave it"),
            Kind::Fact { .. } => Some("Forget"),
            Kind::Hello | Kind::Question => Some("Not now"),
            _ => None,
        };
        let weight = if on { Weight::Outlined } else { Weight::Off };
        let open = Button::new(ui, &self.look, On::June, weight, word);
        let leave = other.map(|words| Button::new(ui, &self.look, On::June, Weight::Quiet, words));
        let more = match more {
            0 => String::new(),
            more => format!("and {more} more"),
        };
        let more = lay_out(ui, &more, self.look.small(On::June), f32::INFINITY, 1);
        let from = foot.x + PAD.x;
        let across = foot.x + width - PAD.x - open.size().x;
        let apart = leave.as_ref().map_or(0.0, |leave| leave.size().x + GAP);
        let room = across - apart - from - more.size().x - 2.0 * GAP;
        let title = lay_out(ui, &told.title, self.look.body(On::June), room, rows);
        let tall = title.size().y.max(Button::HEIGHT) + 2.0 * PAD.y;
        let card = above(foot, Vec2::new(width, tall));
        ui.painter()
            .rect_filled(card, CARD_RADIUS, colour(self.look.june));
        let at = Pos2::new(across, card.center().y - open.size().y / 2.0);
        let left = leave.is_some_and(|leave| {
            let at = Pos2::new(across - apart, at.y);
            leave.show(ui, Id::unique("leave"), at)
        });
        let beside = from + title.size().x + GAP;
        for (x, words, ink) in [
            (from, title, self.look.ink),
            (beside, more, self.look.faint),
        ] {
            let down = card.center().y - words.size().y / 2.0;
            ui.painter()
                .galley(Pos2::new(x, down), words, ink[On::June as usize]);
        }
        (card.min.y, open.show(ui, Id::unique("news"), at), left)
    }

    /// Words in `format` that end at `foot`. Returns their top.
    fn say(&self, ui: &Ui, words: &str, format: TextFormat, foot: Pos2, width: f32) -> f32 {
        let ink = format.color;
        let galley = lay_out(ui, words, format, width, usize::MAX);
        let at = Pos2::new(foot.x, foot.y - galley.size().y);
        ui.painter().galley(at, galley, ink);
        at.y
    }

    /// The sign that other programs are in, which ends at `foot`, with the
    /// button that sends them away. Returns its top, and whether that was
    /// pressed.
    fn visitors(&self, ui: &Ui, words: &str, foot: Pos2, width: f32) -> (f32, bool) {
        let close = Button::new(ui, &self.look, On::Tile, Weight::Outlined, "Close the door");
        let room = width - close.size().x - GAP;
        let words = lay_out(ui, words, self.look.body(On::Tile), room, 4);
        let tall = words.size().y.max(Button::HEIGHT);
        let row = above(foot, Vec2::new(width, tall));
        let at = Pos2::new(row.min.x, row.center().y - words.size().y / 2.0);
        ui.painter()
            .galley(at, words, self.look.ink[On::Tile as usize]);
        let at = Pos2::new(
            row.max.x - close.size().x,
            row.center().y - close.size().y / 2.0,
        );
        (row.min.y, close.show(ui, Id::unique("close the door"), at))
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
        self.bubble(ui, &sent.text, foot, width)
    }

    /// The person's words in a card that ends at `foot`. Returns its top.
    fn bubble(&self, ui: &Ui, text: &str, foot: Pos2, width: f32) -> f32 {
        let words = ink::yours(ui, &self.look, text, width, ROWS);
        let size = words.size() + 2.0 * PAD;
        let card = above(foot, size).translate(Vec2::new(width - size.x, 0.0));
        let painter = ui.painter();
        painter.rect_filled(card, CARD_RADIUS, colour(self.look.you));
        painter.galley(card.min + PAD, words, self.look.ink[On::You as usize]);
        card.min.y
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
        if std::mem::take(&mut self.at_end) {
            let end = CCursorRange::one(CCursor::new(talk.draft.chars().count()));
            let mut state = TextEditState::load(ui.ctx(), field).unwrap_or_default();
            state.cursor.set_char_range(Some(end));
            state.store(ui.ctx(), field);
            ui.memory_mut(|memory| memory.request_focus(field));
        }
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

/// June's hello, which says where the person's words go.
fn hello(model: &Model) -> String {
    let stay = if model.leaves_device {
        format!("Your words go to {}.", model.provider)
    } else {
        "Your words stay on this computer.".to_owned()
    };
    format!("Hello, I am June. What shall I call you, and what can I help with first? {stay}")
}

/// Where the model runs. Its name comes after: a line too long loses its end.
fn runs(model: &Model) -> String {
    if model.leaves_device {
        format!("outside this computer, at {}", model.provider)
    } else {
        "on this computer".to_owned()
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
