//! The newest thing June tells first, in a card above the field with its
//! answers, and the field in which the person fixes what June noted of them.

use eframe::egui::{Id, Pos2, Rect, Ui, Vec2};

use super::{Composer, above, takes_enter};
use crate::ink::{self, Button, CARD_RADIUS, GAP, On, PAD, Weight, colour, lay_out};
use crate::link::{Kind, News};
use crate::talk::{Model, Phase, Talk};

/// How an answer to June's hello begins.
const NAMED: &str = "My name is ";

/// The fact that the person is writing anew.
#[derive(Debug)]
pub(super) struct Fixing {
    /// What names it to June.
    key: String,
    text: String,
}

/// What a press on the card says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Press {
    /// Opens it, runs it, keeps it or, for a reminder, says that it is done.
    Yes,
    /// Turns it down.
    No,
    /// Opens the field for a fact.
    Fix,
}

impl Composer {
    /// The newest of June's news in a card that ends above `foot`, and what
    /// the person says to it. Returns its top, or `foot` if there is none.
    pub(super) fn tell(&mut self, ui: &mut Ui, foot: Pos2, width: f32, talk: &mut Talk) -> f32 {
        let at = foot - Vec2::new(0.0, GAP);
        // One they are writing on stays under their hands when more comes.
        if let Some(mut fixing) = self.fixing.take()
            && talk.news().any(|news| news.thread == fixing.key)
        {
            let (top, press) = self.fix(ui, at, width, &mut fixing.text);
            match press {
                Some(Press::Yes) => talk.answer_fact(&fixing.key, true, Some(&fixing.text)),
                Some(_) => {}
                None => self.fixing = Some(fixing),
            }
            return top;
        }
        let Some(mut newest) = talk.news().next().cloned() else {
            return foot.y;
        };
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
        let (top, press) = self.news(ui, at, width, &newest, more, on);
        let key = newest.thread;
        match (press, newest.kind) {
            (None, _) => {}
            (Some(Press::Fix), _) => {
                ui.memory_mut(|memory| memory.request_focus(field()));
                let text = newest.fact;
                self.fixing = Some(Fixing { key, text });
            }
            (Some(press), Kind::Fact { .. }) => talk.answer_fact(&key, press == Press::Yes, None),
            (Some(Press::No), Kind::Hello | Kind::Question) => talk.answer_question(None),
            (Some(Press::Yes), Kind::Hello | Kind::Question) => {
                talk.answer_question(Some(&key));
                self.at_end = true;
            }
            (Some(Press::No), _) => talk.leave(&key),
            (Some(Press::Yes), Kind::Reminder) => talk.tick(&key),
            (Some(Press::Yes), Kind::Skipped) => talk.run_skipped(&key),
            (Some(Press::Yes), Kind::Ended) => talk.open_news(&key),
            (Some(Press::Yes), Kind::Visitor) => {}
        }
        top
    }

    /// What `told` says, how many `more` there are, and its buttons, in a
    /// card that ends at `foot`. Returns its top and what was pressed.
    fn news(
        &self,
        ui: &Ui,
        foot: Pos2,
        width: f32,
        told: &News,
        more: usize,
        on: bool,
    ) -> (f32, Option<Press>) {
        let (word, on, rows) = match told.kind {
            Kind::Reminder => ("Done", true, 4),
            Kind::Skipped => ("Run now", on, 4),
            Kind::Fact { waits: true } => ("Keep", true, 4),
            Kind::Fact { waits: false } => ("Good", true, 4),
            Kind::Ended | Kind::Visitor => ("Open", on, 1),
            Kind::Hello | Kind::Question => ("Answer", on, 4),
        };
        // From the right, after the first.
        let others: &[(&str, Press)] = match told.kind {
            Kind::Skipped => &[("Leave it", Press::No)],
            Kind::Fact { .. } => &[("Fix", Press::Fix), ("Forget", Press::No)],
            Kind::Hello | Kind::Question => &[("Not now", Press::No)],
            _ => &[],
        };
        let weight = if on { Weight::Outlined } else { Weight::Off };
        let button = |weight, words| Button::new(ui, &self.look, On::June, weight, words);
        let mut buttons = vec![(button(weight, word), "news", Press::Yes)];
        for &(words, press) in others {
            let id = if press == Press::Fix { "fix" } else { "leave" };
            buttons.push((button(Weight::Quiet, words), id, press));
        }
        let more = match more {
            0 => String::new(),
            more => format!("and {more} more"),
        };
        let more = lay_out(ui, &more, self.look.small(On::June), f32::INFINITY, 1);
        let from = foot.x + PAD.x;
        let wide: f32 = buttons.iter().map(|(it, ..)| it.size().x + GAP).sum();
        let room = width - 2.0 * PAD.x - wide - more.size().x - GAP;
        let title = lay_out(ui, &told.title, self.look.body(On::June), room, rows);
        let tall = title.size().y.max(Button::HEIGHT) + 2.0 * PAD.y;
        let card = above(foot, Vec2::new(width, tall));
        ui.painter()
            .rect_filled(card, CARD_RADIUS, colour(self.look.june));
        let beside = from + title.size().x + GAP;
        for (x, words, ink) in [
            (from, title, self.look.ink),
            (beside, more, self.look.faint),
        ] {
            let down = card.center().y - words.size().y / 2.0;
            ui.painter()
                .galley(Pos2::new(x, down), words, ink[On::June as usize]);
        }
        (card.min.y, answers(ui, card, buttons))
    }

    /// The field that holds what June noted, `text`, in a card that ends at
    /// `foot`. Enter saves it too. Returns its top and what was pressed.
    fn fix(&self, ui: &mut Ui, foot: Pos2, width: f32, text: &mut String) -> (f32, Option<Press>) {
        let id = field();
        let has_keys = ui.memory(|memory| memory.has_focus(id));
        let can = !text.trim().is_empty();
        let entered = has_keys && takes_enter(ui) && can;
        let weight = if can { Weight::Outlined } else { Weight::Off };
        let button = |weight, words| Button::new(ui, &self.look, On::June, weight, words);
        let buttons = vec![
            (button(weight, "Save"), "news", Press::Yes),
            (button(Weight::Quiet, "Back"), "leave", Press::No),
        ];
        let wide: f32 = buttons.iter().map(|(it, ..)| it.size().x + GAP).sum();
        let room = width - 2.0 * PAD.x - wide;
        let body = self.look.body(On::June);
        let high = ink::field_height(ui, text, &body, room);
        let tall = high.max(Button::HEIGHT) + 2.0 * PAD.y;
        let card = above(foot, Vec2::new(width, tall));
        ui.painter()
            .rect_filled(card, CARD_RADIUS, colour(self.look.june));
        let at = Pos2::new(card.min.x + PAD.x, card.center().y - high / 2.0);
        let at = Rect::from_min_size(at, Vec2::new(room, high));
        let edge = self.look.faint[On::June as usize];
        ink::field(ui, id, at, text, &body, edge).accessible_name("What June noted");
        let press = answers(ui, card, buttons);
        (card.min.y, press.or(entered.then_some(Press::Yes)))
    }
}

/// Shows `buttons` in `card` from its right edge on. Returns the one pressed.
fn answers(ui: &Ui, card: Rect, buttons: Vec<(Button, &str, Press)>) -> Option<Press> {
    let mut right = card.max.x - PAD.x;
    let mut pressed = None;
    for (button, id, press) in buttons {
        let size = button.size();
        let at = Pos2::new(right - size.x, card.center().y - size.y / 2.0);
        right = at.x - GAP;
        if button.show(ui, Id::unique(id), at) {
            pressed = Some(press);
        }
    }
    pressed
}

/// The field in which a fact is fixed.
fn field() -> Id {
    Id::unique("fact")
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
