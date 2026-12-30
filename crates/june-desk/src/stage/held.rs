//! A change that waits for the person: approve it, change it first, or
//! decline it.

use std::time::Duration;

use eframe::egui::{Label, Pos2, Rect, Ui, Vec2};
use june_protocol::OutboxId;
use serde_json::{Map, Value};

use super::{Decision, LOOK_FIRST, Laid, Stage};
use crate::ink::{self, BODY_LINE, Button, GAP, On, PAD, Weight, lay_out};

/// The held change whose words the person is changing.
#[derive(Debug)]
pub(super) struct Changing {
    outbox: OutboxId,
    /// The call's arguments as they were.
    before: Value,
    /// The words and numbers among them, by name.
    fields: Vec<(String, String)>,
}

impl Changing {
    /// None when it holds nothing that can be written in a field.
    fn new(outbox: &OutboxId, arguments: &Value) -> Option<Self> {
        let each = arguments.as_object()?.iter();
        let fields: Vec<(String, String)> = each
            .filter_map(|(name, value)| {
                let text = match value {
                    Value::String(text) => text.clone(),
                    Value::Number(number) => number.to_string(),
                    _ => return None,
                };
                Some((name.clone(), text))
            })
            .collect();
        (!fields.is_empty()).then(|| Self {
            outbox: outbox.clone(),
            before: arguments.clone(),
            fields,
        })
    }

    /// The arguments as they are now. A number that is none any more goes as
    /// it was written, and the daemon says what is wrong with it.
    fn arguments(&self) -> Value {
        let mut now: Map<String, Value> = self.before.as_object().cloned().unwrap_or_default();
        for (name, text) in &self.fields {
            let number = || {
                serde_json::from_str(text.trim())
                    .ok()
                    .filter(Value::is_number)
            };
            let value = match self.before[name.as_str()].is_number() {
                true => number(),
                false => None,
            };
            now.insert(name.clone(), value.unwrap_or_else(|| text.clone().into()));
        }
        now.into()
    }

    /// How far its fields have grown, for the height that is kept.
    pub(super) fn print(&self) -> usize {
        let lines = |(_, text): &(String, String)| text.len() * 64 + text.matches('\n').count();
        self.fields.iter().map(lines).sum()
    }

    /// The summary without the lines that are fields now.
    fn rest(&self, summary: &str) -> String {
        let is_field = |line: &str| {
            let mut names = self.fields.iter().map(|(name, _)| name.as_str());
            names.any(|name| line.strip_prefix(name).is_some_and(|l| l.starts_with(": ")))
        };
        let lines: Vec<&str> = summary.lines().filter(|line| !is_field(line)).collect();
        lines.join("\n")
    }
}

impl Stage {
    pub(super) fn is_changing(&self, outbox: &OutboxId) -> Option<&Changing> {
        self.changing.as_ref().filter(|one| one.outbox == *outbox)
    }

    /// Lays a held change out in a column `width` wide.
    pub(super) fn lay_held(&self, ui: &Ui, outbox: &OutboxId, summary: &str, width: f32) -> Laid {
        let look = &self.look;
        let wrap = width - 2.0 * PAD.x;
        let head = lay_out(ui, "HELD FOR YOU", look.label(On::Held), wrap, 1);
        let below = PAD.y + head.size().y + 2.0;
        let changing = self.is_changing(outbox);
        let words = changing.map(|changing| changing.rest(summary));
        let words = words.as_deref().unwrap_or(summary);
        let galley = lay_out(ui, words, look.body(On::Held), wrap, usize::MAX);
        let mut height = below + galley.size().y;
        if let Some(changing) = changing {
            height += self.outlines(ui, changing, wrap).1;
        }
        if self.asks {
            height += GAP + Button::HEIGHT;
        }
        let card = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, height + PAD.y));
        let texts = vec![(PAD.to_pos2(), head), (Pos2::new(PAD.x, below), galley)];
        Laid {
            fill: Some(look.held),
            edge: Some(look.held_edge),
            ..Laid::new(card, texts)
        }
    }

    /// Where each field's outline is, below the top of the first name, and
    /// how much they take together.
    fn outlines(&self, ui: &Ui, changing: &Changing, wrap: f32) -> (Vec<Rect>, f32) {
        let (body, mut top) = (self.look.body(On::Held), 0.0);
        let place = |(_, text): &(String, String)| {
            let high = ink::field_height(ui, text, &body, wrap);
            let at = Pos2::new(0.0, top + GAP + BODY_LINE);
            top = at.y + high;
            Rect::from_min_size(at, Vec2::new(wrap, high))
        };
        let places = changing.fields.iter().map(place).collect();
        (places, top)
    }

    /// The answers to a held change, at the foot of its `card`, and above
    /// them its words while the person changes them.
    pub(super) fn ask(
        &mut self,
        ui: &mut Ui,
        card: Rect,
        (outbox, arguments): (&OutboxId, Option<&Value>),
        decided: bool,
    ) -> Option<Decision> {
        let now = ui.input(|input| input.time);
        let seen = *self.seen.entry(outbox.clone()).or_insert(now);
        let left = LOOK_FIRST - (now - seen);
        if left > 0.0 {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64(left));
        }
        self.fields(ui, card, outbox);
        let changes = self.is_changing(outbox).is_some();
        let can = arguments.is_some_and(|arguments| Changing::new(outbox, arguments).is_some());
        let mut at = card.left_bottom() + Vec2::new(PAD.x, -PAD.y - Button::HEIGHT);
        let off = decided || left > 0.0;
        let mut press = |ui: &Ui, words: &str, weight: Weight| {
            let weight = if off { Weight::Off } else { weight };
            let button = Button::new(ui, &self.look, On::Held, weight, words);
            let wide = button.size().x;
            let pressed = button.show(ui, ui.scope_id().with((&outbox.0, words)), at);
            at.x += wide + GAP;
            pressed
        };
        let approve = press(ui, "Approve", Weight::Filled);
        let change = can && !changes && press(ui, "Change", Weight::Outlined);
        let back = changes && press(ui, "Leave it as it was", Weight::Outlined);
        let decline = press(ui, "Decline", Weight::Outlined);
        if change {
            self.changing = arguments.and_then(|arguments| Changing::new(outbox, arguments));
            let first = ui.scope_id().with((&outbox.0, 0_usize));
            ui.memory_mut(|memory| memory.request_focus(first));
        }
        if back {
            self.changing = None;
        }
        (approve || decline).then(|| Decision {
            outbox: outbox.clone(),
            approved: approve,
            changed: self
                .is_changing(outbox)
                .filter(|_| approve)
                .map(Changing::arguments),
        })
    }

    /// The words of the change in `card`, each in a field under its name.
    fn fields(&mut self, ui: &mut Ui, card: Rect, outbox: &OutboxId) {
        let Some(mut changing) = self.changing.take_if(|one| one.outbox == *outbox) else {
            return;
        };
        let wrap = card.width() - 2.0 * PAD.x;
        let (places, high) = self.outlines(ui, &changing, wrap);
        let foot = PAD.y + Button::HEIGHT + GAP;
        let origin = Vec2::new(card.min.x + PAD.x, card.max.y - foot - high);
        let body = self.look.body(On::Held);
        let scope = ui.scope_id();
        for (n, (place, (name, text))) in places.iter().zip(&mut changing.fields).enumerate() {
            let at = place.translate(origin);
            let words = lay_out(ui, name, self.look.small(On::Held), wrap, 1);
            let above = Rect::from_min_size(at.min - Vec2::new(0.0, words.size().y), words.size());
            let label = ui.put(above, Label::new(words).selectable(false));
            let edge = self.look.faint[On::Held as usize];
            let id = scope.with((&outbox.0, n));
            ink::field(ui, id, at, text, &body, edge).labelled_by(label.id);
        }
        self.changing = Some(changing);
    }
}
