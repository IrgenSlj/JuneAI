//! A provider's key in the settings: a way to add or remove it, and
//! what came of that.

use eframe::egui::{Frame, Id, Key, OpenUrl, Pos2, Rect, Stroke, StrokeKind};
use eframe::egui::{TextEdit, Ui, UiBuilder, Vec2};
use june_screen::models::{Offer, State};

use super::Stage;
use super::settings::{Ask, Shown};
use crate::ink::{self, BODY_LINE, Button, GAP, On, PAD, Weight};
use crate::talk::Change;

const CHANGING: &str = "One moment.";
const REMOVES: &str = "Many providers show a key only once, and June cannot bring it back.";

impl Stage {
    /// The key of `offer`, from `top` down, which moves past it.
    pub(super) fn key(
        &self,
        ui: &mut Ui,
        offer: &Offer,
        shown: &mut Shown,
        top: &mut Pos2,
        width: f32,
    ) {
        let aside = self.look.aside();
        if shown.changing == Some(&offer.route) {
            self.say(ui, CHANGING, aside.clone(), top, width);
        } else if let Some((_, said)) = shown.said.filter(|(route, _)| *route == offer.route) {
            self.say(ui, said, aside.clone(), top, width);
        }
        let id = ui.scope_id().with((&offer.route, "key"));
        let can = |weight| if shown.can { weight } else { Weight::Off };
        let button = |words, weight| Button::new(ui, &self.look, On::Tile, weight, words);
        // What a press opens is taller than the button, which may stand at
        // the foot of the view.
        let opens = Rect::from_min_size(*top, Vec2::new(width, 4.0 * Button::HEIGHT));
        let change = shown.change.as_mut();
        match change.filter(|(route, _)| *route == offer.route) {
            Some((_, Change::Keep(typed))) => {
                let why = format!(
                    "June keeps the key in this computer's key store and sends it to {} alone, first to ask for its models.",
                    offer.host
                );
                self.say(ui, &why, aside, top, width);
                let written = shown.can && !typed.trim().is_empty();
                let weight = if written { Weight::Filled } else { Weight::Off };
                let save = Button::new(ui, &self.look, On::Tile, weight, "Save key");
                let room = width - save.size().x - GAP;
                let field = Rect::from_min_size(*top, Vec2::new(room, Button::HEIGHT));
                let entered = self.typed(ui, id, field, &format!("Key for {}", offer.name), typed);
                let at = Pos2::new(field.max.x + GAP, top.y);
                if save.show(ui, id.with("save"), at) || entered && written {
                    shown.asked = Some(Ask::ChangeKey);
                }
            }
            Some((_, Change::Remove)) => {
                self.say(ui, REMOVES, aside, top, width);
                let remove = button("Remove it", can(Weight::Filled));
                let beside = Vec2::new(remove.size().x + GAP, 0.0);
                if remove.show(ui, id.with("remove it"), *top) {
                    shown.asked = Some(Ask::ChangeKey);
                }
                if button("Keep it", Weight::Outlined).show(ui, id.with("keep"), *top + beside) {
                    *shown.change = None;
                }
            }
            None if offer.state == State::Ready => {
                let remove = button("Remove key", can(Weight::Outlined));
                if remove.show(ui, id.with("remove"), *top) {
                    *shown.change = Some((offer.route.clone(), Change::Remove));
                    ui.scroll_to_rect(opens, None);
                }
            }
            None => {
                let add = button("Add your key", can(Weight::Outlined));
                let beside = Vec2::new(add.size().x + GAP, 0.0);
                if add.show(ui, id.with("add"), *top) {
                    let typed = Change::Keep(String::new());
                    *shown.change = Some((offer.route.clone(), typed));
                    ui.memory_mut(|memory| memory.request_focus(id));
                    ui.scroll_to_rect(opens, None);
                }
                if let Some(page) = &offer.key_page
                    && button("Get one", Weight::Outlined).show(ui, id.with("get"), *top + beside)
                {
                    ui.ctx().open_url(OpenUrl::new_tab(page));
                }
            }
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// The field `id` in the outline `at`, which shows a dot for each letter
    /// of the key or pass phrase; a screen reader calls it `name`. True when
    /// Enter ends it.
    pub(super) fn typed(
        &self,
        ui: &mut Ui,
        id: Id,
        at: Rect,
        name: &str,
        key: &mut String,
    ) -> bool {
        let edge = Stroke::new(1.0, self.look.faint[On::Tile as usize]);
        let radius = at.height() / 2.0;
        ui.painter()
            .rect_stroke(at, radius, edge, StrokeKind::Inside);
        let inset = Vec2::new(PAD.x, (at.height() - BODY_LINE) / 2.0);
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at.shrink2(inset)));
        let body = self.look.body(On::Tile);
        ink::caret(&mut ui, body.color);
        let mut field = TextEdit::singleline(key)
            .id(id)
            .password(true)
            .font(body.font_id)
            .text_color(body.color)
            .frame(Frame::NONE)
            .margin(Vec2::ZERO)
            .desired_width(at.width() - 2.0 * inset.x)
            .show(&mut ui);
        // Its undo history would hold the key after the field has gone.
        field.state.clear_undoer();
        field.state.store(ui.ctx(), id);
        let field = field.response.response.accessible_name(name);
        field.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter))
    }
}
