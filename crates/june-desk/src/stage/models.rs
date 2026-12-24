//! The models drawer: what can answer the person, in place of the
//! conversation, with a button on each model and the provider's key.

use eframe::egui::{Event, OpenUrl, Pos2, Rect, ScrollArea, Ui, UiBuilder};
use june_screen::models::{Offer, Offers, State};

use super::Stage;
use crate::ink::{self, Button, GAP, On, PAD, Weight, lay_out};
use crate::link::background::Runs;
use crate::talk::{Change, Choice, Model, Models};
use crate::turn::Act;

const INTRO: &str = "Choose what answers you. A model on this computer keeps your words here. One at a provider gets them with each message, and the provider bills your account there.";
const SILENT: &str = "Ollama runs models on this computer, and does not run now. Open it, or get it first; June looks again when you come back.";
const CLOSED: &str = "Ollama runs models on this computer, and does not run now.";
const EMPTY: &str = "It has no model yet.";
const NO_KEY: &str = "June needs your key for it.";
const CLOSED_WINDOW: &str = "With this window closed";
const RUNS_ON: &str = "June runs in the background, from login to logout.";
const OLDER: &str =
    "June runs in the background, and is still the one from before the last update.";
const STOPS: &str = "June stops when you close this window. In the background it runs from login to logout and keeps the time of your reminders.";
/// Where a person gets Ollama.
const GET_OLLAMA: &str = "https://ollama.com/download";

/// What the person asks for in the drawer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Ask {
    Choose(Model),
    /// Make the change to a key that the drawer holds.
    ChangeKey,
    OpenOllama,
    /// Run in the background, or no longer.
    Background(bool),
    /// They came back to the window, and may have changed what runs.
    Look,
}

/// How June stands while the drawer is open.
pub(super) struct Now {
    /// The model that answers at present.
    pub choice: Option<Choice>,
    /// Whether another can be chosen.
    pub can: bool,
    /// Whether Ollama starts.
    pub opening: bool,
    /// How June stands in the background, and whether that can change.
    pub background: Option<(Runs, bool)>,
}

/// What the drawer shows beside the offers, and what the person asks there.
pub(super) struct Shown<'a> {
    now: Option<&'a Choice>,
    /// Whether a model or a key can change now.
    pub can: bool,
    opening: bool,
    background: Option<(Runs, bool)>,
    pub change: &'a mut Option<(String, Change)>,
    /// The provider whose key changes.
    pub changing: Option<&'a str>,
    pub said: Option<&'a (String, String)>,
    pub asked: Option<Ask>,
}

impl Stage {
    /// Draws what can answer in `at`, the part of the tile that the
    /// conversation leaves to it.
    pub(super) fn models(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        models: &mut Models,
        now: &Now,
    ) -> Option<Ask> {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let (left, width) = ink::column(at.min.x, at.max.x);
        let mut top = Pos2::new(left, at.min.y + 2.0 * PAD.y);
        let back = |event: &Event| matches!(event, Event::WindowFocused(true));
        let look = ui.input(|input| input.events.iter().any(back));
        let look = look.then_some(Ask::Look);
        let offers = match &models.read {
            None => {
                let small = self.look.small(On::Tile);
                self.say(&ui, "Looking for models", small, &mut top, width);
                return look;
            }
            Some(Err(why)) => {
                self.say(&ui, why, self.look.body(On::Tile), &mut top, width);
                return look;
            }
            Some(Ok(offers)) => offers,
        };
        let area = ScrollArea::vertical().id_salt("models").auto_shrink(false);
        let mut shown = Shown {
            now: now.choice.as_ref(),
            can: now.can && models.changing.is_none(),
            opening: now.opening,
            background: now.background,
            change: &mut models.change,
            changing: models.changing.as_deref(),
            said: models.said.as_ref(),
            asked: look,
        };
        area.show(&mut ui, |ui| self.offers(ui, offers, &mut shown));
        shown.asked
    }

    fn offers(&self, ui: &mut Ui, offers: &Offers, shown: &mut Shown) {
        let origin = ui.min_rect().min;
        let (left, width) = ink::column(origin.x, origin.x + ui.available_width());
        let mut top = Pos2::new(left, origin.y + 2.0 * PAD.y);
        // First, for the lists below can be long.
        self.background(ui, shown, &mut top, width);
        self.say(ui, INTRO, self.look.body(On::Tile), &mut top, width);
        let mut note = offers.note.as_ref();
        for offer in &offers.list {
            top.y += GAP;
            // How to read the prices, before the first of them.
            if let Some(note) = note.take_if(|_| offer.away) {
                self.say(ui, note, self.look.aside(), &mut top, width);
                top.y += GAP;
            }
            self.offer(ui, offer, shown, &mut top, width);
        }
        ui.expand_to_include_y(top.y + PAD.y);
    }

    /// Whether June goes on with the window closed, and the switch for it.
    fn background(&self, ui: &Ui, shown: &mut Shown, top: &mut Pos2, width: f32) {
        let Some((runs, can)) = shown.background else {
            return;
        };
        let on = runs != Runs::Off;
        let (says, word) = match runs {
            Runs::On => (RUNS_ON, "Stop running in the background"),
            Runs::Older => (OLDER, "Stop running in the background"),
            Runs::Off => (STOPS, Act::RunInBackground.words()),
        };
        self.say(ui, CLOSED_WINDOW, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let weight = if can { Weight::Outlined } else { Weight::Off };
        if runs == Runs::Older {
            let words = Act::StartAgain.words();
            let again = Button::new(ui, &self.look, On::Tile, weight, words);
            if again.show(ui, ui.scope_id().with("start again"), *top) {
                shown.asked = Some(Ask::Background(true));
            }
            top.y += Button::HEIGHT + GAP;
        }
        let switch = Button::new(ui, &self.look, On::Tile, weight, word);
        if switch.show(ui, ui.scope_id().with("background"), *top) {
            shown.asked = Some(Ask::Background(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// One provider, from `top` down, which moves past it.
    fn offer(&self, ui: &mut Ui, offer: &Offer, shown: &mut Shown, top: &mut Pos2, width: f32) {
        let place = match offer.away {
            true => "outside this computer",
            false => "on this computer",
        };
        let place = lay_out(ui, place, self.look.small(On::Tile), width, 1);
        let end = Pos2::new(top.x + width - place.size().x, top.y + 2.0);
        ui.painter().galley(end, place, self.look.faint[0]);
        self.say(ui, &offer.name, self.look.body(On::Tile), top, width);
        self.say(ui, &offer.note, self.look.aside(), top, width);
        let missing = match offer.state {
            State::Silent if offer.can_open => Some(CLOSED),
            State::Silent => Some(SILENT),
            State::NoKey => Some(NO_KEY),
            State::Ready if offer.models.is_empty() => Some(EMPTY),
            State::Ready => None,
        };
        if let Some(missing) = missing {
            self.say(ui, missing, self.look.aside(), top, width);
        }
        if offer.can_open {
            let (words, weight) = match shown.opening {
                true => ("Opening Ollama", Weight::Off),
                false => ("Open Ollama", Weight::Outlined),
            };
            let open = Button::new(ui, &self.look, On::Tile, weight, words);
            if open.show(ui, ui.scope_id().with("open"), *top) {
                shown.asked = Some(Ask::OpenOllama);
            }
            top.y += Button::HEIGHT + GAP / 2.0;
        } else if offer.state == State::Silent {
            let get = Button::new(ui, &self.look, On::Tile, Weight::Outlined, "Get Ollama");
            if get.show(ui, ui.scope_id().with("get"), *top) {
                ui.ctx().open_url(OpenUrl::new_tab(GET_OLLAMA));
            }
            top.y += Button::HEIGHT + GAP / 2.0;
        }
        if offer.away {
            self.key(ui, offer, shown, top, width);
        }
        for model in &offer.models {
            let now = shown.now;
            let is_now = now.is_some_and(|now| now.route == offer.route && now.model == model.id);
            let weight = match (is_now, shown.can && offer.state == State::Ready) {
                (true, _) => Weight::Filled,
                (false, true) => Weight::Outlined,
                (false, false) => Weight::Off,
            };
            let button = Button::within(ui, &self.look, On::Tile, weight, &model.id, width);
            let beside = top.x + button.size().x + GAP;
            let id = ui.scope_id().with((&offer.route, &model.id));
            if button.show(ui, id, *top) {
                let choice = Choice {
                    route: offer.route.clone(),
                    model: model.id.clone(),
                };
                shown.asked = Some(Ask::Choose(Model {
                    choice,
                    provider: offer.name.clone(),
                    leaves_device: offer.away,
                }));
            }
            if let Some(price) = &model.price {
                let room = top.x + width - beside;
                let price = lay_out(ui, price, self.look.small(On::Tile), room, 1);
                let down = (Button::HEIGHT - price.size().y) / 2.0;
                let at = Pos2::new(beside, top.y + down);
                ui.painter().galley(at, price, self.look.faint[0]);
            }
            top.y += Button::HEIGHT + GAP / 2.0;
        }
    }
}
