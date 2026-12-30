//! What can answer the person, in the settings: a button on each model and
//! the provider's key.

use eframe::egui::{OpenUrl, Pos2, Ui};
use june_screen::models::{Offer, Offers, Stands, State};

use super::Stage;
use super::settings::{Ask, Shown};
use crate::ink::{Button, GAP, On, Weight, lay_out};
use crate::talk::{Choice, Model};

const LOOKING: &str = "Looking for models";
const INTRO: &str = "Choose what answers you. A model on this computer keeps your words here. One at a provider gets them with each message, and the provider bills your account there.";
const SILENT: &str = "Ollama runs models on this computer, and does not run now. Open it, or get it first; June looks again when you come back.";
const CLOSED: &str = "Ollama runs models on this computer, and does not run now.";
const THROUGH: &str = "June reaches them through Ollama on this computer, which does not run now.";
const EMPTY: &str = "It has no model yet.";
const NO_KEY: &str = "June needs your key for it.";
/// Where a person gets Ollama.
const GET_OLLAMA: &str = "https://ollama.com/download";
const SUITED: &str = "Free, and light enough for this computer. June ranks them by her own tests. Ollama gets them from its library at ollama.com; none of your words go there.";

impl Stage {
    /// What can answer, from `top` down, which moves past it.
    pub(super) fn offers(
        &self,
        ui: &mut Ui,
        read: Option<&Result<Offers, String>>,
        shown: &mut Shown,
        top: &mut Pos2,
        width: f32,
    ) {
        let offers = match read {
            None => return self.say(ui, LOOKING, self.look.small(On::Tile), top, width),
            Some(Err(why)) => return self.say(ui, why, self.look.body(On::Tile), top, width),
            Some(Ok(offers)) => offers,
        };
        self.say(ui, INTRO, self.look.body(On::Tile), top, width);
        let mut note = offers.note.as_ref();
        for offer in &offers.list {
            top.y += GAP;
            // How to read the prices, before the first of them.
            if let Some(note) = note.take_if(|_| offer.away) {
                self.say(ui, note, self.look.aside(), top, width);
                top.y += GAP;
            }
            self.offer(ui, offer, shown, top, width);
        }
        top.y += GAP;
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
            State::Silent if offer.away => Some(THROUGH),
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
        } else if offer.state == State::Silent && !offer.away {
            let get = Button::new(ui, &self.look, On::Tile, Weight::Outlined, "Get Ollama");
            if get.show(ui, ui.scope_id().with("get"), *top) {
                ui.ctx().open_url(OpenUrl::new_tab(GET_OLLAMA));
            }
            top.y += Button::HEIGHT + GAP / 2.0;
        }
        if offer.needs_key {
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
            if let Some(words) = &model.words {
                self.beside(ui, words, beside, *top, width);
            }
            top.y += Button::HEIGHT + GAP / 2.0;
        }
        if offer.suggested.is_empty() {
            return;
        }
        self.say(ui, SUITED, self.look.aside(), top, width);
        let coming = shown.fetching.filter(|it| it.stands == Stands::Comes);
        for model in &offer.suggested {
            let mine = shown.fetching.filter(|fetch| fetch.model == model.id);
            let comes = coming.filter(|fetch| fetch.model == model.id);
            let (words, beside, weight, ask) = match (comes, coming) {
                (Some(fetch), _) => {
                    let words = format!("Stop getting {}", model.id);
                    (words, &fetch.words, Weight::Outlined, Ask::StopFetch)
                }
                // One at a time.
                (None, other) => {
                    let weight = other.map_or(Weight::Outlined, |_| Weight::Off);
                    let ask = Ask::Fetch(model.id.clone());
                    (format!("Get {}", model.id), &model.words, weight, ask)
                }
            };
            let button = Button::within(ui, &self.look, On::Tile, weight, &words, width);
            let left = top.x + button.size().x + GAP;
            if button.show(ui, ui.scope_id().with(&words), *top) {
                shown.asked = Some(ask);
            }
            self.beside(ui, beside, left, *top, width);
            top.y += Button::HEIGHT + GAP / 2.0;
            if let Some(Stands::Failed(why)) = mine.map(|fetch| &fetch.stands) {
                self.say(ui, why, self.look.aside(), top, width);
            }
        }
    }

    /// Small words from `left` on, beside a button at `top`.
    fn beside(&self, ui: &Ui, words: &str, left: f32, top: Pos2, width: f32) {
        let room = top.x + width - left;
        let words = lay_out(ui, words, self.look.small(On::Tile), room, 1);
        let down = (Button::HEIGHT - words.size().y) / 2.0;
        let at = Pos2::new(left, top.y + down);
        ui.painter().galley(at, words, self.look.faint[0]);
    }
}
