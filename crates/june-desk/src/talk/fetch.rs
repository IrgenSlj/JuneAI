//! A model for this computer that Ollama fetches because the person pressed
//! for it: how far it is, and what June does once it is there.

use std::time::Duration;

use june_screen::models::{Fetch, Stands};
use serde_json::json;

use super::{Choice, LOCAL, Phase, Talk, Told};
use crate::link::http;

/// The time between two looks at how far it is.
const LOOK_AGAIN: Duration = Duration::from_millis(700);
const PATH: &str = "/api/providers/ollama/fetch";

/// What the window knows of it.
#[derive(Default)]
pub(super) struct Fetching {
    now: Option<Fetch>,
    /// A look is on its way.
    looks: bool,
}

impl Talk {
    /// The model that is fetched now, or could not be.
    pub fn fetching(&self) -> Option<&Fetch> {
        self.fetching.now.as_ref()
    }

    /// What June says while it waits for the only model it will have.
    pub(super) fn coming(&self) -> Option<String> {
        let fetch = self.fetching().filter(|_| self.is_fetching())?;
        Some(format!(
            "I am getting {}, so that I can answer you on this computer. {}. This can take a while: leave June open and do something else.",
            fetch.model, fetch.words
        ))
    }

    fn is_fetching(&self) -> bool {
        self.fetching()
            .is_some_and(|fetch| fetch.stands == Stands::Comes)
    }

    /// Has Ollama fetch `model`. Nothing but the person's press comes here.
    pub(crate) fn fetch(&mut self, model: &str) {
        if self.is_fetching() {
            return;
        }
        self.fetching.now = Some(Fetch::begun(model));
        self.fetching.looks = true;
        let asked = json!({ "model": model });
        self.line.run(Told::NotFetched, move |at, tell| {
            let now = http::call(at, PATH, Some(&asked))?;
            tell(Told::Fetch(Fetch::read(&now)));
            Ok(())
        });
    }

    pub(crate) fn stop_fetch(&mut self) {
        self.line.run(Told::Failed, |at, tell| {
            http::call(at, &format!("{PATH}/stop"), Some(&json!({})))?;
            tell(Told::Fetch(None));
            Ok(())
        });
    }

    /// Looks how far it is, one look at a time: one that began before this
    /// window opened goes on too.
    pub(super) fn look_at_fetch(&mut self) {
        self.look_at_fetch_in(Duration::ZERO);
    }

    fn look_at_fetch_in(&mut self, wait: Duration) {
        if std::mem::replace(&mut self.fetching.looks, true) {
            return;
        }
        self.line.run(Told::NotFetched, move |at, tell| {
            std::thread::sleep(wait);
            tell(Told::Fetch(Fetch::read(&http::call(at, PATH, None)?)));
            Ok(())
        });
    }

    pub(super) fn hear_fetch(&mut self, now: Option<Fetch>) {
        self.fetching.looks = false;
        let came = self.is_fetching();
        self.fetching.now = now;
        match self.fetching().map(|fetch| &fetch.stands) {
            Some(Stands::Comes) => self.look_at_fetch_in(LOOK_AGAIN),
            Some(Stands::There) => {
                let model = self.fetching.now.take().map(|fetch| fetch.model);
                // One that was there before this window looked is no news.
                if let Some(model) = model.filter(|_| came) {
                    self.fetched(model);
                }
            }
            Some(Stands::Failed(_)) | None => {}
        }
    }

    pub(super) fn not_fetched(&mut self, why: String) {
        self.fetching = Fetching::default();
        self.note = Some(why);
    }

    /// The model is there. Without another June goes on with it: the person
    /// pressed for it.
    fn fetched(&mut self, model: String) {
        self.look_again();
        let choice = Choice {
            route: LOCAL.to_owned(),
            model,
        };
        let wanted = match &self.phase {
            Phase::NeedsModel => true,
            Phase::Waits(waits, _) => waits.choice == choice,
            _ => false,
        };
        if wanted {
            self.asked = Some(choice);
            // A look that began before tells nothing now.
            self.looking = false;
            self.open();
        }
    }
}
