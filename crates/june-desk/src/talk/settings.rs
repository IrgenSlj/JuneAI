//! The person's settings that the daemon keeps, as far as the window follows
//! them itself.

use june_protocol::Endpoint;
use june_screen::page::{Detail, Length};
use serde_json::{Value, json};

use super::{Talk, Told};
use crate::link::http::{self, CallError};

const PATH: &str = "/api/settings";

/// What the window follows of them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Settings {
    /// How much of its work June shows.
    pub detail: Detail,
    /// How long its answers are.
    pub answers: Length,
    /// Whether June gets to know the person.
    pub knows: bool,
    /// Whether June lets other programs in.
    pub visitors: bool,
}

/// The settings as the daemon has them.
pub(super) fn read(at: &Endpoint) -> Result<Settings, CallError> {
    http::call(at, PATH, None).map(|settings| of(&settings))
}

impl Default for Settings {
    fn default() -> Self {
        of(&Value::Null)
    }
}

fn of(settings: &Value) -> Settings {
    Settings {
        detail: Detail::read(settings["transparency"].as_str().unwrap_or("")),
        answers: Length::read(settings["answers"].as_str().unwrap_or("")),
        knows: settings["knowsPerson"] != false,
        visitors: settings["visitors"] == true,
    }
}

impl Talk {
    /// How much of its work June shows.
    pub fn detail(&self) -> Detail {
        self.settings.detail
    }

    /// Shows this much from now on, once it is saved.
    pub fn show(&mut self, detail: Detail) {
        self.set(json!({ "transparency": detail.name() }));
    }

    /// How long June's answers are.
    pub fn answers(&self) -> Length {
        self.settings.answers
    }

    /// Has June give answers of this length from now on.
    pub fn answer(&mut self, length: Length) {
        self.set(json!({ "answers": length.name() }));
    }

    /// Whether June gets to know the person.
    pub fn knows(&self) -> bool {
        self.settings.knows
    }

    /// Has June get to know the person from now on, or no longer.
    pub fn get_to_know(&mut self, on: bool) {
        self.set(json!({ "knowsPerson": on }));
    }

    /// Whether June lets other programs in.
    pub fn lets_in(&self) -> bool {
        self.settings.visitors
    }

    /// Lets other programs in from now on, or no longer: those that are in
    /// then leave.
    pub fn let_in(&mut self, on: bool) {
        self.set(json!({ "visitors": on }));
    }

    fn set(&self, setting: Value) {
        self.line.run(Told::Failed, move |at, tell| {
            tell(Told::Settings(of(&http::put(at, PATH, &setting)?)));
            Ok(())
        });
    }

    /// Reads them again, after a file may have changed it.
    pub(super) fn look_at_settings(&self) {
        self.line.run(Told::Failed, |at, tell| {
            tell(Told::Settings(read(at)?));
            Ok(())
        });
    }
}
