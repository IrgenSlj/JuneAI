//! The person's settings that the daemon keeps, as far as the window follows
//! them itself.

use std::path::Path;
use std::time::SystemTime;

use june_protocol::Endpoint;
use june_screen::colours::Colours;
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
    /// Whether the bar shows the computer's own calendar.
    pub calendar: bool,
    /// Whether June may ask to search the web.
    pub search: bool,
    pub colours: Colours,
    /// Whether the window holds still.
    pub still: bool,
    /// Minutes that the wall clock is ahead of UTC.
    offset: i64,
}

/// The settings as the daemon has them.
pub(super) fn read(at: &Endpoint) -> Result<Settings, CallError> {
    http::call(at, PATH, None).map(|settings| of(&settings))
}

/// The settings as the file in the folder `config` has them, for the first
/// frames: the window opens in the person's colours, before June answers.
pub(super) fn saved(config: &Path) -> Settings {
    let bytes = std::fs::read(config.join("config.json")).unwrap_or_default();
    of(&serde_json::from_slice(&bytes).unwrap_or_default())
}

fn of(settings: &Value) -> Settings {
    Settings {
        detail: Detail::read(settings["transparency"].as_str().unwrap_or("")),
        answers: Length::read(settings["answers"].as_str().unwrap_or("")),
        knows: settings["knowsPerson"] != false,
        visitors: settings["visitors"] == true,
        calendar: settings["calendar"] == true,
        search: settings["search"] == true,
        colours: Colours::read(settings["colours"].as_str().unwrap_or("")),
        still: settings["still"] == true,
        offset: settings["offset"].as_i64().unwrap_or(0),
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

    /// Whether the bar shows the computer's own calendar.
    pub fn shows_calendar(&self) -> bool {
        self.settings.calendar
    }

    /// Shows it from now on, or no longer. The system asks the person too.
    pub fn show_calendar(&mut self, on: bool) {
        self.set(json!({ "calendar": on }));
    }

    /// Whether June may ask to search the web.
    pub fn searches(&self) -> bool {
        self.settings.search
    }

    /// Lets it from now on, or no longer. Each search still waits for them.
    pub fn let_search(&mut self, on: bool) {
        self.set(json!({ "search": on }));
    }

    /// The colours the window wears.
    pub fn colours(&self) -> Colours {
        self.settings.colours
    }

    /// Wears these from now on.
    pub fn wear(&mut self, colours: Colours) {
        self.set(json!({ "colours": colours.name() }));
    }

    /// Whether the window holds still.
    pub fn is_still(&self) -> bool {
        self.settings.still
    }

    /// Has the window hold still from now on, or move.
    pub fn hold_still(&mut self, on: bool) {
        self.set(json!({ "still": on }));
    }

    /// The minute of the day on the wall clock at `now`.
    pub fn minute(&self, now: SystemTime) -> u32 {
        let since = now.duration_since(SystemTime::UNIX_EPOCH);
        let minutes = since.map_or(0, |since| since.as_secs() / 60) as i64;
        (minutes + self.settings.offset).rem_euclid(24 * 60) as u32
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
