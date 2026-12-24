//! The person's settings that the daemon keeps, as far as the window follows
//! them itself.

use june_protocol::Endpoint;
use june_screen::page::Detail;
use serde_json::json;

use super::{Talk, Told};
use crate::link::http::{self, CallError};

const PATH: &str = "/api/settings";

/// How much of its work June shows, as the daemon has it.
pub(super) fn detail(at: &Endpoint) -> Result<Detail, CallError> {
    let settings = http::call(at, PATH, None)?;
    Ok(Detail::read(
        settings["transparency"].as_str().unwrap_or(""),
    ))
}

impl Talk {
    /// How much of its work June shows.
    pub fn detail(&self) -> Detail {
        self.detail
    }

    /// Shows this much from now on, once it is saved.
    pub fn show(&mut self, detail: Detail) {
        self.line.run(Told::Failed, move |at, tell| {
            http::put(at, PATH, &json!({ "transparency": detail.name() }))?;
            tell(Told::Detail(detail));
            Ok(())
        });
    }

    /// Reads it again, after a file may have changed it.
    pub(super) fn look_at_detail(&self) {
        self.line.run(Told::Failed, |at, tell| {
            tell(Told::Detail(detail(at)?));
            Ok(())
        });
    }
}
