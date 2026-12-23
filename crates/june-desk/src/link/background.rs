//! June in the background, looked at and switched by the program `june`: it
//! runs with the window closed, and may be the daemon that ends by it.

use std::path::Path;

use june_protocol::Endpoint;

use super::key::run;

/// Whether June runs with no window open; an error where it cannot.
pub fn is_on(june: &Path) -> Result<bool, String> {
    run(june, ["background".as_ref()], "").map(|said| said == Endpoint::IN_BACKGROUND)
}

/// Has June run in the background from now on for the folder `config`, or
/// no longer.
pub fn switch(june: &Path, config: &Path, on: bool) -> Result<(), String> {
    let turn = if on { "on" } else { "off" };
    let folder = "--config-dir".as_ref();
    let arguments = [
        "background".as_ref(),
        turn.as_ref(),
        folder,
        config.as_ref(),
    ];
    run(june, arguments, "").map(drop)
}
