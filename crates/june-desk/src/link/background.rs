//! June in the background, looked at and switched by the program `june`: it
//! runs with the window closed, and may be the daemon that ends by it.

use std::path::Path;

use june_protocol::Endpoint;

use super::key::run;

/// How June stands with no window open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runs {
    Off,
    On,
    /// It runs, and is of an older build than the program `june`.
    Older,
}

/// Whether June runs for the folder `config` with no window open; an error
/// where it cannot.
pub fn look(june: &Path, config: &Path) -> Result<Runs, String> {
    let folder = "--config-dir".as_ref();
    let arguments = ["background".as_ref(), folder, config.as_ref()];
    run(june, arguments, "").map(|said| match &said[..] {
        Endpoint::IN_BACKGROUND => Runs::On,
        Endpoint::OLDER_IN_BACKGROUND => Runs::Older,
        _ => Runs::Off,
    })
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
