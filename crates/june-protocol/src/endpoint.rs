use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Where a client on this machine reaches the running daemon. The daemon
/// keeps it in [`Endpoint::FILE`] and holds an OS lock on
/// [`Endpoint::LOCK`] for as long as it serves, so a file left by a daemon
/// that was killed is known to be stale: nothing holds its lock. A held lock
/// with no file is a daemon that starts or ends.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Endpoint {
    /// The protocol the daemon speaks; see [`crate::VERSION`].
    pub version: u32,
    pub port: u16,
    /// Sent with every call as `x-june-token`.
    pub token: String,
    /// When the program that serves was last changed, in milliseconds since
    /// 1970: which build it is. A June from before this field says nothing.
    #[serde(default)]
    pub built: Option<u64>,
}

impl Endpoint {
    pub const FILE: &'static str = "endpoint.json";
    pub const LOCK: &'static str = "endpoint.lock";
    /// What a client passes `june`, before the folder, to start a daemon
    /// that serves until its standard input closes.
    pub const SERVE: [&'static str; 3] = ["serve", "--exit-with-stdin", "--config-dir"];
    /// How the line begins that says the daemon serves and can be found.
    pub const READY: &'static str = "JUNE_READY ";
    /// What `june background` says when June runs with no window open.
    pub const IN_BACKGROUND: &'static str = "June runs in the background.";
    /// The same where that June is of an older build than the one asked.
    pub const OLDER_IN_BACKGROUND: &'static str =
        "June runs in the background, from before its last update.";
    /// The refusal of a resume after an event this conversation lacks: the
    /// client holds another history and starts over.
    pub const PAST_END: &'static str = "Last-Event-ID is past the end of this conversation";

    /// The folder every client and daemon of this person shares.
    pub fn default_dir(home: &Path) -> PathBuf {
        if cfg!(target_os = "macos") {
            home.join("Library/Application Support/ai.june.app")
        } else {
            home.join(".config/june")
        }
    }
}

/// Without the token, which opens the person's vault.
impl fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Endpoint")
            .field("version", &self.version)
            .field("port", &self.port)
            .finish_non_exhaustive()
    }
}
