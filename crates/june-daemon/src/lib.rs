//! The June daemon: a loopback HTTP server that owns the vault and serves the UI.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

/// Writes a line to standard error, for whoever runs the daemon. `eprintln!`
/// panics once the reader has gone, which would end the daemon with it.
#[macro_export]
macro_rules! note {
    ($($text:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($text)*);
    }};
}

mod added;
#[cfg(target_os = "macos")]
pub mod background;
pub mod calendar;
pub mod carry;
pub mod catalog;
pub mod chat;
pub mod clock;
pub mod computer;
pub mod config;
pub mod console;
pub mod disk;
pub mod doctor;
pub mod endpoint;
mod erasure;
mod events;
mod fence;
mod fetch;
mod frames;
mod held;
pub mod key;
pub mod live;
mod load;
mod local;
pub mod lock;
mod need;
pub mod net;
mod news;
pub mod opening;
mod own;
pub mod owner;
mod part;
pub mod paths;
mod prices;
pub mod providers;
pub mod random;
pub mod readiness;
pub mod receipts;
pub mod route;
pub mod search;
pub mod secrets;
pub mod server;
mod skills;
pub mod static_files;
mod summaries;
mod tasks;
mod today;
pub mod transcript;
mod unheard;
pub mod vault;
pub mod visit;
mod visits;
pub mod web;

pub use june_runtime::rights;

pub use server::{RunningServer, ServerOptions, start};
pub use web::HttpError;

pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
