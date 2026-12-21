//! The June daemon: a loopback HTTP server that owns the vault and serves the UI.

#![forbid(unsafe_code)]

pub mod catalog;
pub mod chat;
pub mod clock;
pub mod config;
pub mod console;
mod erasure;
mod events;
pub mod key;
pub mod live;
pub mod lock;
pub mod net;
pub mod owner;
pub mod paths;
mod prices;
pub mod providers;
pub mod random;
pub mod receipts;
pub mod secrets;
pub mod server;
pub mod static_files;
mod tasks;
pub mod transcript;
pub mod vault;
pub mod web;

pub use server::{RunningServer, ServerOptions, start};
pub use web::HttpError;

pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
