//! The desk without a window or a GPU.

mod app;
mod asks;
#[cfg(unix)]
mod background;
mod carry;
mod composer;
mod cover;
mod feed;
mod fetching;
mod held;
#[cfg(unix)]
mod keys;
mod link;
mod look;
mod news;
#[cfg(unix)]
mod reminders;
mod room;
mod settings;
mod setup;
mod stage;
mod system;
mod talk;
mod undo;
mod window;
