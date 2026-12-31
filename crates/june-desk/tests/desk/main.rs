//! The desk without a window or a GPU.

mod app;
mod asks;
#[cfg(unix)]
mod background;
mod bar;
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
mod search;
mod settings;
mod setup;
mod stage;
mod system;
mod talk;
#[cfg(target_os = "macos")] // Only there can June keep a program to its folders.
mod tools;
mod undo;
mod window;
mod words;
