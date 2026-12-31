//! June's desk: the window that draws the stage, the rail and the eye with
//! egui and egui-wgpu. The event feed, the frame pacing and the eye
//! shader's inputs need no window, so tests drive them directly.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod app;
pub mod bar;
pub mod composer;
pub mod fonts;
pub mod gpu;
mod ink;
pub mod link;
pub mod look;
pub mod pace;
pub mod replay;
mod reply;
pub mod shot;
pub mod stage;
pub mod system;
pub mod talk;
pub mod turn;
