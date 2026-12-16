//! The model of June's eye: a light instrument whose look is set by its
//! controls and whose state follows the agent loop's cues.
//!
//! [`state_for`] turns a protocol cue into a [`State`], and each state has a
//! row of [`Controls`]. [`Eye`] moves from one row to the next with springs,
//! a gaze servo, a heartbeat pulse, blinks and a focus hunt, and returns a
//! [`Frame`] on every tick. Pure: time comes in as seconds, the random
//! source is seeded, and nothing here does I/O.

#![forbid(unsafe_code)]

mod eye;
pub mod motion;
mod states;

pub use eye::{Eye, Frame, GazeTargets};
pub use states::{Controls, State, state_for};
