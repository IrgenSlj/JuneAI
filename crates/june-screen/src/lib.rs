//! The model of June's eye: a light instrument whose look is set by its
//! controls and whose state follows the agent loop's cues.
//!
//! [`state_for`] turns a protocol cue into a [`State`], and each of the
//! eleven states has a row of [`Controls`] from design round 5; [`Desk`]
//! inputs add listening, privacy and sleep. [`Eye`] moves from one row to
//! the next with springs, a gaze servo, a heartbeat pulse, blinks and a
//! focus hunt, and returns a [`Frame`] on every tick. [`colour`] holds the
//! OKLab maths, the contrast check and the spring the lens colour eases
//! with; [`palette`] holds round 5's colours and the role colours of its
//! three families. Pure: time comes in as seconds, the random source is
//! seeded, and nothing here does I/O.

#![forbid(unsafe_code)]

pub mod colour;
mod eye;
pub mod motion;
pub mod palette;
mod states;

pub use eye::{Desk, Eye, Frame, GazeTargets};
pub use states::{Controls, Placement, State, state_for};
