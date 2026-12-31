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
//! three families. [`relief`] draws the eye's body in the colour under it,
//! and [`iris`] holds the one part that carries colour. [`rail`] picks the
//! rail's edge and lays out its cells and the stage; [`panes`] splits the
//! stage; [`layout`] guards June's changes to both and keeps the history that
//! undoes them. [`day`] chooses the words of the bar.
//! [`Conversation`] holds the items a stream of events has built, and
//! [`page`] the blocks that show them; [`receipts`] says where its requests
//! went, [`steps`] what June did for one of them, [`reply`] reads the signs in a
//! model's words, and [`models`] what can
//! answer. Pure: time comes from the caller, the random source is seeded,
//! and nothing here does I/O.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod colour;
pub mod colours;
mod conversation;
pub mod day;
mod eye;
pub mod iris;
pub mod layout;
pub mod models;
pub mod motion;
pub mod page;
pub mod palette;
pub mod panes;
pub mod placement;
pub mod rail;
pub mod receipts;
pub mod relief;
pub mod reply;
mod states;
pub mod steps;
pub mod tools;

pub use conversation::Conversation;
pub use eye::{Desk, Eye, Frame, GazeTargets};
pub use states::{Controls, Placement, State, state_for};
