//! The agent loop: a sans-I/O state machine that turns inputs into effects.
//!
//! The loop owns the rules of one run: one result per call, batches that
//! follow declared effects, steering, a reply cut at the output limit, a turn
//! limit, fitting the context by clearing and summarising, abort and resume. It does no I/O, keeps no clock and spawns
//! nothing; a host drives it with [`Run::step`].
//!
//! # Host contract
//!
//! - The host performs a step's effects in order. If an `Append` fails it
//!   stops the run and calls nothing else; on the next load [`resume`]
//!   closes the run as `interrupted`.
//! - `Append(Dispatched)` always precedes the `RunTools` it describes,
//!   `Append(Cleared)` the `CallModel` it shapes, and `Append(End)` the
//!   `Done`.
//! - The host answers `Summarise` like `CallModel`, with one `ModelDone`;
//!   it is June's note, so its deltas do not reach clients.
//! - After `CancelModel` the host still delivers one `ModelDone` with
//!   whatever arrived.
//! - After `CancelTools` the host reports each call that finishes as
//!   `ToolDone`, and sends `GraceOver` when its grace window closes. The
//!   window length is the host's.
//! - Stream deltas never pass through the loop; the host forwards them to
//!   clients.
//! - A `Prompt` that arrives while a run is active is queued like a
//!   `FollowUp` and comes back in `End.pending`; after the end it is ignored.
//! - The host sends `Exhausted` when its budget allows no further request,
//!   before the `ModelDone` that used it up. The batch still runs, and the
//!   run ends `Budget` where it would send the next request.
//! - A host may give a run calls of its own ([`Run::opening`]); the first
//!   request then follows their results.
//! - A host that can tell an untrue reply says so ([`Run::refute`]). The
//!   model is asked once more, without that reply. One that refuses what
//!   needs no tool is withdrawn: clients take it away, and the model is
//!   asked once more with no tools ([`Run::bare`]).
//! - Inputs that do not fit the state (late `ToolDone`, unknown ids,
//!   anything after the end) are ignored and produce no effects.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod entry;
mod request;
mod resume;
mod run;
pub mod schema;
pub mod text;
mod tool;

pub use entry::{Entry, Origin, Outcome, Reason, Rule, ToolResult};
pub use request::{Config, build_request, cut, cut_ahead, estimate};
pub use resume::resume;
pub use run::{Call, Doubt, Effect, End, Input, Pending, Refute, Run};
pub use tool::{ToolDef, ToolEffect};
