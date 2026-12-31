//! The contract between June's engine and its clients: the desk, the CLI,
//! headless hosts and other apps.
//!
//! A client sees a thread as a list of [`Item`]s. The engine sends
//! [`Event`]s in `seq` order: a full [`Item`] on every change, streamed text
//! as appends, and a [`Cue`] for its own state. Clients call [`Method`]s.
//! Every enum has an `Unknown` arm, so an older client keeps working against
//! a newer engine. Pure data: serde types, no I/O.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod cue;
mod endpoint;
mod event;
mod ids;
mod item;
mod left_out;
mod rpc;
mod words;

pub use cue::{Cue, WaitingOn};
pub use endpoint::Endpoint;
pub use event::{Event, EventBody};
pub use ids::{CallId, ItemId, OutboxId, Seq, TaskId, ThreadId, TurnId};
pub use item::{Item, ItemKind, ItemStatus, ReleaseMode};
pub use left_out::LeftOut;
pub use rpc::Method;
pub use words::{ASK_THERE, FROM_THE_WEB, decided, ended, plainly};

/// Protocol version. A change that an older client cannot read bumps it.
pub const VERSION: u32 = 1;
