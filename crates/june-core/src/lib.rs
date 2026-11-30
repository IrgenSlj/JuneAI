//! June's provider, turn, and vault rules. The daemon supplies I/O.

#![forbid(unsafe_code)]

mod reply;
mod thread;

pub use reply::{CompletedReply, ProviderProtocol, ReplyError, ReplyStream, Usage};
pub use thread::{parse_thread, Role, Thread, ThreadFormatError, Turn};
