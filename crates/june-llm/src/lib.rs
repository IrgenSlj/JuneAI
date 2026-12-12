//! The model layer: one stream vocabulary and a codec per wire protocol.
//!
//! Sans-I/O. Bytes go in, events come out; the runtime moves bytes through
//! the egress gate. Codecs never panic: every failure is a final `Done`.

#![forbid(unsafe_code)]

mod anthropic;
mod assembler;
mod codec;
mod faux;
mod openai;
mod partial_json;
mod sse;
mod types;

pub use codec::{auth, decoder, encode, Auth, Decoder, WireRequest};
pub use faux::{FauxProvider, Script};
pub use partial_json::parse_partial;
pub use sse::SseDecoder;
pub use types::{
    Event, Failure, Input, Message, Part, Protocol, Request, StopReason, ToolSpec, Usage,
};
