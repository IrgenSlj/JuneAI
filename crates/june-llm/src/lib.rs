//! The model layer: one stream vocabulary and a codec per wire protocol.
//!
//! Sans-I/O. Bytes go in, events come out; the runtime moves bytes through
//! the egress gate. Codecs never panic: every failure is a final `Done`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod anthropic;
mod assembler;
mod catalog;
mod codec;
mod faux;
mod openai;
mod partial_json;
mod price;
mod sse;
mod types;
mod wire;

pub use anthropic::DEFAULT_MAX_TOKENS;
pub use catalog::{ListRequest, ModelInfo, ModelPage, list_request, parse_models};
pub use codec::{Auth, auth, decoder, encode};
pub use faux::{FauxProvider, Script};
pub use partial_json::parse_partial;
pub use price::{Price, Rates};
pub use sse::SseDecoder;
pub use types::{
    Event, Failure, Input, Message, Part, Protocol, Request, StopReason, ToolSpec, Usage,
};
