//! The runtime: drives tasks, makes their records durable, gates their
//! model requests on receipts and dispatches their tool calls. The engine's
//! file, process and network I/O moves here from the daemon during E3.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod disk;
mod driver;
pub mod env;
mod gate;
mod journal;
pub mod mcp;
mod projection;
pub mod record;
pub mod rights;
pub mod script;
mod tools;
mod writer;

pub use disk::{Disk, Follow, Opened};
pub use driver::{Command, Driver, Error};
pub use gate::{Gate, Receipts};
pub use journal::{Fault, Journal, Memory};
pub use projection::{Projection, outcome_code};
pub use tools::{Answer, Tool, Tools};
pub use writer::{Found, Writer};
