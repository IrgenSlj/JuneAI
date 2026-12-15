//! The runtime: drives tasks and makes their records durable. The engine's
//! file, process and network I/O moves here from the daemon during E3.
#![forbid(unsafe_code)]

mod disk;
mod driver;
mod journal;
pub mod record;

pub use disk::{Disk, Opened};
pub use driver::{Command, Driver, Error};
pub use journal::{Fault, Journal, Memory};
