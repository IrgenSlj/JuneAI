//! The runtime: drives tasks, makes their records durable and gates their
//! model requests on receipts. The engine's
//! file, process and network I/O moves here from the daemon during E3.
#![forbid(unsafe_code)]

mod disk;
mod driver;
mod gate;
mod journal;
pub mod record;

pub use disk::{Disk, Opened};
pub use driver::{Command, Driver, Error};
pub use gate::{Gate, Receipts};
pub use journal::{Fault, Journal, Memory};
