//! Pure context, tool scope and workflow logic. The host supplies bytes,
//! preserves provenance and executes requested effects.
#![forbid(unsafe_code)]

pub mod compaction;
pub mod mcp;
pub mod model;
pub mod node;
pub mod profile;
pub mod prompt;
pub mod schedule;
pub mod scope;
pub mod script;
pub mod task;
