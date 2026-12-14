//! The harness turns a node library and a model profile into what one run
//! loads. It is pure: the host passes bytes in and does all I/O.
//!
//! - [`node`]: the `SKILL.md` front matter parser.
//! - [`model`]: model profiles and the tool loading plan.
#![forbid(unsafe_code)]

pub mod model;
pub mod node;
