//! Nodes: a `SKILL.md` with a `node.json` beside it, loaded into a library.

pub mod compile;
pub mod frontmatter;
pub mod library;
pub mod profile;
pub mod spec;
#[cfg(test)]
pub(crate) mod testing;

pub use compile::{Bounds, CompileError, Host, Lint, Model, RunSpec, compile};
pub use frontmatter::{FrontMatter, NodeError, parse};
pub use library::{Library, LibraryError, Node};
pub use spec::{NodeSpec, SpecError};
