//! Nodes: a `SKILL.md` with a `node.json` beside it, loaded into a library.

pub mod frontmatter;
pub mod library;
pub mod spec;

pub use frontmatter::{FrontMatter, NodeError, parse};
pub use library::{Library, LibraryError, Node};
pub use spec::{NodeSpec, SpecError};
