//! Nodes: Markdown files with front matter.

pub mod frontmatter;

pub use frontmatter::{FrontMatter, NodeError, parse};
