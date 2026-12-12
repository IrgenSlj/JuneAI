//! Tool declarations as the loop sees them.

use june_llm::ToolSpec;

/// What a tool may do to the world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToolEffect {
    Read,
    Write,
    Send,
    Spend,
    Delete,
}

/// A tool's wire spec and its declared effects.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolDef {
    pub spec: ToolSpec,
    pub effects: Vec<ToolEffect>,
}

impl ToolDef {
    /// True when the tool declares effects and every one is `Read`.
    pub fn read_only(&self) -> bool {
        !self.effects.is_empty()
            && self
                .effects
                .iter()
                .all(|effect| *effect == ToolEffect::Read)
    }
}
