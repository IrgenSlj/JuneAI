//! Tool declarations as the loop sees them.

use june_llm::ToolSpec;

use crate::schema::{Schema, SchemaError};

/// What a tool may do to the world.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToolEffect {
    Read,
    Write,
    Send,
    Spend,
    Delete,
}

/// A tool's wire spec, its compiled argument schema and its declared effects.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolDef {
    spec: ToolSpec,
    effects: Vec<ToolEffect>,
    schema: Schema,
}

impl ToolDef {
    /// Compiles `spec.parameters` strictly; a bad schema is an error here,
    /// when the tool is defined.
    pub fn new(spec: ToolSpec, effects: Vec<ToolEffect>) -> Result<ToolDef, SchemaError> {
        let schema = Schema::compile(&spec.parameters)?;
        Ok(ToolDef {
            spec,
            effects,
            schema,
        })
    }

    /// The wire spec sent to the model.
    pub fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    /// The declared effects.
    pub fn effects(&self) -> &[ToolEffect] {
        &self.effects
    }

    /// The compiled argument schema.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// True when the tool declares effects and every one is `Read`.
    pub fn read_only(&self) -> bool {
        !self.effects.is_empty()
            && self
                .effects
                .iter()
                .all(|effect| *effect == ToolEffect::Read)
    }
}
