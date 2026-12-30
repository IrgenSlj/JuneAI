//! Identifies a compiled system prompt and its ordered wire tool definitions.

use june_agent::Config;
use june_core::{canonical_json, sha256_hex};
use serde_json::{Value, json};

/// Digest of the stable parts a run advertises to the model.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PromptId(String);

impl PromptId {
    /// Hashes the system text and ordered tool specs. Model, grants and
    /// budgets are run metadata. Cache eligibility belongs to each codec.
    pub fn from_config(config: &Config) -> Self {
        let tools: Vec<Value> = config
            .tools
            .iter()
            .map(|tool| {
                let spec = tool.spec();
                json!({
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                })
            })
            .collect();
        let prompt = json!({
            "version": 1,
            "system": config.system,
            "tools": tools,
        });
        Self(sha256_hex(&canonical_json(&prompt)))
    }

    /// The lower-case hexadecimal digest for recording with the run.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Reads back a digest recorded with [`as_str`](Self::as_str).
    pub fn parse(digest: &str) -> Option<Self> {
        let hex = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
        (digest.len() == 64 && digest.bytes().all(hex)).then(|| Self(digest.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use june_agent::{ToolDef, ToolEffect};
    use june_llm::ToolSpec;

    fn tool(name: &str, description: &str) -> ToolDef {
        ToolDef::new(
            ToolSpec {
                name: name.into(),
                description: description.into(),
                parameters: json!({"type": "object", "additionalProperties": false}),
            },
            vec![ToolEffect::Read],
        )
        .unwrap()
    }

    #[test]
    fn hashes_prompt_and_tool_order_independently_of_run_limits() {
        let mut config = Config {
            model: "fixture-local".into(),
            system: Some("Build a brief from calendar evidence.".into()),
            tools: vec![
                tool("calendar", "Read calendar"),
                tool("clock", "Read clock"),
            ],
            max_tokens: Some(200),
            disable_thinking: false,
            turn_limit: Some(2),
            context: None,
            earlier: None,
        };
        let original = PromptId::from_config(&config);
        assert_eq!(PromptId::parse(original.as_str()), Some(original.clone()));
        let upper = original.as_str().to_uppercase();
        assert_eq!(PromptId::parse(&upper), None);
        assert_eq!(PromptId::parse(&original.as_str()[1..]), None);
        config.model = "fixture-other".into();
        config.turn_limit = Some(3);
        config.max_tokens = Some(250);
        assert_eq!(PromptId::from_config(&config), original);

        config.tools.reverse();
        assert_ne!(PromptId::from_config(&config), original);
        config.tools.reverse();
        config.tools[0] = tool("calendar", "Read the current calendar");
        assert_ne!(PromptId::from_config(&config), original);
        config.tools[0] = tool("calendar", "Read calendar");
        config.system = Some("Summarise the calendar evidence.".into());
        assert_ne!(PromptId::from_config(&config), original);
    }
}
