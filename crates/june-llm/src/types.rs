//! The stream vocabulary every provider is normalized into, and the request.

use serde_json::Value;
use std::fmt;

/// Wire protocol of a provider route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Protocol {
    OpenAiCompatible,
    Anthropic,
}

/// Token counts as the provider reported them; absent means not reported.
///
/// `input_tokens` includes cached tokens on OpenAI-compatible routes and
/// excludes them on Anthropic, where cache reads and writes are reported
/// separately. A cache write is what Anthropic calls cache creation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    Stop,
    Length,
    ToolUse,
    /// The provider declined; content must not be used as an answer.
    Refusal,
    Error,
    Aborted,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Failure {
    /// The stream ended before its terminal marker.
    Incomplete,
    Provider(String),
    Malformed(String),
    /// The model wrote nothing, asked twice.
    Empty,
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete => formatter.write_str("the provider stream ended before completion"),
            Self::Empty => formatter.write_str("the model gave an empty answer"),
            Self::Provider(message) | Self::Malformed(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for Failure {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Part {
    Text(String),
    Thinking {
        text: String,
        signature: Option<String>,
    },
    /// Opaque redacted reasoning; replayed to Anthropic verbatim.
    RedactedThinking(String),
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
        /// The raw argument text when it was not valid JSON at the end;
        /// `arguments` then holds the best-effort partial parse or `{}`.
        malformed: Option<String>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Message {
    pub parts: Vec<Part>,
    pub stop: StopReason,
    pub usage: Usage,
    pub failure: Option<Failure>,
}

impl Message {
    /// The visible text: all text parts, in order.
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| match part {
                Part::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }
}

/// One stream event. `index` is the part's index in the final `Message.parts`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Event {
    Start,
    Text {
        index: usize,
        delta: String,
    },
    Thinking {
        index: usize,
        delta: String,
    },
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallDelta {
        index: usize,
        delta: String,
        /// `parse_partial` of the arguments so far.
        partial: Option<Value>,
    },
    ToolCallEnd {
        index: usize,
    },
    Usage(Usage),
    /// Always the last event, exactly once.
    Done(Message),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Input {
    User(String),
    Assistant(Vec<Part>),
    ToolResult {
        call_id: String,
        name: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Request {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Input>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: Option<u32>,
    /// Use the provider’s no-thinking setting on a supported route.
    pub disable_thinking: bool,
}

impl Request {
    /// Does this request preserve the earlier provider input as a logical
    /// prefix? Compare only within the same route, account and codec options.
    /// Provider-reported usage remains the evidence of a cache read.
    pub fn extends_prefix(&self, earlier: &Self) -> bool {
        self.model == earlier.model
            && self.system == earlier.system
            && self.tools == earlier.tools
            && self.max_tokens == earlier.max_tokens
            && self.disable_thinking == earlier.disable_thinking
            && self.messages.starts_with(&earlier.messages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_reuse_requires_identical_history_and_stable_configuration() {
        let earlier = Request {
            model: "fixture".into(),
            system: Some("Evidence first".into()),
            messages: vec![Input::User("Morning brief".into())],
            ..Request::default()
        };
        let mut next = earlier.clone();
        next.messages
            .push(Input::Assistant(vec![Part::Text("Ready".into())]));
        assert!(next.extends_prefix(&earlier));
        next.messages[0] = Input::User("Compacted history".into());
        assert!(!next.extends_prefix(&earlier));
        next.messages[0] = earlier.messages[0].clone();
        assert!(next.extends_prefix(&earlier));
        let changes: [fn(&mut Request); 5] = [
            |r| r.model = "different".into(),
            |r| r.system = Some("Evidence last".into()),
            |r| r.max_tokens = Some(64),
            |r| r.disable_thinking = true,
            |r| {
                r.tools.push(ToolSpec {
                    name: "notes.search".into(),
                    description: String::new(),
                    parameters: Value::Null,
                })
            },
        ];
        for change in changes {
            let mut changed = next.clone();
            change(&mut changed);
            assert!(!changed.extends_prefix(&earlier));
        }
    }
}
