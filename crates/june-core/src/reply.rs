use serde_json::Value;
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderProtocol {
    OpenAiCompatible,
    Anthropic,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReplyError {
    Incomplete,
    Provider(String),
}

impl fmt::Display for ReplyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete => formatter.write_str("the provider stream ended before completion"),
            Self::Provider(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ReplyError {}

/// A provider-confirmed response eligible for persistence.
#[derive(Debug, Eq, PartialEq)]
pub struct CompletedReply {
    text: String,
    finish_reason: Option<String>,
    usage: Usage,
}

impl CompletedReply {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }

    pub fn usage(&self) -> Usage {
        self.usage
    }
}

/// Normalizes provider SSE data after transport framing. Only a settled provider
/// response can become a `CompletedReply`. On transport failure, drop the stream.
pub struct ReplyStream {
    protocol: ProviderProtocol,
    text: String,
    finish_reason: Option<String>,
    usage: Usage,
    stopped: bool,
    failure: Option<String>,
}

impl ReplyStream {
    pub fn new(protocol: ProviderProtocol) -> Self {
        Self {
            protocol,
            text: String::new(),
            finish_reason: None,
            usage: Usage::default(),
            stopped: false,
            failure: None,
        }
    }

    /// Returns only the new visible text, for display while a reply is arriving.
    pub fn push_data(&mut self, data: &str) -> Result<Option<&str>, ReplyError> {
        if let Some(message) = &self.failure {
            return Err(ReplyError::Provider(message.clone()));
        }
        if self.stopped {
            return Ok(None);
        }
        if self.protocol == ProviderProtocol::OpenAiCompatible && data == "[DONE]" {
            self.stopped = true;
            return Ok(None);
        }

        let Ok(payload) = serde_json::from_str::<Value>(data) else {
            return Ok(None);
        };
        let provider_error = match self.protocol {
            ProviderProtocol::OpenAiCompatible => payload.get("error").is_some(),
            ProviderProtocol::Anthropic => payload["type"] == "error",
        };
        if provider_error {
            let message = payload["error"]["message"]
                .as_str()
                .unwrap_or("provider error")
                .to_owned();
            self.failure = Some(message.clone());
            return Err(ReplyError::Provider(message));
        }

        let text = match self.protocol {
            ProviderProtocol::OpenAiCompatible => self.openai(&payload),
            ProviderProtocol::Anthropic => self.anthropic(&payload),
        };
        Ok(text.filter(|text| !text.is_empty()).map(|text| {
            let start = self.text.len();
            self.text.push_str(text);
            &self.text[start..]
        }))
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Tokens reported so far, for the `usage` frame while the stream runs.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// The provider's failure message after `push_data` returned an error.
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// Called after a terminal event or a clean transport EOF.
    pub fn finish(self) -> Result<CompletedReply, ReplyError> {
        if let Some(message) = self.failure {
            return Err(ReplyError::Provider(message));
        }
        let complete = self.stopped
            || (self.protocol == ProviderProtocol::OpenAiCompatible
                && self.finish_reason.is_some());
        if !complete {
            return Err(ReplyError::Incomplete);
        }
        Ok(CompletedReply {
            text: self.text,
            finish_reason: self.finish_reason,
            usage: self.usage,
        })
    }

    fn openai<'a>(&mut self, payload: &'a Value) -> Option<&'a str> {
        let choice = &payload["choices"][0];
        if let Some(reason) = choice["finish_reason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
        {
            self.finish_reason = Some(reason.to_owned());
        }
        update_token_count(
            &mut self.usage.input_tokens,
            &payload["usage"]["prompt_tokens"],
        );
        update_token_count(
            &mut self.usage.output_tokens,
            &payload["usage"]["completion_tokens"],
        );
        choice["delta"]["content"].as_str()
    }

    fn anthropic<'a>(&mut self, payload: &'a Value) -> Option<&'a str> {
        match payload["type"].as_str() {
            Some("message_start") => update_token_count(
                &mut self.usage.input_tokens,
                &payload["message"]["usage"]["input_tokens"],
            ),
            Some("content_block_delta") if payload["delta"]["type"] == "text_delta" => {
                return payload["delta"]["text"].as_str();
            }
            Some("message_delta") => {
                if let Some(reason) = payload["delta"]["stop_reason"].as_str() {
                    self.finish_reason = Some(reason.to_owned());
                }
                update_token_count(
                    &mut self.usage.output_tokens,
                    &payload["usage"]["output_tokens"],
                );
            }
            Some("message_stop") => self.stopped = true,
            _ => {}
        }
        None
    }
}

fn update_token_count(count: &mut Option<u64>, value: &Value) {
    if let Some(value) = value.as_u64() {
        *count = Some(value);
    }
}
