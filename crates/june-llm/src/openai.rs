//! OpenAI-compatible chat completions (Ollama, Mistral, OpenAI).

use serde_json::{json, Value};

use crate::assembler::Assembler;
use crate::codec::{ordered_object, Decoder, WireRequest};
use crate::sse::SseDecoder;
use crate::types::{Event, Failure, Input, Part, Request, StopReason, Usage};

pub(crate) fn encode(request: &Request) -> WireRequest {
    let mut messages = Vec::new();
    if let Some(system) = &request.system {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for input in &request.messages {
        messages.push(match input {
            Input::User(content) => json!({ "role": "user", "content": content }),
            Input::Assistant(parts) => assistant_message(parts),
            Input::ToolResult {
                call_id, content, ..
            } => json!({ "role": "tool", "tool_call_id": call_id, "content": content }),
        });
    }
    let mut pairs = vec![
        ("model", json!(request.model)),
        ("messages", Value::Array(messages)),
        ("stream", json!(true)),
        ("stream_options", json!({ "include_usage": true })),
    ];
    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                })
            })
            .collect();
        pairs.push(("tools", Value::Array(tools)));
    }
    if let Some(max) = request.max_tokens {
        pairs.push(("max_tokens", json!(max)));
    }
    WireRequest {
        path: "/chat/completions",
        headers: Vec::new(),
        body: ordered_object(pairs),
    }
}

/// Thinking is dropped; the content is null only when a tool call carries the turn.
fn assistant_message(parts: &[Part]) -> Value {
    let mut text = String::new();
    let mut calls = Vec::new();
    for part in parts {
        match part {
            Part::Text(piece) => text.push_str(piece),
            Part::Thinking { .. } | Part::RedactedThinking(_) => {}
            Part::ToolCall {
                id,
                name,
                arguments,
                ..
            } => calls.push(json!({
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": arguments.to_string() },
            })),
        }
    }
    if calls.is_empty() {
        json!({ "role": "assistant", "content": text })
    } else {
        let content = if text.is_empty() {
            Value::Null
        } else {
            Value::String(text)
        };
        json!({ "role": "assistant", "content": content, "tool_calls": calls })
    }
}

pub(crate) struct OpenAiDecoder {
    sse: SseDecoder,
    asm: Assembler,
    text: Option<usize>,
    thinking: Option<usize>,
    // Provider tool-call index, part index and call id, in arrival order.
    tools: Vec<(u64, usize, String)>,
    finish: Option<(StopReason, Option<Failure>)>,
}

impl OpenAiDecoder {
    pub fn new() -> Self {
        Self {
            sse: SseDecoder::new(),
            asm: Assembler::default(),
            text: None,
            thinking: None,
            tools: Vec::new(),
            finish: None,
        }
    }

    fn check_overflow(&mut self, out: &mut Vec<Event>) {
        if self.sse.overflowed() {
            self.asm.finish(
                StopReason::Error,
                Some(Failure::Malformed(
                    "the provider sent an event larger than 8 MiB".to_owned(),
                )),
                out,
            );
        }
    }

    fn data(&mut self, data: &str, out: &mut Vec<Event>) {
        if data == "[DONE]" {
            let (stop, failure) = self.finish.take().unwrap_or((StopReason::Stop, None));
            self.asm.finish(stop, failure, out);
            return;
        }
        let Ok(payload) = serde_json::from_str::<Value>(data) else {
            return;
        };
        if let Some(error) = payload.get("error").filter(|error| !error.is_null()) {
            let message = error["message"]
                .as_str()
                .or_else(|| error.as_str())
                .unwrap_or("provider error");
            self.asm.finish(
                StopReason::Error,
                Some(Failure::Provider(message.to_owned())),
                out,
            );
            return;
        }
        self.asm.start(out);
        let choice = &payload["choices"][0];
        let delta = &choice["delta"];
        if let Some(text) = delta["reasoning_content"]
            .as_str()
            .or_else(|| delta["reasoning"].as_str())
        {
            self.thinking_delta(text, out);
        }
        if let Some(text) = delta["content"].as_str() {
            self.text_delta(text, out);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            for (position, call) in calls.iter().enumerate() {
                self.tool_call(position as u64, call, out);
            }
        }
        if let Some(reason) = choice["finish_reason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
        {
            self.finish = Some(match reason {
                "length" => (StopReason::Length, None),
                "tool_calls" | "function_call" => (StopReason::ToolUse, None),
                "content_filter" => (
                    StopReason::Error,
                    Some(Failure::Provider("content filtered".to_owned())),
                ),
                _ => (StopReason::Stop, None),
            });
        }
        if let Some(usage) = payload["usage"].as_object() {
            let count = |value: Option<&Value>| value.and_then(Value::as_u64);
            self.asm.add_usage(
                Usage {
                    input_tokens: count(usage.get("prompt_tokens")),
                    output_tokens: count(usage.get("completion_tokens")),
                    cache_read_tokens: count(
                        usage
                            .get("prompt_tokens_details")
                            .and_then(|details| details.get("cached_tokens")),
                    ),
                    cache_write_tokens: None,
                },
                out,
            );
        }
    }

    fn close_prose(&mut self, out: &mut Vec<Event>) {
        for index in [self.text.take(), self.thinking.take()]
            .into_iter()
            .flatten()
        {
            self.asm.close(index, out);
        }
    }

    fn text_delta(&mut self, delta: &str, out: &mut Vec<Event>) {
        if delta.is_empty() {
            return;
        }
        let index = match self.text {
            Some(index) => index,
            None => {
                if let Some(thinking) = self.thinking.take() {
                    self.asm.close(thinking, out);
                }
                let index = self.asm.open_text(out);
                self.text = Some(index);
                index
            }
        };
        self.asm.text_delta(index, delta, out);
    }

    fn thinking_delta(&mut self, delta: &str, out: &mut Vec<Event>) {
        if delta.is_empty() {
            return;
        }
        let index = match self.thinking {
            Some(index) => index,
            None => {
                if let Some(text) = self.text.take() {
                    self.asm.close(text, out);
                }
                let index = self.asm.open_thinking(out);
                self.thinking = Some(index);
                index
            }
        };
        self.asm.thinking_delta(index, delta, out);
    }

    fn tool_call(&mut self, position: u64, call: &Value, out: &mut Vec<Event>) {
        let key = call["index"].as_u64().unwrap_or(position);
        let id = call["id"].as_str().unwrap_or_default();
        let function = &call["function"];
        let name = function["name"].as_str().unwrap_or_default();
        // A different nonempty id is a new call, even if the provider repeats
        // or omits `index` for parallel calls.
        let slot = self.tools.iter().rposition(|(known, _, known_id)| {
            *known == key && (id.is_empty() || known_id.is_empty() || known_id == id)
        });
        let index = match slot {
            Some(slot) => {
                let index = self.tools[slot].1;
                self.asm.fill_tool(index, id, name);
                if self.tools[slot].2.is_empty() {
                    self.tools[slot].2 = id.to_owned();
                }
                index
            }
            None => {
                self.close_prose(out);
                let call_id = if id.is_empty() {
                    format!("call_{}", self.tools.len())
                } else {
                    id.to_owned()
                };
                let index = self.asm.open_tool(call_id, name.to_owned(), out);
                self.tools.push((key, index, id.to_owned()));
                index
            }
        };
        match &function["arguments"] {
            Value::String(fragment) => self.asm.tool_delta(index, fragment, out),
            Value::Object(_) | Value::Array(_) => {
                self.asm
                    .tool_delta(index, &function["arguments"].to_string(), out)
            }
            _ => {}
        }
    }
}

impl Decoder for OpenAiDecoder {
    fn push(&mut self, bytes: &[u8], out: &mut Vec<Event>) {
        if self.asm.is_done() {
            return;
        }
        for data in self.sse.push(bytes) {
            if self.asm.is_done() {
                return;
            }
            self.data(&data, out);
        }
        self.check_overflow(out);
    }

    fn finish(&mut self, out: &mut Vec<Event>) {
        if self.asm.is_done() {
            return;
        }
        for data in self.sse.finish() {
            if self.asm.is_done() {
                return;
            }
            self.data(&data, out);
        }
        self.check_overflow(out);
        if self.asm.is_done() {
            return;
        }
        match self.finish.take() {
            Some((stop, failure)) => self.asm.finish(stop, failure, out),
            None => self
                .asm
                .finish(StopReason::Error, Some(Failure::Incomplete), out),
        }
    }

    fn abort(&mut self, out: &mut Vec<Event>) {
        self.asm.finish(StopReason::Aborted, None, out);
    }
}
