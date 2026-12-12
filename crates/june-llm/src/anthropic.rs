//! Anthropic Messages API.
//!
//! Sends `anthropic-version` 2026-10-21. That version only changes
//! temperature, top_p, top_k, document blocks in assistant messages and
//! citations in user messages, none of which the encoder sends.

use serde_json::{json, Value};

use crate::assembler::Assembler;
use crate::codec::{ordered_object, Decoder, WireRequest};
use crate::sse::SseDecoder;
use crate::types::{Event, Failure, Input, Part, Request, StopReason, Usage};

/// The version header, shared by the encoder and the model catalog.
pub(crate) const VERSION: &str = "2026-10-21";

/// The `max_tokens` sent when a request sets none.
///
/// A ceiling, not a target. On models whose thinking cannot be turned off,
/// thinking counts toward it. The daemon lowers it to a model's listed cap.
pub const DEFAULT_MAX_TOKENS: u32 = 16_000;

pub(crate) fn encode(request: &Request) -> WireRequest {
    let mut pairs = vec![
        ("model", json!(request.model)),
        (
            "max_tokens",
            json!(request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
        ),
    ];
    if let Some(system) = &request.system {
        pairs.push(("system", json!(system)));
    }
    pairs.push(("messages", Value::Array(messages(&request.messages))));
    pairs.push(("stream", json!(true)));
    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        pairs.push(("tools", Value::Array(tools)));
    }
    WireRequest {
        path: "/messages",
        headers: vec![("anthropic-version", VERSION.to_owned())],
        body: ordered_object(pairs),
    }
}

/// A user message being built: tool results, then possibly the user's text.
struct PendingUser {
    blocks: Vec<Value>,
    // Text may join only while the last block is a tool result.
    joinable: bool,
}

/// Never emits an empty text block or an empty content array, and keeps roles
/// alternating by merging neighbours left adjacent after a drop.
fn messages(inputs: &[Input]) -> Vec<Value> {
    let mut out: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut pending: Option<PendingUser> = None;
    let mut push = |role: &'static str, blocks: Vec<Value>| {
        if blocks.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((last, existing)) if *last == role => existing.extend(blocks),
            _ => out.push((role, blocks)),
        }
    };
    for input in inputs {
        match input {
            Input::User(text) => {
                if text.is_empty() {
                    if let Some(user) = pending.as_mut() {
                        user.joinable = false;
                    }
                    continue;
                }
                let block = json!({ "type": "text", "text": text });
                match pending.as_mut().filter(|user| user.joinable) {
                    Some(user) => {
                        user.blocks.push(block);
                        user.joinable = false;
                    }
                    None => {
                        if let Some(user) = pending.take() {
                            push("user", user.blocks);
                        }
                        pending = Some(PendingUser {
                            blocks: vec![block],
                            joinable: false,
                        });
                    }
                }
            }
            Input::ToolResult {
                call_id,
                content,
                is_error,
                ..
            } => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content,
                    "is_error": is_error,
                });
                match pending.as_mut().filter(|user| user.joinable) {
                    Some(user) => user.blocks.push(block),
                    None => {
                        if let Some(user) = pending.take() {
                            push("user", user.blocks);
                        }
                        pending = Some(PendingUser {
                            blocks: vec![block],
                            joinable: true,
                        });
                    }
                }
            }
            Input::Assistant(parts) => {
                if let Some(user) = pending.take() {
                    push("user", user.blocks);
                }
                push("assistant", assistant_blocks(parts));
            }
        }
    }
    if let Some(user) = pending.take() {
        push("user", user.blocks);
    }
    out.into_iter()
        .map(|(role, blocks)| json!({ "role": role, "content": blocks }))
        .collect()
}

/// Unsigned thinking cannot be replayed, so it is dropped.
fn assistant_blocks(parts: &[Part]) -> Vec<Value> {
    parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) if text.is_empty() => None,
            Part::Text(text) => Some(json!({ "type": "text", "text": text })),
            Part::RedactedThinking(data) => {
                Some(json!({ "type": "redacted_thinking", "data": data }))
            }
            Part::Thinking {
                text,
                signature: Some(signature),
            } if !signature.is_empty() => {
                Some(json!({ "type": "thinking", "thinking": text, "signature": signature }))
            }
            Part::Thinking { .. } => None,
            Part::ToolCall {
                id,
                name,
                arguments,
                ..
            } => Some(json!({ "type": "tool_use", "id": id, "name": name, "input": arguments })),
        })
        .collect()
}

pub(crate) struct AnthropicDecoder {
    sse: SseDecoder,
    asm: Assembler,
    // Provider block index to part index; `None` for ignored blocks.
    blocks: Vec<(u64, Option<usize>)>,
    stop: StopReason,
}

impl AnthropicDecoder {
    pub fn new() -> Self {
        Self {
            sse: SseDecoder::new(),
            asm: Assembler::default(),
            blocks: Vec::new(),
            stop: StopReason::Stop,
        }
    }

    fn part_of(&self, block: u64) -> Option<usize> {
        self.blocks
            .iter()
            .find(|(known, _)| *known == block)
            .and_then(|(_, part)| *part)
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
        let Ok(payload) = serde_json::from_str::<Value>(data) else {
            return;
        };
        match payload["type"].as_str() {
            Some("message_start") => {
                self.asm.start(out);
                self.usage(&payload["message"]["usage"], out);
            }
            Some("content_block_start") => self.block_start(&payload, out),
            Some("content_block_delta") => self.block_delta(&payload, out),
            Some("content_block_stop") => {
                if let Some(part) = payload["index"].as_u64().and_then(|b| self.part_of(b)) {
                    self.asm.close(part, out);
                }
            }
            Some("message_delta") => {
                if let Some(reason) = payload["delta"]["stop_reason"].as_str() {
                    self.stop = match reason {
                        "refusal" => StopReason::Refusal,
                        "max_tokens" | "model_context_window_exceeded" => StopReason::Length,
                        "tool_use" => StopReason::ToolUse,
                        // pause_turn only follows server tools, which June
                        // does not send; like end_turn it reads as a stop.
                        _ => StopReason::Stop,
                    };
                }
                self.usage(&payload["usage"], out);
            }
            Some("message_stop") => self.asm.finish(self.stop, None, out),
            Some("error") => {
                let message = payload["error"]["message"]
                    .as_str()
                    .unwrap_or("provider error");
                self.asm.finish(
                    StopReason::Error,
                    Some(Failure::Provider(message.to_owned())),
                    out,
                );
            }
            _ => {}
        }
    }

    fn usage(&mut self, usage: &Value, out: &mut Vec<Event>) {
        let count = |key: &str| usage[key].as_u64();
        self.asm.add_usage(
            Usage {
                input_tokens: count("input_tokens"),
                output_tokens: count("output_tokens"),
                cache_read_tokens: count("cache_read_input_tokens"),
                cache_write_tokens: count("cache_creation_input_tokens"),
            },
            out,
        );
    }

    fn block_start(&mut self, payload: &Value, out: &mut Vec<Event>) {
        let Some(block) = payload["index"].as_u64() else {
            return;
        };
        let content = &payload["content_block"];
        let part = match content["type"].as_str() {
            Some("text") => {
                let index = self.asm.open_text(out);
                self.asm
                    .text_delta(index, content["text"].as_str().unwrap_or_default(), out);
                Some(index)
            }
            Some("thinking") => {
                let index = self.asm.open_thinking(out);
                self.asm.thinking_delta(
                    index,
                    content["thinking"].as_str().unwrap_or_default(),
                    out,
                );
                Some(index)
            }
            Some("redacted_thinking") => Some(
                self.asm
                    .open_redacted(content["data"].as_str().unwrap_or_default().to_owned(), out),
            ),
            Some("tool_use") => Some(self.asm.open_tool(
                content["id"].as_str().unwrap_or_default().to_owned(),
                content["name"].as_str().unwrap_or_default().to_owned(),
                out,
            )),
            _ => None,
        };
        self.blocks.push((block, part));
    }

    fn block_delta(&mut self, payload: &Value, out: &mut Vec<Event>) {
        let delta = &payload["delta"];
        let Some(part) = payload["index"].as_u64().and_then(|b| self.part_of(b)) else {
            return;
        };
        match delta["type"].as_str() {
            Some("text_delta") => {
                self.asm
                    .text_delta(part, delta["text"].as_str().unwrap_or_default(), out)
            }
            Some("thinking_delta") => {
                self.asm
                    .thinking_delta(part, delta["thinking"].as_str().unwrap_or_default(), out)
            }
            Some("signature_delta") => {
                if let Some(signature) = delta["signature"].as_str() {
                    self.asm.set_signature(part, signature);
                }
            }
            Some("input_json_delta") => self.asm.tool_delta(
                part,
                delta["partial_json"].as_str().unwrap_or_default(),
                out,
            ),
            _ => {}
        }
    }
}

impl Decoder for AnthropicDecoder {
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
        self.asm
            .finish(StopReason::Error, Some(Failure::Incomplete), out);
    }

    fn abort(&mut self, out: &mut Vec<Event>) {
        self.asm.finish(StopReason::Aborted, None, out);
    }
}
