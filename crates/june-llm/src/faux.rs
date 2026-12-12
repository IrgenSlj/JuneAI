//! A scripted provider for engine tests. It returns events in the shape the
//! codecs produce, so the engine cannot tell it from a real provider.

use std::collections::VecDeque;

use crate::assembler::Assembler;
use crate::types::{Event, Failure, Part, Request, StopReason, Usage};

/// One scripted reply.
#[derive(Clone, Debug)]
pub struct Script {
    pub parts: Vec<Part>,
    pub stop: StopReason,
    pub usage: Usage,
    /// End the stream with no terminal marker, as a dropped connection would.
    pub cut: bool,
}

impl Script {
    pub fn text(text: &str) -> Self {
        Self {
            parts: vec![Part::Text(text.to_owned())],
            stop: StopReason::Stop,
            usage: Usage::default(),
            cut: false,
        }
    }
}

pub struct FauxProvider {
    replies: VecDeque<Script>,
    requests: Vec<Request>,
    chunk: usize,
}

impl FauxProvider {
    pub fn new(replies: Vec<Script>) -> Self {
        Self {
            replies: replies.into(),
            requests: Vec::new(),
            chunk: 8,
        }
    }

    /// Delta size in characters; at least 1.
    pub fn with_chunk_size(mut self, chunk: usize) -> Self {
        self.chunk = chunk.max(1);
        self
    }

    /// Every request seen so far, oldest first.
    pub fn requests(&self) -> &[Request] {
        &self.requests
    }

    pub fn respond(&mut self, request: &Request) -> Vec<Event> {
        self.requests.push(request.clone());
        let mut out = Vec::new();
        let mut asm = Assembler::default();
        let Some(script) = self.replies.pop_front() else {
            asm.finish(
                StopReason::Error,
                Some(Failure::Provider("faux: no scripted reply".to_owned())),
                &mut out,
            );
            return out;
        };
        asm.start(&mut out);
        for part in &script.parts {
            match part {
                Part::Text(text) => {
                    let index = asm.open_text(&mut out);
                    for piece in chunks(text, self.chunk) {
                        asm.text_delta(index, &piece, &mut out);
                    }
                    asm.close(index, &mut out);
                }
                Part::Thinking { text, signature } => {
                    let index = asm.open_thinking(&mut out);
                    for piece in chunks(text, self.chunk) {
                        asm.thinking_delta(index, &piece, &mut out);
                    }
                    if let Some(signature) = signature {
                        asm.set_signature(index, signature);
                    }
                    asm.close(index, &mut out);
                }
                Part::RedactedThinking(data) => {
                    let index = asm.open_redacted(data.clone(), &mut out);
                    asm.close(index, &mut out);
                }
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    malformed,
                } => {
                    let index = asm.open_tool(id.clone(), name.clone(), &mut out);
                    let raw = malformed.clone().unwrap_or_else(|| arguments.to_string());
                    for piece in chunks(&raw, self.chunk) {
                        asm.tool_delta(index, &piece, &mut out);
                    }
                    asm.close(index, &mut out);
                }
            }
        }
        asm.add_usage(script.usage, &mut out);
        if script.cut {
            asm.finish(StopReason::Error, Some(Failure::Incomplete), &mut out);
        } else {
            asm.finish(script.stop, None, &mut out);
        }
        out
    }
}

fn chunks(text: &str, size: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(size)
        .map(|piece| piece.iter().collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scripted_reply_has_the_codec_shape() {
        let mut faux = FauxProvider::new(vec![Script {
            parts: vec![
                Part::Text("hello world".into()),
                Part::ToolCall {
                    id: "c1".into(),
                    name: "log".into(),
                    arguments: json!({"ml": 300}),
                    malformed: None,
                },
            ],
            stop: StopReason::Stop,
            usage: Usage {
                input_tokens: Some(5),
                output_tokens: Some(2),
                ..Usage::default()
            },
            cut: false,
        }])
        .with_chunk_size(4);
        let request = Request {
            model: "m".into(),
            ..Request::default()
        };
        let events = faux.respond(&request);
        assert_eq!(events[0], Event::Start);
        assert_eq!(
            events[1],
            Event::Text {
                index: 0,
                delta: "hell".into()
            }
        );
        assert!(events.contains(&Event::ToolCallStart {
            index: 1,
            id: "c1".into(),
            name: "log".into()
        }));
        assert!(events.contains(&Event::ToolCallEnd { index: 1 }));
        let Some(Event::Done(message)) = events.last() else {
            panic!("done last")
        };
        assert_eq!(message.stop, StopReason::ToolUse);
        assert_eq!(message.text(), "hello world");
        assert_eq!(message.usage.input_tokens, Some(5));
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Done(_)))
                .count(),
            1
        );
        assert_eq!(faux.requests(), [request]);
    }

    #[test]
    fn cut_reply_is_incomplete_and_empty_queue_is_an_error() {
        let mut script = Script::text("abc");
        script.cut = true;
        let mut faux = FauxProvider::new(vec![script]);
        let request = Request::default();
        let Some(Event::Done(cut)) = faux.respond(&request).pop() else {
            panic!("done")
        };
        assert_eq!(cut.stop, StopReason::Error);
        assert_eq!(cut.failure, Some(Failure::Incomplete));
        assert_eq!(cut.text(), "abc");
        let Some(Event::Done(empty)) = faux.respond(&request).pop() else {
            panic!("done")
        };
        assert_eq!(
            empty.failure,
            Some(Failure::Provider("faux: no scripted reply".into()))
        );
        assert_eq!(faux.requests().len(), 2);
    }
}
