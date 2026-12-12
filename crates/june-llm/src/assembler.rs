//! The builder every codec feeds. It owns part indexes, emits the events and
//! builds the final message, so all providers end in the same shape.

use serde_json::{json, Value};

use crate::partial_json::parse_partial;
use crate::types::{Event, Failure, Message, Part, StopReason, Usage};

/// Tool-argument text beyond this ends the stream as malformed.
pub(crate) const MAX_TOOL_ARGUMENT_BYTES: usize = 4 * 1024 * 1024;
/// Streamed partial parses are shown only while arguments stay this small,
/// so a long call does not cost quadratic work.
const PARTIAL_PARSE_LIMIT: usize = 64 * 1024;

enum Kind {
    Text(String),
    Redacted(String),
    Thinking {
        text: String,
        signature: Option<String>,
    },
    Tool {
        id: String,
        name: String,
        args: String,
    },
}

struct Slot {
    kind: Kind,
    closed: bool,
}

#[derive(Default)]
pub(crate) struct Assembler {
    slots: Vec<Slot>,
    usage: Usage,
    started: bool,
    done: bool,
}

impl Assembler {
    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn start(&mut self, out: &mut Vec<Event>) {
        if !self.started && !self.done {
            self.started = true;
            out.push(Event::Start);
        }
    }

    fn open(&mut self, kind: Kind, out: &mut Vec<Event>) -> usize {
        if self.done {
            return usize::MAX;
        }
        self.start(out);
        self.slots.push(Slot {
            kind,
            closed: false,
        });
        self.slots.len() - 1
    }

    pub fn open_text(&mut self, out: &mut Vec<Event>) -> usize {
        self.open(Kind::Text(String::new()), out)
    }

    pub fn open_thinking(&mut self, out: &mut Vec<Event>) -> usize {
        self.open(
            Kind::Thinking {
                text: String::new(),
                signature: None,
            },
            out,
        )
    }

    /// An opaque block: it takes a part index but streams no events.
    pub fn open_redacted(&mut self, data: String, out: &mut Vec<Event>) -> usize {
        self.open(Kind::Redacted(data), out)
    }

    pub fn open_tool(&mut self, id: String, name: String, out: &mut Vec<Event>) -> usize {
        let index = self.open(
            Kind::Tool {
                id: id.clone(),
                name: name.clone(),
                args: String::new(),
            },
            out,
        );
        if !self.done {
            out.push(Event::ToolCallStart { index, id, name });
        }
        index
    }

    fn open_slot(&mut self, index: usize) -> Option<&mut Kind> {
        if self.done {
            return None;
        }
        self.slots
            .get_mut(index)
            .filter(|slot| !slot.closed)
            .map(|slot| &mut slot.kind)
    }

    pub fn text_delta(&mut self, index: usize, delta: &str, out: &mut Vec<Event>) {
        if delta.is_empty() {
            return;
        }
        if let Some(Kind::Text(text)) = self.open_slot(index) {
            text.push_str(delta);
            out.push(Event::Text {
                index,
                delta: delta.to_owned(),
            });
        }
    }

    pub fn thinking_delta(&mut self, index: usize, delta: &str, out: &mut Vec<Event>) {
        if delta.is_empty() {
            return;
        }
        if let Some(Kind::Thinking { text, .. }) = self.open_slot(index) {
            text.push_str(delta);
            out.push(Event::Thinking {
                index,
                delta: delta.to_owned(),
            });
        }
    }

    pub fn set_signature(&mut self, index: usize, value: &str) {
        if let Some(Kind::Thinking { signature, .. }) = self.open_slot(index) {
            *signature = Some(value.to_owned()).filter(|value| !value.is_empty());
        }
    }

    pub fn tool_delta(&mut self, index: usize, delta: &str, out: &mut Vec<Event>) {
        if delta.is_empty() {
            return;
        }
        let too_big = matches!(
            self.open_slot(index),
            Some(Kind::Tool { args, .. }) if args.len() + delta.len() > MAX_TOOL_ARGUMENT_BYTES
        );
        if too_big {
            self.finish(
                StopReason::Error,
                Some(Failure::Malformed(
                    "tool arguments exceed the 4 MiB limit".to_owned(),
                )),
                out,
            );
            return;
        }
        if let Some(Kind::Tool { args, .. }) = self.open_slot(index) {
            args.push_str(delta);
            let partial = if args.len() < PARTIAL_PARSE_LIMIT {
                parse_partial(args)
            } else {
                None
            };
            out.push(Event::ToolCallDelta {
                index,
                delta: delta.to_owned(),
                partial,
            });
        }
    }

    /// Fills an id or name that arrived after the call opened.
    pub fn fill_tool(&mut self, index: usize, new_id: &str, new_name: &str) {
        if let Some(Kind::Tool { id, name, .. }) = self.open_slot(index) {
            if id.is_empty() {
                *id = new_id.to_owned();
            }
            if name.is_empty() {
                *name = new_name.to_owned();
            }
        }
    }

    pub fn close(&mut self, index: usize, out: &mut Vec<Event>) {
        if self.done {
            return;
        }
        if let Some(slot) = self.slots.get_mut(index) {
            if !slot.closed {
                slot.closed = true;
                if matches!(slot.kind, Kind::Tool { .. }) {
                    out.push(Event::ToolCallEnd { index });
                }
            }
        }
    }

    fn close_all(&mut self, out: &mut Vec<Event>) {
        for index in 0..self.slots.len() {
            self.close(index, out);
        }
    }

    /// Merges the fields the provider reported; emits only on a change.
    pub fn add_usage(&mut self, patch: Usage, out: &mut Vec<Event>) {
        if self.done {
            return;
        }
        let before = self.usage;
        let merge = |current: &mut Option<u64>, new: Option<u64>| {
            if new.is_some() {
                *current = new;
            }
        };
        merge(&mut self.usage.input_tokens, patch.input_tokens);
        merge(&mut self.usage.output_tokens, patch.output_tokens);
        merge(&mut self.usage.cache_read_tokens, patch.cache_read_tokens);
        merge(&mut self.usage.cache_write_tokens, patch.cache_write_tokens);
        if self.usage != before {
            out.push(Event::Usage(self.usage));
        }
    }

    /// Ends the stream. Only the first call emits `Done`.
    pub fn finish(&mut self, stop: StopReason, failure: Option<Failure>, out: &mut Vec<Event>) {
        if self.done {
            return;
        }
        self.start(out);
        self.close_all(out);
        self.done = true;
        let parts: Vec<Part> = self.slots.drain(..).map(|slot| build(slot.kind)).collect();
        let has_tool = parts
            .iter()
            .any(|part| matches!(part, Part::ToolCall { .. }));
        let stop = if failure.is_some() {
            StopReason::Error
        } else if stop == StopReason::Stop && has_tool {
            StopReason::ToolUse
        } else {
            stop
        };
        out.push(Event::Done(Message {
            parts,
            stop,
            usage: self.usage,
            failure,
        }));
    }
}

fn build(kind: Kind) -> Part {
    match kind {
        Kind::Text(text) => Part::Text(text),
        Kind::Thinking { text, signature } => Part::Thinking {
            text,
            signature: signature.filter(|value| !value.is_empty()),
        },
        Kind::Redacted(data) => Part::RedactedThinking(data),
        Kind::Tool { id, name, args } => {
            let (arguments, malformed) = if args.trim().is_empty() {
                (json!({}), None)
            } else {
                match serde_json::from_str::<Value>(&args) {
                    Ok(value) => (value, None),
                    Err(_) => (
                        parse_partial(&args).unwrap_or_else(|| json!({})),
                        Some(args),
                    ),
                }
            };
            Part::ToolCall {
                id,
                name,
                arguments,
                malformed,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn done_is_once_and_last() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_text(&mut out);
        asm.text_delta(index, "hi", &mut out);
        asm.finish(StopReason::Stop, None, &mut out);
        asm.finish(StopReason::Error, None, &mut out);
        asm.text_delta(index, "late", &mut out);
        assert_eq!(out.len(), 3);
        let Event::Done(message) = &out[2] else {
            panic!("last is Done")
        };
        assert_eq!(message.text(), "hi");
        assert_eq!(message.stop, StopReason::Stop);
    }

    #[test]
    fn plain_stop_with_a_tool_call_reports_tool_use() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_tool("c1".into(), "f".into(), &mut out);
        asm.tool_delta(index, "{\"a\":", &mut out);
        asm.tool_delta(index, "1}", &mut out);
        asm.finish(StopReason::Stop, None, &mut out);
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        assert_eq!(message.stop, StopReason::ToolUse);
        assert_eq!(
            message.parts,
            [Part::ToolCall {
                id: "c1".into(),
                name: "f".into(),
                arguments: json!({"a": 1}),
                malformed: None
            }]
        );
        assert!(out.contains(&Event::ToolCallEnd { index: 0 }));
    }

    #[test]
    fn malformed_arguments_keep_the_raw_text_and_a_partial_parse() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_tool("c1".into(), "f".into(), &mut out);
        asm.tool_delta(index, "{\"a\":1,\"b\":", &mut out);
        asm.finish(StopReason::Stop, None, &mut out);
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        assert_eq!(
            message.parts,
            [Part::ToolCall {
                id: "c1".into(),
                name: "f".into(),
                arguments: json!({"a": 1}),
                malformed: Some("{\"a\":1,\"b\":".into())
            }]
        );
    }

    #[test]
    fn failure_forces_error_and_keeps_parts() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_text(&mut out);
        asm.text_delta(index, "partial", &mut out);
        asm.finish(StopReason::Stop, Some(Failure::Incomplete), &mut out);
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        assert_eq!(message.stop, StopReason::Error);
        assert_eq!(message.text(), "partial");
    }

    #[test]
    fn oversized_tool_arguments_end_the_stream_as_malformed() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_tool("c1".into(), "f".into(), &mut out);
        let chunk = "a".repeat(1024 * 1024);
        for _ in 0..5 {
            asm.tool_delta(index, &chunk, &mut out);
        }
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        assert_eq!(message.stop, StopReason::Error);
        assert!(matches!(message.failure, Some(Failure::Malformed(_))));
        assert_eq!(
            out.iter()
                .filter(|event| matches!(event, Event::Done(_)))
                .count(),
            1
        );
    }

    #[test]
    fn large_arguments_skip_the_partial_parse_but_still_parse_strictly() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_tool("c1".into(), "f".into(), &mut out);
        asm.tool_delta(index, "{\"a\":\"", &mut out);
        asm.tool_delta(index, &"x".repeat(70 * 1024), &mut out);
        asm.tool_delta(index, "\"}", &mut out);
        let partials: Vec<bool> = out
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallDelta { partial, .. } => Some(partial.is_some()),
                _ => None,
            })
            .collect();
        assert_eq!(partials, [true, false, false]);
        asm.finish(StopReason::Stop, None, &mut out);
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        let Part::ToolCall {
            arguments,
            malformed,
            ..
        } = &message.parts[0]
        else {
            panic!("tool call")
        };
        assert_eq!(arguments["a"].as_str().map(str::len), Some(70 * 1024));
        assert_eq!(*malformed, None);
    }

    #[test]
    fn empty_signature_is_none() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let index = asm.open_thinking(&mut out);
        asm.thinking_delta(index, "t", &mut out);
        asm.set_signature(index, "");
        asm.finish(StopReason::Stop, None, &mut out);
        let Some(Event::Done(message)) = out.last() else {
            panic!("done")
        };
        assert_eq!(
            message.parts,
            [Part::Thinking {
                text: "t".into(),
                signature: None
            }]
        );
    }

    #[test]
    fn usage_emits_only_on_change() {
        let mut asm = Assembler::default();
        let mut out = Vec::new();
        let usage = Usage {
            input_tokens: Some(3),
            ..Usage::default()
        };
        asm.add_usage(usage, &mut out);
        asm.add_usage(usage, &mut out);
        assert_eq!(out, [Event::Usage(usage)]);
    }
}
