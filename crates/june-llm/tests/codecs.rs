//! Fixture-driven codec tests: whole, byte-at-a-time and random chunking.

use june_llm::{decoder, Event, Failure, Message, Part, Protocol, StopReason, Usage};
use serde_json::json;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/../../tests/fixtures/llm/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

fn run(protocol: Protocol, bytes: &[u8], sizes: &mut dyn FnMut() -> usize) -> Vec<Event> {
    let mut decoder = decoder(protocol);
    let mut events = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let end = (at + sizes().max(1)).min(bytes.len());
        decoder.push(&bytes[at..end], &mut events);
        at = end;
    }
    decoder.finish(&mut events);
    events
}

fn whole(protocol: Protocol, name: &str) -> Vec<Event> {
    let bytes = fixture(name);
    let length = bytes.len();
    run(protocol, &bytes, &mut || length)
}

fn done(events: &[Event]) -> Message {
    let dones: Vec<&Message> = events
        .iter()
        .filter_map(|event| match event {
            Event::Done(message) => Some(message),
            _ => None,
        })
        .collect();
    assert_eq!(dones.len(), 1, "Done exactly once");
    assert!(
        matches!(events.last(), Some(Event::Done(_))),
        "Done is last"
    );
    dones[0].clone()
}

/// Merges adjacent deltas of the same part, so chunking cannot show.
fn coalesce(events: Vec<Event>) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    for event in events {
        match (out.last_mut(), &event) {
            (
                Some(Event::Text { index: a, delta: d }),
                Event::Text {
                    index: b,
                    delta: more,
                },
            ) if a == b => d.push_str(more),
            (
                Some(Event::Thinking { index: a, delta: d }),
                Event::Thinking {
                    index: b,
                    delta: more,
                },
            ) if a == b => d.push_str(more),
            (
                Some(Event::ToolCallDelta {
                    index: a,
                    delta: d,
                    partial: p,
                }),
                Event::ToolCallDelta {
                    index: b,
                    delta: more,
                    partial: next,
                },
            ) if a == b => {
                d.push_str(more);
                *p = next.clone();
            }
            _ => out.push(event),
        }
    }
    out
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn assert_chunk_invariant(protocol: Protocol, name: &str) {
    let bytes = fixture(name);
    let expected = coalesce(whole(protocol, name));
    let one = coalesce(run(protocol, &bytes, &mut || 1));
    assert_eq!(one, expected, "{name}: byte at a time");
    for seed in [3u64, 99, 2024, 777_777] {
        let mut rng = Xorshift(seed);
        let random = coalesce(run(protocol, &bytes, &mut || {
            1 + (rng.next() % 40) as usize
        }));
        assert_eq!(random, expected, "{name}: seed {seed}");
    }
}

const ALL: [(Protocol, &str); 9] = [
    (Protocol::OpenAiCompatible, "openai-text.sse"),
    (Protocol::OpenAiCompatible, "openai-tool-call.sse"),
    (Protocol::OpenAiCompatible, "openai-pair.sse"),
    (Protocol::OpenAiCompatible, "openai-cut.sse"),
    (Protocol::Anthropic, "anthropic-text.sse"),
    (Protocol::Anthropic, "anthropic-thinking-tool.sse"),
    (Protocol::Anthropic, "anthropic-pair.sse"),
    (Protocol::Anthropic, "anthropic-error.sse"),
    (Protocol::Anthropic, "anthropic-cut.sse"),
];

#[test]
fn chunking_does_not_change_the_events() {
    for (protocol, name) in ALL {
        assert_chunk_invariant(protocol, name);
    }
}

#[test]
fn done_is_once_and_last_in_every_fixture() {
    for (protocol, name) in ALL {
        done(&whole(protocol, name));
    }
}

#[test]
fn openai_text_fixture() {
    let message = done(&whole(Protocol::OpenAiCompatible, "openai-text.sse"));
    assert_eq!(
        message.parts,
        [Part::Text("Hello there, nice to meet you!".into())]
    );
    assert_eq!(message.stop, StopReason::Stop);
    assert_eq!(message.failure, None);
    assert_eq!(
        message.usage,
        Usage {
            input_tokens: Some(14),
            output_tokens: Some(9),
            cache_read_tokens: Some(0),
            cache_write_tokens: None,
        }
    );
}

#[test]
fn openai_tool_call_fixture() {
    let events = whole(Protocol::OpenAiCompatible, "openai-tool-call.sse");
    assert!(events.contains(&Event::ToolCallStart {
        index: 0,
        id: "call_hnweihb7".into(),
        name: "log_water".into()
    }));
    assert!(events.contains(&Event::ToolCallDelta {
        index: 0,
        delta: "{\"ml\":300}".into(),
        partial: Some(json!({"ml": 300}))
    }));
    assert!(events.contains(&Event::ToolCallEnd { index: 0 }));
    let message = done(&events);
    assert_eq!(
        message.parts,
        [Part::ToolCall {
            id: "call_hnweihb7".into(),
            name: "log_water".into(),
            arguments: json!({"ml": 300}),
            malformed: None,
        }]
    );
    assert_eq!(message.stop, StopReason::ToolUse);
    assert_eq!(message.usage.input_tokens, Some(294));
    assert_eq!(message.usage.output_tokens, Some(24));
}

#[test]
fn anthropic_text_fixture() {
    let message = done(&whole(Protocol::Anthropic, "anthropic-text.sse"));
    assert_eq!(
        message.parts,
        [Part::Text(
            "Hello, nice to meet you \u{e9}\u{1f600}!".into()
        )]
    );
    assert_eq!(message.stop, StopReason::Stop);
    assert_eq!(
        message.usage,
        Usage {
            input_tokens: Some(12),
            output_tokens: Some(9),
            cache_read_tokens: Some(4),
            cache_write_tokens: Some(2),
        }
    );
}

#[test]
fn anthropic_thinking_and_split_tool_input() {
    let events = whole(Protocol::Anthropic, "anthropic-thinking-tool.sse");
    // The partial argument value grows as the JSON streams in.
    let partials: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallDelta { partial, .. } => Some(partial.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        partials,
        [
            Some(json!({})),
            Some(json!({"ml": 3})),
            Some(json!({"ml": 300}))
        ]
    );
    let message = done(&events);
    assert_eq!(
        message.parts,
        [
            Part::Thinking {
                text: "The user drank 300 ml. I should log it.".into(),
                signature: Some("sig-abc123".into()),
            },
            Part::RedactedThinking("opaque".into()),
            Part::ToolCall {
                id: "toolu_01".into(),
                name: "log_water".into(),
                arguments: json!({"ml": 300}),
                malformed: None,
            },
        ]
    );
    assert_eq!(message.stop, StopReason::ToolUse);
    assert_eq!(message.usage.input_tokens, Some(30));
    assert_eq!(message.usage.output_tokens, Some(41));
}

#[test]
fn anthropic_error_event_ends_in_error_once() {
    let message = done(&whole(Protocol::Anthropic, "anthropic-error.sse"));
    assert_eq!(message.stop, StopReason::Error);
    assert_eq!(
        message.failure,
        Some(Failure::Provider("Overloaded".into()))
    );
    assert_eq!(message.text(), "Partial");
}

#[test]
fn cut_streams_are_incomplete_never_a_stop() {
    for (protocol, name, text) in [
        (Protocol::OpenAiCompatible, "openai-cut.sse", "Cut off"),
        (Protocol::Anthropic, "anthropic-cut.sse", "Cut off"),
    ] {
        let message = done(&whole(protocol, name));
        assert_eq!(message.stop, StopReason::Error, "{name}");
        assert_eq!(message.failure, Some(Failure::Incomplete), "{name}");
        assert_eq!(message.text(), text, "{name}");
    }
}

#[test]
fn the_same_reply_normalizes_to_equal_messages() {
    let openai = done(&whole(Protocol::OpenAiCompatible, "openai-pair.sse"));
    let anthropic = done(&whole(Protocol::Anthropic, "anthropic-pair.sse"));
    assert_eq!(openai, anthropic);
    assert_eq!(openai.stop, StopReason::ToolUse);
    assert_eq!(openai.text(), "Logging that now.");
}

#[test]
fn abort_ends_in_aborted_with_the_parts_so_far_and_input_after_is_ignored() {
    for (protocol, name) in [
        (Protocol::OpenAiCompatible, "openai-cut.sse"),
        (Protocol::Anthropic, "anthropic-cut.sse"),
    ] {
        let mut decoder = decoder(protocol);
        let mut events = Vec::new();
        decoder.push(&fixture(name), &mut events);
        decoder.abort(&mut events);
        decoder.finish(&mut events);
        decoder.abort(&mut events);
        decoder.push(b"data: {\"type\":\"message_stop\"}\n\n", &mut events);
        let message = done(&events);
        assert_eq!(message.stop, StopReason::Aborted, "{name}");
        assert_eq!(message.failure, None);
        assert_eq!(message.text(), "Cut off");
    }
}

fn feed(protocol: Protocol, input: &str, eof: bool) -> Vec<Event> {
    let mut decoder = decoder(protocol);
    let mut events = Vec::new();
    decoder.push(input.as_bytes(), &mut events);
    if eof {
        decoder.finish(&mut events);
    }
    events
}

#[test]
fn openai_finish_reason_then_eof_is_complete_without_a_sentinel() {
    let events = feed(
        Protocol::OpenAiCompatible,
        "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
        true,
    );
    let message = done(&events);
    assert_eq!((message.stop, message.failure), (StopReason::Stop, None));
}

#[test]
fn openai_eof_without_finish_reason_is_incomplete() {
    let events = feed(
        Protocol::OpenAiCompatible,
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
        true,
    );
    let message = done(&events);
    assert_eq!(message.failure, Some(Failure::Incomplete));
    assert_eq!(message.text(), "partial");
}

#[test]
fn openai_finish_reasons_and_errors() {
    let cases = [
        ("length", StopReason::Length, None),
        ("tool_calls", StopReason::ToolUse, None),
        ("function_call", StopReason::ToolUse, None),
        ("something_new", StopReason::Stop, None),
        (
            "content_filter",
            StopReason::Error,
            Some(Failure::Provider("content filtered".into())),
        ),
    ];
    for (reason, stop, failure) in cases {
        let input = format!(
            "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
        );
        let message = done(&feed(Protocol::OpenAiCompatible, &input, false));
        assert_eq!((message.stop, message.failure), (stop, failure), "{reason}");
    }
    let message = done(&feed(
        Protocol::OpenAiCompatible,
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\ndata: {\"error\":{\"message\":\"fixture failure\"}}\n\ndata: [DONE]\n\n",
        false,
    ));
    assert_eq!(
        message.failure,
        Some(Failure::Provider("fixture failure".into()))
    );
    assert_eq!(message.text(), "partial");
    let message = done(&feed(
        Protocol::OpenAiCompatible,
        "data: {\"error\":{}}\n\n",
        false,
    ));
    assert_eq!(
        message.failure,
        Some(Failure::Provider("provider error".into()))
    );
}

#[test]
fn openai_reasoning_and_unparseable_lines_and_missing_index() {
    let input = concat!(
        "data: not json\n\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning\":\"m\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}},{\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let message = done(&feed(Protocol::OpenAiCompatible, input, false));
    assert_eq!(
        message.parts,
        [
            Part::Thinking {
                text: "hmm".into(),
                signature: None
            },
            Part::Text("ok".into()),
            Part::ToolCall {
                id: "a".into(),
                name: "f".into(),
                arguments: json!({"x": 1}),
                malformed: None
            },
            Part::ToolCall {
                id: "b".into(),
                name: "g".into(),
                arguments: json!({}),
                malformed: None
            },
        ]
    );
    // A plain stop with tool calls reads as tool use.
    assert_eq!(message.stop, StopReason::ToolUse);
}

#[test]
fn anthropic_stop_reasons_and_eof_before_message_stop() {
    for (reason, stop) in [
        ("end_turn", StopReason::Stop),
        ("stop_sequence", StopReason::Stop),
        ("pause_turn", StopReason::Stop),
        ("refusal", StopReason::Stop),
        ("max_tokens", StopReason::Length),
        ("model_context_window_exceeded", StopReason::Length),
        ("tool_use", StopReason::ToolUse),
    ] {
        let input = format!(
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{reason}\"}},\"usage\":{{\"output_tokens\":5}}}}\n\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        let message = done(&feed(Protocol::Anthropic, &input, true));
        assert_eq!((message.stop, message.failure), (stop, None), "{reason}");
        assert_eq!(message.usage.output_tokens, Some(5));
    }
    let message = done(&feed(
        Protocol::Anthropic,
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
        true,
    ));
    assert_eq!(message.failure, Some(Failure::Incomplete));
}

#[test]
fn openai_parallel_calls_with_missing_or_repeated_index_stay_separate() {
    let call = |index: Option<u64>, id: &str, name: &str, args: &str| {
        let mut entry = json!({"id": id, "function": {"name": name, "arguments": args}});
        if let Some(index) = index {
            entry["index"] = json!(index);
        }
        let chunk = json!({"choices": [{"delta": {"tool_calls": [entry]}}]});
        format!("data: {chunk}\n\n")
    };
    let tail =
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n";
    let expected = [
        Part::ToolCall {
            id: "a".into(),
            name: "f".into(),
            arguments: json!({"x": 1}),
            malformed: None,
        },
        Part::ToolCall {
            id: "b".into(),
            name: "g".into(),
            arguments: json!({"y": 2}),
            malformed: None,
        },
    ];
    // No index at all: two complete calls in separate chunks.
    let input = format!(
        "{}{}{tail}",
        call(None, "a", "f", "{\"x\":1}"),
        call(None, "b", "g", "{\"y\":2}")
    );
    assert_eq!(
        done(&feed(Protocol::OpenAiCompatible, &input, false)).parts,
        expected
    );
    // Distinct ids at index 0, with an id-less continuation for the second.
    let input = format!(
        "{}{}{}{tail}",
        call(Some(0), "a", "f", "{\"x\":1}"),
        call(Some(0), "b", "g", "{\"y\":"),
        call(Some(0), "", "", "2}")
    );
    assert_eq!(
        done(&feed(Protocol::OpenAiCompatible, &input, false)).parts,
        expected
    );
}

#[test]
fn openai_null_error_is_not_a_failure() {
    let input = "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    let message = done(&feed(Protocol::OpenAiCompatible, input, false));
    assert_eq!(message.text(), "ok");
    assert_eq!((message.stop, message.failure), (StopReason::Stop, None));
}

#[test]
fn anthropic_empty_signature_is_none() {
    let input = concat!(
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"t\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"\"}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let message = done(&feed(Protocol::Anthropic, input, false));
    assert_eq!(
        message.parts,
        [Part::Thinking {
            text: "t".into(),
            signature: None
        }]
    );
}

#[test]
fn an_oversized_event_ends_the_stream_as_malformed_in_both_codecs() {
    for protocol in [Protocol::OpenAiCompatible, Protocol::Anthropic] {
        let mut decoder = decoder(protocol);
        let mut events = Vec::new();
        let chunk = vec![b'x'; 1024 * 1024];
        decoder.push(b"data: ", &mut events);
        for _ in 0..9 {
            decoder.push(&chunk, &mut events);
        }
        decoder.finish(&mut events);
        let message = done(&events);
        assert_eq!(message.stop, StopReason::Error);
        assert!(matches!(message.failure, Some(Failure::Malformed(_))));
    }
}

#[test]
fn oversized_tool_arguments_end_the_stream_as_malformed() {
    let start = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"\"}}]}}]}\n\n";
    let big = format!(
        "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":\"{}\"}}}}]}}}}]}}\n\n",
        "a".repeat(1024 * 1024)
    );
    let mut decoder = decoder(Protocol::OpenAiCompatible);
    let mut events = Vec::new();
    decoder.push(start.as_bytes(), &mut events);
    for _ in 0..5 {
        decoder.push(big.as_bytes(), &mut events);
    }
    decoder.finish(&mut events);
    let message = done(&events);
    assert_eq!(message.stop, StopReason::Error);
    assert!(matches!(message.failure, Some(Failure::Malformed(_))));
}
