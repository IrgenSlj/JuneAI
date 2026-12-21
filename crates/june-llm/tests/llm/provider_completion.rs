//! The provider-completion contract, ported from the old reply stream.

use june_llm::{Event, Failure, Message, Protocol, StopReason, decoder};
use serde_json::Value;

fn sse(data: &Value) -> String {
    match data.as_str() {
        Some(raw) => format!("data: {raw}\n\n"),
        None => format!("data: {data}\n\n"),
    }
}

fn run(protocol: Protocol, data: &[Value]) -> (String, Message) {
    let mut decoder = decoder(protocol);
    let mut events = Vec::new();
    for item in data {
        decoder.push(sse(item).as_bytes(), &mut events);
    }
    decoder.finish(&mut events);
    let mut visible = String::new();
    for event in &events {
        if let Event::Text { delta, .. } = event {
            visible.push_str(delta);
        }
    }
    let Some(Event::Done(message)) = events.pop() else {
        panic!("Done is last")
    };
    (visible, message)
}

#[test]
fn provider_completion_contract() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/provider-completion.json"
    ))
    .expect("valid contract fixture");

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let protocol = match case["protocol"].as_str() {
            Some("openai") => Protocol::OpenAiCompatible,
            Some("anthropic") => Protocol::Anthropic,
            value => panic!("unknown protocol in fixture: {value:?}"),
        };
        let (visible, message) = run(protocol, case["data"].as_array().expect("event list"));
        let expected = case["text"].as_str().expect("expected text");
        assert_eq!(visible, expected, "{name}");
        assert_eq!(message.text(), expected, "{name}");
        if case["complete"].as_bool().expect("completion expectation") {
            assert_eq!(message.failure, None, "{name}");
            assert_ne!(message.stop, StopReason::Error, "{name}");
        } else {
            assert_eq!(message.stop, StopReason::Error, "{name}");
            assert_eq!(message.failure, Some(Failure::Incomplete), "{name}");
        }
    }
}

#[test]
fn provider_error_prevents_completion_even_if_a_stop_follows() {
    let data: Vec<Value> = [
        r#"{"choices":[{"delta":{"content":"partial"}}]}"#,
        r#"{"error":{"message":"fixture failure"}}"#,
        "[DONE]",
    ]
    .iter()
    .map(|raw| Value::String((*raw).to_owned()))
    .collect();
    let (_, message) = run(Protocol::OpenAiCompatible, &data);
    assert_eq!(message.stop, StopReason::Error);
    assert_eq!(
        message.failure,
        Some(Failure::Provider("fixture failure".into()))
    );
}

#[test]
fn completion_preserves_finish_reason_and_usage() {
    let data: Vec<Value> = [
        r#"{"type":"message_start","message":{"usage":{"input_tokens":21}}}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":5}}"#,
        r#"{"type":"message_stop"}"#,
    ]
    .iter()
    .map(|raw| Value::String((*raw).to_owned()))
    .collect();
    let (_, message) = run(Protocol::Anthropic, &data);
    assert_eq!(message.stop, StopReason::Length);
    assert_eq!(message.usage.input_tokens, Some(21));
    assert_eq!(message.usage.output_tokens, Some(5));
}
