//! Golden request bodies for both codecs.

use june_llm::{Auth, Input, Part, Protocol, Request, ToolSpec, auth, encode};
use serde_json::{Value, json};

fn body(protocol: Protocol, request: &Request) -> Value {
    serde_json::from_slice(&encode(protocol, request).body).expect("body is JSON")
}

fn tool() -> ToolSpec {
    ToolSpec {
        name: "log_water".into(),
        description: "Log water intake.".into(),
        parameters: json!({"type": "object", "properties": {"ml": {"type": "integer"}}}),
    }
}

#[test]
fn openai_plain_request_equals_what_the_daemon_sent_before() {
    let request = Request {
        model: "qwen3-coder:30b".into(),
        messages: vec![
            Input::User("hi".into()),
            Input::Assistant(vec![Part::Text("hello".into())]),
            Input::User("again".into()),
        ],
        ..Request::default()
    };
    let wire = encode(Protocol::OpenAiCompatible, &request);
    assert_eq!(wire.path, "/chat/completions");
    assert!(wire.headers.is_empty());
    let old = json!({
        "model": "qwen3-coder:30b",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ],
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    assert_eq!(body(Protocol::OpenAiCompatible, &request), old);
    let text = String::from_utf8(wire.body).unwrap();
    let positions: Vec<usize> = [
        "\"model\"",
        "\"messages\"",
        "\"stream\":",
        "\"stream_options\"",
    ]
    .iter()
    .map(|key| text.find(key).unwrap())
    .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
}

#[test]
fn openai_full_request() {
    let request = Request {
        model: "m".into(),
        system: Some("Be brief.".into()),
        messages: vec![
            Input::User("log it".into()),
            Input::Assistant(vec![
                Part::Thinking {
                    text: "hidden".into(),
                    signature: Some("s".into()),
                },
                Part::ToolCall {
                    id: "c1".into(),
                    name: "log_water".into(),
                    arguments: json!({"ml": 300}),
                    malformed: None,
                },
            ]),
            Input::ToolResult {
                call_id: "c1".into(),
                name: "log_water".into(),
                content: "ok".into(),
                is_error: false,
            },
        ],
        tools: vec![tool()],
        max_tokens: Some(256),
        disable_thinking: false,
    };
    let wire = encode(Protocol::OpenAiCompatible, &request);
    assert_eq!(
        body(Protocol::OpenAiCompatible, &request),
        json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "log it"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "log_water", "arguments": "{\"ml\":300}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{"type": "function", "function": {
                "name": "log_water",
                "description": "Log water intake.",
                "parameters": {"type": "object", "properties": {"ml": {"type": "integer"}}},
            }}],
            "max_tokens": 256,
        })
    );
    let text = String::from_utf8(wire.body).unwrap();
    assert!(text.find("\"tools\"").unwrap() < text.find("\"max_tokens\"").unwrap());
    assert!(text.find("\"stream_options\"").unwrap() < text.find("\"tools\"").unwrap());
}

#[test]
fn anthropic_request_merges_tool_results() {
    let request = Request {
        model: "claude-test".into(),
        system: Some("Be brief.".into()),
        messages: vec![
            Input::User("log two".into()),
            Input::Assistant(vec![
                Part::Thinking {
                    text: "signed".into(),
                    signature: Some("sig".into()),
                },
                Part::Thinking {
                    text: "unsigned".into(),
                    signature: None,
                },
                Part::Text("on it".into()),
                Part::ToolCall {
                    id: "a".into(),
                    name: "log_water".into(),
                    arguments: json!({"ml": 1}),
                    malformed: None,
                },
                Part::ToolCall {
                    id: "b".into(),
                    name: "log_water".into(),
                    arguments: json!({"ml": 2}),
                    malformed: None,
                },
            ]),
            Input::ToolResult {
                call_id: "a".into(),
                name: "log_water".into(),
                content: "ok".into(),
                is_error: false,
            },
            Input::ToolResult {
                call_id: "b".into(),
                name: "log_water".into(),
                content: "bad".into(),
                is_error: true,
            },
            Input::User("thanks".into()),
        ],
        tools: vec![tool()],
        max_tokens: None,
        disable_thinking: false,
    };
    let wire = encode(Protocol::Anthropic, &request);
    assert_eq!(wire.path, "/messages");
    assert_eq!(
        wire.headers,
        [("anthropic-version", "2026-10-21".to_owned())]
    );
    assert_eq!(
        body(Protocol::Anthropic, &request),
        json!({
            "model": "claude-test",
            "max_tokens": 16000,
            "system": "Be brief.",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "log two"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "signed", "signature": "sig"},
                    {"type": "text", "text": "on it"},
                    {"type": "tool_use", "id": "a", "name": "log_water", "input": {"ml": 1}},
                    {"type": "tool_use", "id": "b", "name": "log_water", "input": {"ml": 2}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "ok", "is_error": false},
                    {"type": "tool_result", "tool_use_id": "b", "content": "bad", "is_error": true},
                    {"type": "text", "text": "thanks"},
                ]},
            ],
            "stream": true,
            "tools": [{
                "name": "log_water",
                "description": "Log water intake.",
                "input_schema": {"type": "object", "properties": {"ml": {"type": "integer"}}},
            }],
        })
    );
}

#[test]
fn anthropic_minimal_request_and_max_tokens() {
    let request = Request {
        model: "claude-test".into(),
        messages: vec![Input::User("hi".into())],
        max_tokens: Some(100),
        ..Request::default()
    };
    assert_eq!(
        body(Protocol::Anthropic, &request),
        json!({
            "model": "claude-test",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "stream": true,
        })
    );
}

#[test]
fn auth_by_protocol() {
    assert_eq!(auth(Protocol::OpenAiCompatible), Auth::Bearer);
    assert_eq!(auth(Protocol::Anthropic), Auth::ApiKeyHeader("x-api-key"));
}

#[test]
fn anthropic_never_emits_empty_blocks_and_keeps_roles_alternating() {
    let request = Request {
        model: "claude-test".into(),
        messages: vec![
            Input::User("one".into()),
            // Empty after dropping unsigned thinking and empty text: removed.
            Input::Assistant(vec![
                Part::Text(String::new()),
                Part::Thinking {
                    text: "x".into(),
                    signature: None,
                },
                Part::Thinking {
                    text: "y".into(),
                    signature: Some(String::new()),
                },
            ]),
            Input::User("two".into()),
            Input::User(String::new()),
            Input::Assistant(vec![
                Part::RedactedThinking("opaque".into()),
                Part::Text("ok".into()),
            ]),
            Input::ToolResult {
                call_id: "a".into(),
                name: "f".into(),
                content: "r".into(),
                is_error: false,
            },
            Input::User(String::new()),
        ],
        ..Request::default()
    };
    assert_eq!(
        body(Protocol::Anthropic, &request),
        json!({
            "model": "claude-test",
            "max_tokens": 16000,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "one"},
                    {"type": "text", "text": "two"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "ok"},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "r", "is_error": false},
                ]},
            ],
            "stream": true,
        })
    );
}

#[test]
fn openai_drops_redacted_thinking() {
    let request = Request {
        model: "m".into(),
        messages: vec![Input::Assistant(vec![
            Part::RedactedThinking("opaque".into()),
            Part::Text("ok".into()),
        ])],
        ..Request::default()
    };
    assert_eq!(
        body(Protocol::OpenAiCompatible, &request)["messages"],
        json!([{"role": "assistant", "content": "ok"}])
    );
}

#[test]
fn anthropic_default_max_tokens_is_the_exported_constant() {
    let request = Request {
        model: "claude-test".into(),
        ..Request::default()
    };
    assert_eq!(june_llm::DEFAULT_MAX_TOKENS, 16_000);
    assert_eq!(
        body(Protocol::Anthropic, &request)["max_tokens"],
        json!(june_llm::DEFAULT_MAX_TOKENS)
    );
}

#[test]
fn openai_only_sends_reasoning_effort_when_thinking_is_disabled() {
    let mut request = Request {
        model: "fixture".into(),
        ..Request::default()
    };
    let default = body(Protocol::OpenAiCompatible, &request);
    assert!(default.get("reasoning_effort").is_none());
    request.disable_thinking = true;
    let mut changed = body(Protocol::OpenAiCompatible, &request);
    assert_eq!(
        changed.as_object_mut().unwrap().remove("reasoning_effort"),
        Some(json!("none"))
    );
    assert_eq!(changed, default);
    assert!(
        body(Protocol::Anthropic, &request)
            .get("reasoning_effort")
            .is_none()
    );
}
