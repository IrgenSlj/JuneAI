//! Drives the agent loop against a local Ollama. Ignored by default.

use std::time::Duration;

use http_body_util::BodyExt;
use june_agent::{
    Call, Config, Effect, Entry, Input, Outcome, Run, ToolDef, ToolEffect, ToolResult,
};
use june_daemon::net::HttpClient;
use june_llm::{Event, Message, Protocol, Request, ToolSpec};
use serde_json::json;

const URL: &str = "http://127.0.0.1:11434/v1/chat/completions";

async fn call_model(http: &HttpClient, request: &Request) -> Message {
    let wire = june_llm::encode(Protocol::OpenAiCompatible, request);
    let response = http
        .post_json(URL, wire.body, &wire.headers, None)
        .await
        .expect("ollama answers");
    assert!(response.status.is_success(), "status {}", response.status);
    let mut decoder = june_llm::decoder(Protocol::OpenAiCompatible);
    let mut events = Vec::new();
    let mut body = response.body;
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("a body frame");
        if let Some(data) = frame.data_ref() {
            decoder.push(data, &mut events);
        }
    }
    decoder.finish(&mut events);
    match events.pop() {
        Some(Event::Done(message)) => message,
        other => panic!("the stream ended without done: {other:?}"),
    }
}

fn fake_tool(call: &Call) -> ToolResult {
    match call.name.as_str() {
        "log_water" => ToolResult::ok("synthetic test data: logged the water"),
        _ => ToolResult::ok("synthetic test data: sunny, 21 degrees"),
    }
}

fn tool(
    name: &str,
    description: &str,
    parameters: serde_json::Value,
    effect: ToolEffect,
) -> ToolDef {
    ToolDef::new(
        ToolSpec {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters,
        },
        vec![effect],
    )
    .expect("the tool schema compiles")
}

#[tokio::test]
#[ignore = "needs a local Ollama with the model pulled"]
async fn the_loop_drives_a_local_model() {
    let model = std::env::var("JUNE_LIVE_MODEL").unwrap_or_else(|_| "qwen3:8b".to_owned());
    let http = HttpClient::new().with_timeouts(Duration::from_secs(10), Duration::from_secs(600));
    let config = Config {
        model,
        system: None,
        tools: vec![
            tool(
                "log_water",
                "Log an amount of water drunk, in millilitres.",
                json!({
                    "type": "object",
                    "properties": {"ml": {"type": "integer"}},
                    "required": ["ml"],
                    "additionalProperties": false
                }),
                ToolEffect::Write,
            ),
            tool(
                "get_weather",
                "Get the current weather for a city.",
                json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }),
                ToolEffect::Read,
            ),
        ],
        max_tokens: Some(2000),
        disable_thinking: false,
        turn_limit: Some(4),
        context: None,
        earlier: None,
    };
    let mut run = Run::new(config, Vec::new());
    let mut inputs = vec![Input::Prompt(
        "Log 250 ml of water, and what's the weather in Lisbon?".to_owned(),
    )];
    let mut outcome = None;
    let mut model_calls = 0;
    let mut tools_run = 0;
    while outcome.is_none() {
        let Some(input) = inputs.pop() else {
            panic!("the run stalled")
        };
        let mut out = Vec::new();
        run.step(input, &mut out);
        for effect in out {
            match effect {
                Effect::CallModel(request) | Effect::Summarise(request) => {
                    model_calls += 1;
                    inputs.push(Input::ModelDone(call_model(&http, &request).await));
                }
                Effect::RunTools(calls) => {
                    for call in calls {
                        tools_run += 1;
                        let result = fake_tool(&call);
                        inputs.push(Input::ToolDone {
                            call_id: call.id,
                            result,
                        });
                    }
                }
                Effect::Done(end) => outcome = Some(end.outcome),
                Effect::Append(_) | Effect::CancelModel | Effect::CancelTools(_) => {}
            }
        }
    }
    let mut call_ids = Vec::new();
    let mut result_ids = Vec::new();
    for entry in run.entries() {
        match entry {
            Entry::Assistant { parts, .. } => {
                for part in parts {
                    if let june_llm::Part::ToolCall { id, .. } = part {
                        call_ids.push(id.clone());
                    }
                }
            }
            Entry::Result { call_id, .. } => result_ids.push(call_id.clone()),
            _ => {}
        }
    }
    println!(
        "outcome={:?} model_calls={model_calls} tools_run={tools_run} calls={} results={}",
        outcome,
        call_ids.len(),
        result_ids.len()
    );
    assert_eq!(outcome, Some(Outcome::Answered));
    assert!(tools_run >= 1);
    for id in &call_ids {
        assert_eq!(result_ids.iter().filter(|r| *r == id).count(), 1);
    }
    assert_eq!(call_ids.len(), result_ids.len());
    assert!(model_calls <= 4);
}
