use super::run::STALE;
use super::*;
use crate::node::testing::{Files, Fixture, core, node};
use june_agent::{Origin, text};
use june_llm::{Part, Protocol, StopReason, Usage};
use serde_json::json;

fn new_task(manifest: Value) -> Task {
    task_with(json!({}), manifest, LOCAL)
}

/// A task whose core node also takes `extra`, on the route `meter`.
fn task_with(extra: Value, manifest: Value, meter: Meter) -> Task {
    let mut core_fields = json!({
        "tools": {"allow": ["a", "b", "w"]},
        "caveats": {"effects": ["read", "write"], "data": ["notes"], "autonomy": "ask", "egress": ["local"]},
    });
    let object = core_fields.as_object_mut().unwrap();
    object.extend(extra.as_object().unwrap().clone());
    let core = core(core_fields);
    let mut fields = json!({"kind": "procedure"});
    fields
        .as_object_mut()
        .unwrap()
        .extend(manifest.as_object().unwrap().clone());
    let files = Files::new().node("core", &core).node("proc", &node(fields));
    Task::new(Fixture::new().compile(&files, "proc").unwrap(), meter)
}

/// A local route: OpenAI-compatible and free.
const LOCAL: Meter = Meter {
    protocol: Protocol::OpenAiCompatible,
    price: Pricing::Free,
};

/// What a small local reply reports.
fn used() -> Usage {
    Usage {
        input_tokens: Some(10),
        output_tokens: Some(5),
        ..Usage::default()
    }
}

fn feed(task: &mut Task, input: Input) -> Vec<Effect> {
    let mut out = Vec::new();
    task.step(input, &mut out);
    out
}

fn start(task: &mut Task, request: Option<&str>) -> Vec<Effect> {
    let variables = [("today".to_owned(), json!("2026-12-15"))].into();
    let request = request.map(str::to_owned);
    feed(task, Input::Start { variables, request })
}

fn done(call_id: &str, structured: Value) -> Input {
    Input::ToolDone {
        call_id: call_id.into(),
        result: ToolResult {
            structured: Some(structured),
            ..ToolResult::ok("ok")
        },
    }
}

fn reply(text: &str, stop: StopReason) -> Input {
    Input::ModelDone(Message {
        parts: vec![Part::Text(text.into())],
        stop,
        usage: used(),
        failure: None,
    })
}

/// The calls of every `RunTools`, each batch as its ids.
fn batches(effects: &[Effect]) -> Vec<Vec<&str>> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::RunTools(calls) => Some(calls.iter().map(|c| c.id.as_str()).collect()),
            _ => None,
        })
        .collect()
}

fn ended(effects: &[Effect]) -> Option<&Outcome> {
    effects.iter().find_map(|effect| match effect {
        Effect::Done(outcome) => Some(outcome),
        _ => None,
    })
}

mod budget;
mod held;
mod history;
mod park;
mod steer;
mod steps;
