use super::run::STALE;
use super::*;
use crate::node::testing::{Files, Fixture, core, node};
use june_agent::{Origin, text};
use june_llm::{Part, StopReason, Usage};
use serde_json::json;

fn new_task(manifest: Value) -> Task {
    let core = core(json!({
        "tools": {"allow": ["a", "b", "w"]},
        "caveats": {"effects": ["read", "write"], "data": ["notes"], "autonomy": "ask", "egress": ["local"]},
    }));
    let mut fields = json!({"kind": "procedure"});
    fields
        .as_object_mut()
        .unwrap()
        .extend(manifest.as_object().unwrap().clone());
    let files = Files::new().node("core", &core).node("proc", &node(fields));
    Task::new(Fixture::new().compile(&files, "proc").unwrap())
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
        usage: Usage::default(),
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

mod park;
mod steps;
