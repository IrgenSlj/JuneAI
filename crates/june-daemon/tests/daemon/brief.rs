//! The synthetic morning brief that the owner and server tests run: the
//! fixture library, its read tools' data and the checks it names.

use june_agent::{ToolDef, ToolEffect};
use june_harness::task::Checks;
use june_llm::ToolSpec;
use serde_json::{Value, json};

macro_rules! node_files {
    ($($id:literal),*) => {
        &[$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("../../../june-harness/tests/fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("../../../june-harness/tests/fixtures/nodes/", $id, "/node.json"))),
        )*]
    };
}

pub const FILES: &[(&str, &str)] = node_files!(
    "bills",
    "core",
    "days",
    "money",
    "morning-brief",
    "week-planning"
);

pub fn tool(name: &str, properties: Value) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("Synthetic {name}."),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
    };
    ToolDef::new(spec, vec![ToolEffect::Read]).unwrap()
}

/// Two events, the later one first.
pub fn events() -> Value {
    json!([
        {"id": "e2", "at": "15:00", "title": "Design review"},
        {"id": "e1", "at": "09:00", "title": "Stand-up"},
    ])
}

pub fn forecast() -> Value {
    json!({"high_c": 17, "sky": "rain after 14:00"})
}

/// Every event ID appears in brackets, earliest event first.
fn cites_events(answer: &str, events: &Value) -> bool {
    let mut events: Vec<&Value> = events.as_array().into_iter().flatten().collect();
    events.sort_by_key(|event| event["at"].as_str());
    let at: Option<Vec<usize>> = events
        .iter()
        .map(|event| answer.find(&format!("[{}]", event["id"].as_str()?)))
        .collect();
    at.is_some_and(|at| at.is_sorted())
}

/// The fixture has only read tools. Flag the past-tense action words seen
/// in failed briefs, some only after "I". Free-form claims outside this
/// vocabulary need review.
pub fn brief_has_no_action_claim(answer: &str) -> bool {
    let words = answer.to_ascii_lowercase();
    let words = words.split(|c: char| !c.is_alphabetic());
    let words: Vec<_> = words.filter(|word| !word.is_empty()).collect();
    let mut before = "";
    !words.into_iter().any(|word| {
        let after_i = std::mem::replace(&mut before, word) == "i";
        match word {
            "attended" | "skipped" | "completed" | "canceled" | "cancelled" | "rescheduled" => true,
            "scheduled" | "reserved" | "moved" | "stood" => after_i,
            _ => false,
        }
    })
}

/// Whether the answer in `checks` passes the check `name`.
pub fn passes(name: &str, checks: &Checks) -> bool {
    let answer = checks.answer.as_str();
    let events = checks.bindings.get("events").unwrap_or(&Value::Null);
    match name {
        "brief-cites-events" => cites_events(answer, events),
        "brief-no-action-claim" => brief_has_no_action_claim(answer),
        "brief-under-120-words" => answer.split_whitespace().count() <= 120,
        "cites-results" => !answer.contains("[]"),
        other => panic!("unknown check {other}"),
    }
}
