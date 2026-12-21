//! The `script` tool through the router: what direct calls return, and each
//! stop with no further subcall.

use std::sync::{Arc, Mutex};

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_harness::task::Input;
use june_llm::ToolSpec;
use june_runtime::script::{self, Script};
use june_runtime::{Answer, Tools};
use serde_json::{Value, json};

type Seen = Arc<Mutex<Vec<Call>>>;

fn def(name: &str, effect: ToolEffect) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("The {name} tool."),
        parameters: json!({
            "type": "object",
            "properties": {"day": {"type": "string"}},
            "additionalProperties": false,
        }),
    };
    ToolDef::new(spec, vec![effect]).unwrap()
}

fn defs() -> Vec<ToolDef> {
    vec![
        def("calendar.list", ToolEffect::Read),
        def("weather.get", ToolEffect::Read),
        def("notes.add", ToolEffect::Write),
        Script::def(),
    ]
}

/// The agenda: two events on Monday, none on Tuesday, one on Wednesday, and
/// a day too large for a script.
fn agenda(call: &Call) -> Value {
    let events = match call.arguments["day"].as_str() {
        Some("mon") => json!(["e1", "e2"]),
        Some("wed") => json!(["e3"]),
        Some("big") => json!(["x".repeat(20_000)]),
        _ => json!([]),
    };
    json!({ "events": events })
}

/// Each tool records what it saw; `calendar.list` answers from the agenda.
fn router(fuel: u32, calls: u32) -> (Tools, Seen) {
    let seen = Seen::default();
    let mut tools = Tools::new();
    for name in ["calendar.list", "weather.get", "notes.add"] {
        let seen = seen.clone();
        tools.add(name, move |call: &Call| {
            seen.lock().unwrap().push(call.clone());
            Answer::Done(ToolResult {
                structured: Some(agenda(call)),
                ..ToolResult::ok("listed")
            })
        });
    }
    tools.add_script(Script::new(&defs(), fuel, calls));
    (tools, seen)
}

fn run(tools: &mut Tools, name: &str, arguments: Value) -> ToolResult {
    let call = Call {
        id: "c1".into(),
        name: name.into(),
        arguments,
    };
    match tools.run(call) {
        Input::ToolDone { call_id, result } => {
            assert_eq!(call_id, "c1");
            result
        }
        other => panic!("a tool result expected, got {other:?}"),
    }
}

fn program(ops: Value) -> Value {
    json!({ "program": ops })
}

fn subcalls(result: &ToolResult) -> Vec<Value> {
    result.details.as_ref().unwrap()["calls"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn a_branch_and_loop_script_returns_what_direct_calls_return() {
    // Counts the events over three days; a busy day adds its count.
    let ops = json!([
        {"op": "push", "value": ["mon", "tue", "wed"]}, {"op": "store", "slot": 2},
        {"op": "push", "value": 0}, {"op": "store", "slot": 0},
        {"op": "push", "value": 0}, {"op": "store", "slot": 1},
        {"op": "load", "slot": 0}, {"op": "load", "slot": 2}, {"op": "len"}, {"op": "less"},
        {"op": "jump_if_false", "to": 33},
        {"op": "load", "slot": 2}, {"op": "load", "slot": 0}, {"op": "get"},
        {"op": "object", "keys": ["day"]}, {"op": "call", "name": "calendar.list"},
        {"op": "push", "value": "events"}, {"op": "get"}, {"op": "len"}, {"op": "store", "slot": 3},
        {"op": "push", "value": 0}, {"op": "load", "slot": 3}, {"op": "less"},
        {"op": "jump_if_false", "to": 28},
        {"op": "load", "slot": 1}, {"op": "load", "slot": 3}, {"op": "add"}, {"op": "store", "slot": 1},
        {"op": "load", "slot": 0}, {"op": "push", "value": 1}, {"op": "add"}, {"op": "store", "slot": 0},
        {"op": "jump", "to": 6},
        {"op": "load", "slot": 1}, {"op": "return"}
    ]);
    assert_eq!(Script::def().schema().check(&program(ops.clone())), []);
    let (mut tools, seen) = router(200, 5);
    let result = run(&mut tools, script::NAME, program(ops));
    let scripted = seen.lock().unwrap().split_off(0);

    let mut total = 0;
    for day in ["mon", "tue", "wed"] {
        let direct = run(&mut tools, "calendar.list", json!({ "day": day }));
        total += direct.structured.unwrap()["events"]
            .as_array()
            .unwrap()
            .len();
    }
    let direct = seen.lock().unwrap().clone();

    assert!(!result.is_error, "{}", result.content);
    assert_eq!(
        result.content,
        total.to_string(),
        "only the value reaches the model"
    );
    assert_eq!(result.structured, Some(json!(total)));
    let arguments = |calls: &[Call]| -> Vec<Value> {
        calls.iter().map(|call| call.arguments.clone()).collect()
    };
    assert_eq!(arguments(&scripted), arguments(&direct));
    assert_eq!(
        scripted
            .iter()
            .map(|call| call.id.as_str())
            .collect::<Vec<_>>(),
        ["c1.1", "c1.2", "c1.3"]
    );
    let details = subcalls(&result);
    assert_eq!(details.len(), 3);
    assert_eq!(details[0]["call"]["name"], "calendar.list");
    assert_eq!(details[0]["call"]["arguments"], json!({"day": "mon"}));
    assert_eq!(
        details[0]["result"]["structured"],
        json!({"events": ["e1", "e2"]})
    );
}

#[test]
fn each_stop_ends_in_an_error_with_no_further_subcall() {
    let call = |name: &str, day: &str| {
        [
            json!({"op": "push", "value": {"day": day}}),
            json!({"op": "call", "name": name}),
            json!({"op": "pop"}),
        ]
    };
    let then_list = |first: [Value; 3]| {
        let mut ops = first.to_vec();
        ops.extend(call("calendar.list", "mon"));
        ops.push(json!({"op": "push", "value": 0}));
        ops.push(json!({"op": "return"}));
        Value::Array(ops)
    };
    let forever = |name: &str| {
        let mut ops = call(name, "mon").to_vec();
        ops.push(json!({"op": "jump", "to": 0}));
        Value::Array(ops)
    };
    // (case, program, revoked, subcalls seen by tools, reason)
    let cases = [
        (
            "fuel",
            json!([{"op": "jump", "to": 0}]),
            None,
            0,
            "ran out of steps",
        ),
        (
            "call limit",
            forever("calendar.list"),
            None,
            5,
            "too many tool calls",
        ),
        (
            "write",
            then_list(call("notes.add", "mon")),
            None,
            0,
            "tool scripts cannot use",
        ),
        (
            "ungranted",
            then_list(call("weather.get", "mon")),
            Some("weather.get"),
            0,
            "not granted",
        ),
        (
            "oversized",
            then_list(call("calendar.list", "big")),
            None,
            1,
            "too large",
        ),
        (
            "not a program",
            json!("calendar.list"),
            None,
            0,
            "not valid",
        ),
    ];
    for (case, ops, revoked, seen_count, reason) in cases {
        let (mut tools, seen) = router(200, 5);
        if let Some(name) = revoked {
            tools.revoke(name);
        }
        let result = run(&mut tools, script::NAME, program(ops));
        assert!(result.is_error, "{case}");
        assert!(
            result.content.starts_with("Script stopped: "),
            "{case}: {}",
            result.content
        );
        assert!(
            result.content.contains(reason),
            "{case}: {}",
            result.content
        );
        assert_eq!(seen.lock().unwrap().len(), seen_count, "{case}");
        // A refused subcall is dispatched, so it is recorded; a VM stop is not.
        let refused = usize::from(revoked.is_some());
        assert_eq!(subcalls(&result).len(), seen_count + refused, "{case}");
    }
}

#[test]
fn a_withdrawn_script_grant_is_refused() {
    let (mut tools, seen) = router(200, 5);
    tools.revoke(script::NAME);
    let ops = json!([{"op": "push", "value": 1}, {"op": "return"}]);
    let result = run(&mut tools, script::NAME, program(ops));
    assert!(result.is_error);
    assert!(result.content.contains("not granted"), "{}", result.content);
    assert!(seen.lock().unwrap().is_empty());
}
