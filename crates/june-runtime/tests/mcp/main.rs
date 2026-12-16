//! MCP over stdio against this test binary run as an agenda server. The
//! server notes each start, with the names of its environment, and each
//! request in a log the tests read; it stops at a request once a `stop`
//! file sits beside the log.

#[macro_use]
#[path = "../child/mod.rs"]
mod child;
#[path = "../common/mod.rs"]
mod common;
mod router;

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Duration;

use child::say;
use common::TempDir;
use june_agent::ToolEffect;
use june_harness::mcp::{CatalogTool, MAX_MESSAGE_BYTES, McpError};
use june_runtime::env::Local;
use june_runtime::mcp::{Config, Failure, Pin, Server, Withheld};
use router::{
    a_revoked_grant_is_refused_before_the_server_sees_the_call,
    a_stopped_server_is_unreachable_unless_its_grant_was_withdrawn,
    an_offered_tool_answers_through_the_driver_as_external_data,
    no_call_reaches_the_server_when_an_append_or_a_receipt_fails,
};
use serde_json::{Value, json};

fn main() {
    child::main(
        serve,
        tests![
            lists_two_pages_binds_the_pins_and_answers_a_call,
            a_changed_or_missing_tool_is_withheld_and_never_called,
            a_listing_past_its_bounds_fails,
            a_timeout_ends_the_child_and_the_next_call_lists_a_new_one,
            a_wrong_id_or_an_oversized_reply_ends_the_child,
            a_request_for_input_or_bad_arguments_keeps_the_child,
            a_stopped_server_is_unreachable,
            only_allowed_variables_reach_the_child,
            an_offered_tool_answers_through_the_driver_as_external_data,
            a_revoked_grant_is_refused_before_the_server_sees_the_call,
            a_stopped_server_is_unreachable_unless_its_grant_was_withdrawn,
            no_call_reaches_the_server_when_an_append_or_a_receipt_fails,
        ],
    );
}

fn list_schema(changed: bool) -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {"day": {"type": "string"}},
        "required": ["day"],
        "additionalProperties": false,
    });
    if changed {
        schema["properties"]["limit"] = json!({"type": "integer"});
    }
    schema
}

fn add_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": false,
    })
}

/// The agenda server. `rest` is the log path.
fn serve(mode: &str, rest: &[String]) {
    let log = Path::new(&rest[0]);
    let mut names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
    names.sort();
    note(log, &format!("start {}", names.join(",")));
    if mode == "exit" {
        return;
    }
    for line in std::io::stdin().lock().lines() {
        if log.with_file_name("stop").exists() {
            return;
        }
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let mut id = request["id"].as_u64().unwrap();
        let params = &request["params"];
        let result = match request["method"].as_str().unwrap() {
            "tools/list" => {
                note(log, "tools/list");
                let tool = |name, schema| json!({"name": name, "inputSchema": schema});
                match (mode, params["cursor"].as_str()) {
                    ("cursor-loop", _) => json!({"tools": [], "nextCursor": "again"}),
                    (_, None) => json!({
                        "tools": [tool("list_events", list_schema(mode == "changed"))],
                        "nextCursor": "2",
                    }),
                    (_, Some(_)) => json!({"tools": [tool("add_event", add_schema())]}),
                }
            }
            "tools/call" => {
                note(
                    log,
                    &format!("tools/call {}", params["name"].as_str().unwrap()),
                );
                match params["arguments"]["day"].as_str() {
                    Some("slow") => loop {
                        std::thread::sleep(Duration::from_secs(60));
                    },
                    Some("input") => json!({"resultType": "input_required"}),
                    Some("huge") => json!({"content": [{"text": "x".repeat(MAX_MESSAGE_BYTES)}]}),
                    Some("wrong") => {
                        id += 1;
                        json!({"content": []})
                    }
                    day => json!({
                        "resultType": "complete",
                        "content": [{"type": "text", "text": format!("2 events on {day:?}")}],
                        "structuredContent": {"events": 2},
                    }),
                }
            }
            other => panic!("no method {other}"),
        };
        say(&json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string());
    }
}

fn note(log: &Path, line: &str) {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .unwrap();
    writeln!(file, "{line}").unwrap();
}

fn config(mode: &str, dir: &TempDir) -> Config {
    Config {
        id: "agenda".to_owned(),
        argv: child::argv(mode, &[dir.join("log").to_str().unwrap()]),
        allow: Vec::new(),
        client: ("june-test".to_owned(), "1".to_owned()),
        pages: 4,
        tools: 8,
        timeout: Duration::from_secs(10),
    }
}

fn pin(alias: &str, remote: &str, effects: Vec<ToolEffect>, schema: Value) -> Pin {
    let listed = CatalogTool {
        name: remote.to_owned(),
        description: None,
        input_schema: schema,
    };
    Pin {
        alias: alias.to_owned(),
        remote: remote.to_owned(),
        description: format!("Reviewed {remote}"),
        effects,
        schema: listed.schema_hash(),
    }
}

fn pins() -> Vec<Pin> {
    vec![
        pin(
            "agenda_list",
            "list_events",
            vec![ToolEffect::Read],
            list_schema(false),
        ),
        pin(
            "agenda_add",
            "add_event",
            vec![ToolEffect::Write],
            add_schema(),
        ),
    ]
}

fn server(config: Config) -> Server<Local> {
    Server::new(config, pins(), Local)
}

fn day(day: &str) -> Value {
    json!({ "day": day })
}

/// The log's lines: `start` with the child's variable names, or a request.
fn log(dir: &TempDir) -> Vec<String> {
    std::fs::read_to_string(dir.join("log"))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

fn starts(dir: &TempDir) -> usize {
    log(dir)
        .iter()
        .filter(|line| line.starts_with("start"))
        .count()
}

fn requests(dir: &TempDir) -> Vec<String> {
    let mut lines = log(dir);
    lines.retain(|line| !line.starts_with("start"));
    lines
}

fn lists_two_pages_binds_the_pins_and_answers_a_call() {
    let dir = TempDir::new();
    let mut server = server(config("agenda", &dir));
    let offer = server.offer().unwrap();
    let names: Vec<&str> = offer.tools.iter().map(|tool| &*tool.spec().name).collect();
    assert_eq!(names, ["agenda_list", "agenda_add"]);
    assert_eq!(offer.tools[1].effects(), [ToolEffect::Write]);
    assert_eq!(offer.tools[0].spec().description, "Reviewed list_events");
    assert!(offer.withheld.is_empty());

    let reply = server.call("agenda_list", day("2026-12-16")).unwrap();
    assert_eq!(reply.structured_content, Some(json!({"events": 2})));
    assert!(!reply.is_error);
    assert_eq!(
        requests(&dir),
        ["tools/list", "tools/list", "tools/call list_events"]
    );
    assert_eq!(starts(&dir), 1);
}

fn a_changed_or_missing_tool_is_withheld_and_never_called() {
    let dir = TempDir::new();
    let mut pins = pins();
    pins.push(pin("agenda_gone", "gone", Vec::new(), json!({})));
    let mut server = Server::new(config("changed", &dir), pins, Local);
    let offer = server.offer().unwrap();
    assert_eq!(offer.tools.len(), 1);
    assert_eq!(offer.tools[0].spec().name, "agenda_add");
    assert_eq!(
        offer.withheld,
        [
            ("agenda_list".to_owned(), Withheld::Changed),
            ("agenda_gone".to_owned(), Withheld::Missing),
        ]
    );
    for (alias, why) in [
        ("agenda_list", Withheld::Changed),
        ("agenda_gone", Withheld::Missing),
        ("unpinned", Withheld::Missing),
    ] {
        assert_eq!(
            server.call(alias, day("2026-12-16")),
            Err(Failure::Withheld(why))
        );
    }
    assert_eq!(requests(&dir), ["tools/list", "tools/list"]);
}

fn a_listing_past_its_bounds_fails() {
    let dir = TempDir::new();
    let looping = server(config("cursor-loop", &dir)).offer();
    assert_eq!(looping.unwrap_err(), Failure::RepeatedCursor);
    assert_eq!(requests(&dir), ["tools/list", "tools/list"]);

    let pages = server(Config {
        pages: 1,
        ..config("agenda", &dir)
    })
    .offer();
    assert_eq!(pages.unwrap_err(), Failure::TooManyPages);
    let tools = server(Config {
        tools: 1,
        ..config("agenda", &dir)
    })
    .offer();
    assert_eq!(tools.unwrap_err(), Failure::TooManyTools);
}

fn a_timeout_ends_the_child_and_the_next_call_lists_a_new_one() {
    let dir = TempDir::new();
    let mut server = server(Config {
        timeout: Duration::from_secs(1),
        ..config("agenda", &dir)
    });
    assert_eq!(
        server.call("agenda_list", day("slow")),
        Err(Failure::Timeout)
    );
    server.call("agenda_list", day("2026-12-16")).unwrap();
    assert_eq!(starts(&dir), 2);
    assert_eq!(
        requests(&dir),
        [
            "tools/list",
            "tools/list",
            "tools/call list_events",
            "tools/list",
            "tools/list",
            "tools/call list_events",
        ]
    );
}

fn a_wrong_id_or_an_oversized_reply_ends_the_child() {
    let dir = TempDir::new();
    let mut server = server(config("agenda", &dir));
    assert_eq!(
        server.call("agenda_list", day("wrong")),
        Err(Failure::Mcp(McpError::WrongId))
    );
    assert_eq!(
        server.call("agenda_list", day("huge")),
        Err(Failure::Mcp(McpError::MessageSize))
    );
    server.call("agenda_list", day("2026-12-16")).unwrap();
    assert_eq!(starts(&dir), 3);
}

fn a_request_for_input_or_bad_arguments_keeps_the_child() {
    let dir = TempDir::new();
    let mut server = server(config("agenda", &dir));
    assert_eq!(
        server.call("agenda_list", day("input")),
        Err(Failure::Mcp(McpError::InputRequired))
    );
    assert_eq!(
        server.call("agenda_list", json!({"month": 12})),
        Err(Failure::Mcp(McpError::InvalidArguments))
    );
    server.call("agenda_list", day("2026-12-16")).unwrap();
    assert_eq!(starts(&dir), 1);
    assert_eq!(
        requests(&dir),
        [
            "tools/list",
            "tools/list",
            "tools/call list_events",
            "tools/call list_events",
        ]
    );
}

fn a_stopped_server_is_unreachable() {
    let dir = TempDir::new();
    let missing = server(Config {
        argv: vec!["/nonexistent/june-mcp-server".to_owned()],
        ..config("agenda", &dir)
    })
    .offer();
    assert_eq!(missing.unwrap_err(), Failure::Unreachable);

    let mut exits = server(config("exit", &dir));
    assert_eq!(exits.offer().unwrap_err(), Failure::Unreachable);
    assert_eq!(
        exits.call("agenda_list", day("2026-12-16")),
        Err(Failure::Unreachable)
    );
    assert_eq!(starts(&dir), 2);
    assert!(requests(&dir).is_empty());
}

fn only_allowed_variables_reach_the_child() {
    assert!(
        std::env::var_os("CARGO_MANIFEST_DIR").is_some(),
        "June has more"
    );
    let dir = TempDir::new();
    let mut server = server(Config {
        allow: vec!["CARGO_PKG_NAME".to_owned(), "JUNE_TEST_UNSET".to_owned()],
        ..config("agenda", &dir)
    });
    server.offer().unwrap();
    assert_eq!(log(&dir)[0], "start CARGO_PKG_NAME");
}
