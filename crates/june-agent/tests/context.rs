//! Clearing old tool results so a request fits the context limit.

mod support;

use june_agent::{Config, Entry, Input, ToolEffect, ToolResult, build_request, estimate, text};
use june_llm::{Input as Wire, Part, Request, Script};
use serde_json::json;
use support::{Driver, config, def};

/// Each result takes about 1000 tokens.
const BODY: usize = 3000;

fn read(id: &str) -> Script {
    Script {
        parts: vec![Part::ToolCall {
            id: id.into(),
            name: "read".into(),
            arguments: json!({}),
            malformed: None,
        }],
        ..Script::text("")
    }
}

/// Three reads, then an answer, under `context`.
fn reads(context: u32) -> (Driver, Config) {
    let config = Config {
        context: Some(context),
        ..config(vec![def("read", vec![ToolEffect::Read])])
    };
    let replies = vec![read("r1"), read("r2"), read("r3"), Script::text("done")];
    let mut driver = Driver::new(config.clone(), Vec::new(), replies);
    driver.tool(
        "read",
        Box::new(|call| Some(ToolResult::ok(&format!("{}:{}", call.id, "x".repeat(BODY))))),
    );
    driver.run_all(Input::Prompt("go".into()));
    (driver, config)
}

/// Each tool result body in `request`, by call id.
fn bodies(request: &Request) -> Vec<(&str, bool)> {
    request
        .messages
        .iter()
        .filter_map(|message| match message {
            Wire::ToolResult {
                call_id, content, ..
            } => Some((call_id.as_str(), content == text::CLEARED)),
            _ => None,
        })
        .collect()
}

fn cleared(driver: &Driver) -> Vec<Vec<String>> {
    driver
        .run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Cleared { call_ids } => Some(call_ids.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn an_over_limit_request_clears_the_oldest_results_and_keeps_the_latest() {
    let (driver, config) = reads(3000);
    let requests = &driver.requests;
    assert_eq!(requests.len(), 4);
    assert!(
        estimate(&requests[2]) <= 3000,
        "the third request fits whole"
    );
    assert!(bodies(&requests[2]).iter().all(|(_, gone)| !gone));

    assert_eq!(cleared(&driver), [["r1"]]);
    assert_eq!(
        bodies(&requests[3]),
        [("r1", true), ("r2", false), ("r3", false)]
    );
    assert!(estimate(&requests[3]) <= 3000 / 4 * 3);

    // The record rebuilds the request that was sent.
    let entries = driver.run.entries();
    let sent = entries
        .iter()
        .rposition(|entry| matches!(entry, Entry::Assistant { .. }))
        .unwrap();
    assert!(matches!(entries[sent - 1], Entry::Cleared { .. }));
    assert_eq!(build_request(&config, &entries[..sent]), requests[3]);
}

#[test]
fn the_latest_results_stay_whole_and_none_is_cleared_twice() {
    let (driver, _) = reads(500);
    let requests = &driver.requests;
    assert_eq!(
        bodies(&requests[1]),
        [("r1", false)],
        "nothing older to clear"
    );
    assert_eq!(bodies(&requests[2]), [("r1", true), ("r2", false)]);
    assert_eq!(
        bodies(&requests[3]),
        [("r1", true), ("r2", true), ("r3", false)]
    );
    assert_eq!(cleared(&driver), [["r1"], ["r2"]]);
}

#[test]
fn without_a_limit_nothing_is_cleared() {
    let (driver, _) = reads(u32::MAX);
    assert!(cleared(&driver).is_empty());
    assert!(bodies(&driver.requests[3]).iter().all(|(_, gone)| !gone));
}
