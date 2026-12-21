//! Clearing old tool results, then summarising old replies, so a request
//! fits the context limit; a request still past it is not sent.

use crate::support;

use june_agent::{
    Config, Effect, Entry, Input, Origin, Outcome, Run, ToolEffect, ToolResult, build_request,
    estimate, text,
};
use june_llm::{Event, FauxProvider, Input as Wire, Message, Part, Request, Script, StopReason};
use serde_json::json;
use support::{Driver, config, def};

/// Each result takes about 1000 tokens.
const BODY: usize = 3000;

/// Holds one talking reply with its result, not two.
const TIGHT: u32 = 2400;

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

/// A read whose reply first says about 1000 tokens, which clearing cannot
/// remove.
fn talk(id: &str) -> Script {
    let mut script = read(id);
    script.parts.insert(0, Part::Text("y".repeat(BODY)));
    script
}

fn limited(context: u32) -> Config {
    Config {
        context: Some(context),
        disable_thinking: false,
        ..config(vec![def("read", vec![ToolEffect::Read])])
    }
}

fn body(call_id: &str) -> ToolResult {
    ToolResult::ok(&format!("{call_id}:{}", "x".repeat(BODY)))
}

/// Three reads, then an answer, under `context`; under a limit too small
/// for three results the reads talk, and `summaries` answer the summary
/// requests after the second and third.
fn reads(context: u32, summaries: [Script; 2]) -> (Driver, Config) {
    let config = limited(context);
    let [first, second] = summaries;
    let replies = if context < 3000 {
        vec![
            talk("r1"),
            talk("r2"),
            first,
            talk("r3"),
            second,
            Script::text("done"),
        ]
    } else {
        vec![read("r1"), read("r2"), read("r3"), Script::text("done")]
    };
    let mut driver = Driver::new(config.clone(), Vec::new(), replies);
    driver.tool("read", Box::new(|call| Some(body(&call.id))));
    driver.run_all(Input::Prompt("go".into()));
    (driver, config)
}

fn no_summaries() -> [Script; 2] {
    [Script::text(""), Script::text("")]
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
    let (driver, config) = reads(3000, no_summaries());
    let requests = &driver.requests;
    assert_eq!(requests.len(), 4);
    assert!(
        estimate(&requests[2]) <= 3000,
        "the third request fits whole"
    );
    assert!(bodies(&requests[2]).iter().all(|(_, gone)| !gone));

    assert_eq!(cleared(&driver), [["r1"]]);
    assert!(driver.summaries.is_empty(), "it fits after clearing");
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
fn still_over_after_clearing_it_summarises_older_replies_never_the_latest() {
    let summaries = [Script::text(" read r1 "), Script::text("read r2")];
    let (driver, config) = reads(TIGHT, summaries);
    assert_eq!(cleared(&driver), [["r1"], ["r2"]], "none is cleared twice");
    let notes: Vec<_> = driver
        .run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Summary { text, call_ids } => Some((text.as_str(), call_ids.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        notes,
        [
            ("read r1", vec!["r1".to_owned()]),
            ("read r2", vec!["r2".to_owned()])
        ]
    );

    // The first summary request: the prompt and the reply it covers, with
    // that reply's cleared result, then the ask, bounded to an eighth.
    let first = &driver.summaries[0];
    assert_eq!(first.max_tokens, Some(TIGHT / 8));
    assert_eq!(first.messages.len(), 4);
    assert_eq!(first.messages[2], cleared_result("r1"));
    assert_eq!(first.messages[3], Wire::User(text::SUMMARISE.into()));

    // Later requests carry the summaries where their replies stood, and the
    // latest reply whole.
    let summary = |note: &str| Wire::User(format!("{}{note}", text::SUMMARY));
    let last = &driver.requests[3];
    assert_eq!(last.messages[0], Wire::User("go".into()));
    assert_eq!(
        last.messages[1..3],
        [summary("read r1"), summary("read r2")]
    );
    assert_eq!(bodies(last), [("r3", false)]);

    let entries = driver.run.entries();
    let sent = entries
        .iter()
        .rposition(|entry| matches!(entry, Entry::Assistant { .. }))
        .unwrap();
    assert_eq!(build_request(&config, &entries[..sent]), *last);
}

fn cleared_result(call_id: &str) -> Wire {
    Wire::ToolResult {
        call_id: call_id.into(),
        name: "read".into(),
        content: text::CLEARED.into(),
        is_error: false,
    }
}

#[test]
fn a_failed_or_cut_summary_records_nothing_and_the_request_is_not_sent() {
    let failed = Script {
        stop: StopReason::Error,
        ..Script::text("partial")
    };
    let cut = Script {
        stop: StopReason::Length,
        ..Script::text("half a summ")
    };
    for summary in [failed, cut] {
        let (driver, _) = reads(TIGHT, [summary, Script::text("")]);
        assert_eq!(driver.summaries.len(), 1);
        assert!(
            driver
                .run
                .entries()
                .iter()
                .all(|entry| !matches!(entry, Entry::Summary { .. }))
        );
        assert_eq!(driver.requests.len(), 2);
        assert_eq!(driver.end.as_ref().unwrap().outcome, Outcome::Oversized);
    }
}

#[test]
fn a_request_past_the_limit_with_nothing_to_compact_is_not_sent() {
    let (driver, _) = reads(500, no_summaries());
    assert_eq!(driver.requests.len(), 1, "only the prompt fits");
    assert!(
        driver.summaries.is_empty(),
        "the latest reply is never summarised"
    );
    assert_eq!(
        driver.run.entries().last(),
        Some(&Entry::End(Outcome::Oversized))
    );
}

/// Drives talking reads under the tight limit until the run asks for a
/// summary.
fn until_summary(faux: &mut FauxProvider) -> (Run, Request) {
    let mut reply = |request: &Request| answer(faux, request);
    let mut run = Run::new(limited(TIGHT), Vec::new());
    let mut input = Input::Prompt("go".into());
    loop {
        let mut out = Vec::new();
        run.step(input, &mut out);
        input = match out.pop() {
            Some(Effect::CallModel(request)) => Input::ModelDone(reply(&request)),
            Some(Effect::RunTools(calls)) => Input::ToolDone {
                call_id: calls[0].id.clone(),
                result: body(&calls[0].id),
            },
            Some(Effect::Summarise(request)) => return (run, request),
            other => panic!("unexpected {other:?}"),
        };
    }
}

fn answer(faux: &mut FauxProvider, request: &Request) -> Message {
    let Some(Event::Done(message)) = faux.respond(request).into_iter().last() else {
        panic!("faux ends with done")
    };
    message
}

#[test]
fn abort_during_a_summary_ends_the_run_with_no_summary() {
    let mut faux = FauxProvider::new(vec![talk("r1"), talk("r2"), Script::text("late")]);
    let (mut run, summary) = until_summary(&mut faux);
    let mut out = Vec::new();
    run.step(Input::Abort, &mut out);
    assert_eq!(out, [Effect::CancelModel]);
    out.clear();
    run.step(Input::ModelDone(answer(&mut faux, &summary)), &mut out);
    assert!(matches!(
        out.as_slice(),
        [
            Effect::Append(Entry::End(Outcome::Aborted)),
            Effect::Done(_)
        ]
    ));
    assert!(
        run.entries()
            .iter()
            .all(|entry| !matches!(entry, Entry::Summary { .. }))
    );
}

#[test]
fn a_summary_that_spends_the_budget_is_kept_and_nothing_more_is_sent() {
    let mut faux = FauxProvider::new(vec![talk("r1"), talk("r2"), Script::text("read r1")]);
    let (mut run, summary) = until_summary(&mut faux);
    let mut out = Vec::new();
    run.step(Input::Exhausted, &mut out);
    run.step(Input::ModelDone(answer(&mut faux, &summary)), &mut out);
    assert!(matches!(
        out.as_slice(),
        [
            Effect::Append(Entry::Summary { .. }),
            Effect::Append(Entry::End(Outcome::Budget)),
            Effect::Done(_)
        ]
    ));
}

#[test]
fn a_summary_stops_at_a_user_message_between_replies() {
    let reply = |id: &str| Entry::Assistant {
        parts: read(id).parts,
        stop: StopReason::ToolUse,
        usage: Default::default(),
    };
    let result = |id: &str| Entry::Result {
        call_id: id.into(),
        name: "read".into(),
        result: body(id),
        reason: None,
    };
    let user = |text: &str, origin| Entry::User {
        text: text.into(),
        origin,
    };
    let history = vec![
        user("go", Origin::Prompt),
        reply("r1"),
        result("r1"),
        user("only the blue ones", Origin::Steer),
        reply("r2"),
        result("r2"),
        reply("r3"),
        result("r3"),
    ];
    let mut run = Run::new(limited(100), history);
    let mut out = Vec::new();
    run.step(Input::Prompt("go on".into()), &mut out);
    let Some(Effect::Summarise(request)) = out.last() else {
        panic!("expected a summary request, got {out:?}")
    };
    assert_eq!(request.messages.len(), 4, "go, r1 and its result, the ask");
    assert_eq!(request.messages[2], cleared_result("r1"));
}

#[test]
fn without_a_limit_nothing_is_cleared() {
    let (driver, _) = reads(u32::MAX, no_summaries());
    assert!(cleared(&driver).is_empty());
    assert!(driver.summaries.is_empty());
    assert!(bodies(&driver.requests[3]).iter().all(|(_, gone)| !gone));
}
