//! Clearing old tool results, then summarising old replies, so a request
//! fits the context limit; a request still past it is not sent.

use crate::support;

use june_agent::{
    Config, Effect, Entry, Input, Origin, Outcome, Run, ToolEffect, ToolResult, build_request, cut,
    cut_ahead, estimate, text,
};
use june_llm::{Event, FauxProvider, Input as Wire, Message, Part, Request, Script, StopReason};
use serde_json::json;
use support::{Driver, Trigger, config, def};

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
        earlier: None,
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

/// A reply of about `tokens` that calls `read` once for each of `ids`.
fn long(ids: &[&str], tokens: usize) -> Script {
    let mut script = Script::text(&"y".repeat(tokens * 3));
    script
        .parts
        .extend(ids.iter().flat_map(|id| read(id).parts));
    script
        .parts
        .retain(|part| *part != Part::Text(String::new()));
    script
}

#[test]
fn a_summary_stops_at_a_user_message_between_replies() {
    let replies = vec![
        long(&["r1"], 1000),
        long(&["r2"], 1000),
        long(&["r3"], 1000),
        Script::text("read r1"),
        Script::text("done"),
    ];
    let mut driver = Driver::new(limited(3000), Vec::new(), replies);
    driver.tool("read", Box::new(|_| Some(ToolResult::ok("ok"))));
    let steer = Input::Steer("only the blue ones".into());
    driver.hook(Trigger::Tools(0), vec![steer]);
    driver.run_all(Input::Prompt("go".into()));
    let request = &driver.summaries[0];
    assert_eq!(request.messages.len(), 4, "go, r1 and its result, the ask");
    assert_eq!(bodies(request), [("r1", false)]);
}

#[test]
fn one_summary_stands_for_all_the_replies_it_covers() {
    let replies = vec![
        long(&["r1"], 500),
        long(&["r2", "r3"], 500),
        long(&["r4"], 2000),
        Script::text("read three"),
        Script::text("done"),
    ];
    let mut driver = Driver::new(limited(3000), Vec::new(), replies);
    driver.tool("read", Box::new(|_| Some(ToolResult::ok("ok"))));
    driver.run_all(Input::Prompt("go".into()));
    let covered = ["r1", "r2", "r3"].map(str::to_owned).to_vec();
    let text = "read three".to_owned();
    let summary = Entry::Summary {
        text,
        call_ids: covered,
    };
    assert!(driver.run.entries().contains(&summary));
    assert_eq!(
        bodies(&driver.summaries[0]),
        [("r1", false), ("r2", false), ("r3", false)]
    );
    let last = driver.requests.last().unwrap();
    assert_eq!(last.messages[0], Wire::User("go".into()));
    let note = format!("{}read three", text::SUMMARY);
    assert_eq!(last.messages[1], Wire::User(note), "it stands once");
    assert_eq!(bodies(last), [("r4", false)]);
    assert_eq!(last.messages.len(), 4);
}

#[test]
fn a_request_exactly_at_the_limit_is_sent_as_it_is() {
    let (whole, _) = reads(u32::MAX, no_summaries());
    let size = estimate(&whole.requests[3]);
    let (driver, _) = reads(size, no_summaries());
    assert_eq!(driver.requests, whole.requests);
    let (driver, _) = reads(size - 1, no_summaries());
    assert_eq!(cleared(&driver), [["r1"]]);

    let config = limited(estimate(&whole.requests[0]));
    let mut driver = Driver::new(config, Vec::new(), vec![Script::text("done")]);
    driver.run_all(Input::Prompt("go".into()));
    assert_eq!(driver.end.unwrap().outcome, Outcome::Answered);
}

#[test]
fn without_a_limit_nothing_is_cleared() {
    let (driver, _) = reads(u32::MAX, no_summaries());
    assert!(cleared(&driver).is_empty());
    assert!(driver.summaries.is_empty());
    assert!(bodies(&driver.requests[3]).iter().all(|(_, gone)| !gone));
}

/// `count` finished exchanges, each of about 200 tokens.
fn talked(count: usize) -> Vec<Entry> {
    let exchange = |n: usize| {
        [
            Entry::User {
                text: format!("question {n} {}", "q".repeat(285)),
                origin: Origin::Prompt,
            },
            Entry::Assistant {
                parts: vec![Part::Text(format!("answer {n} {}", "a".repeat(285)))],
                stop: StopReason::Stop,
                usage: Default::default(),
            },
            Entry::End(Outcome::Answered),
        ]
    };
    (0..count).flat_map(exchange).collect()
}

/// What the person's first message in `request` says.
fn first(request: &Request) -> &str {
    match &request.messages[0] {
        Wire::User(text) => text,
        other => panic!("a request begins with the person, not {other:?}"),
    }
}

#[test]
fn a_long_conversation_goes_on_without_its_oldest_exchanges() {
    let config = limited(2000);
    let mut driver = Driver::new(config.clone(), talked(30), vec![Script::text("done")]);
    driver.run_all(Input::Prompt("and now?".into()));
    assert_eq!(driver.end.as_ref().unwrap().outcome, Outcome::Answered);
    assert!(driver.summaries.is_empty(), "no model call is spent on it");
    let request = &driver.requests[0];
    assert!(estimate(request) <= 2000);
    assert!(estimate(request) > 1000, "it keeps what it has room for");
    let head = first(request);
    assert!(head.starts_with(text::LEFT_OUT), "the model is told");
    assert!(head[text::LEFT_OUT.len()..].starts_with("question "));
    let last = request.messages.last().unwrap();
    assert_eq!(*last, Wire::User("and now?".into()));
}

#[test]
fn a_summary_stands_where_the_oldest_exchanges_were_and_counts_for_the_limit() {
    let summary = "Eva comes on 14 March. ".repeat(20);
    let config = Config {
        earlier: Some(summary.clone()),
        ..limited(2000)
    };
    let entries = talked(30);
    let request = build_request(&config, &entries);
    assert!(estimate(&request) <= 2000);
    let head = first(&request);
    let rest = head.strip_prefix(text::SHORT).unwrap();
    let rest = rest.strip_prefix(&summary).unwrap();
    let rest = rest.strip_prefix(text::SHORT_ENDS).unwrap();
    assert!(rest.starts_with("question "));
    // What is not left out needs none.
    let short = build_request(&config, &talked(3));
    assert!(first(&short).starts_with("question 0"));
}

#[test]
fn a_summary_made_now_covers_what_a_next_exchange_pushes_out() {
    let config = limited(2000);
    for n in 1..60 {
        let ahead = cut_ahead(&config, &talked(n));
        assert!(ahead >= cut(&config, &talked(n)));
        assert!(ahead >= cut(&config, &talked(n + 1)), "after {n}");
    }
}

#[test]
fn a_conversation_that_fits_is_sent_whole() {
    let config = limited(2000);
    let entries = talked(3);
    assert_eq!(cut(&config, &entries), 0);
    assert!(first(&build_request(&config, &entries)).starts_with("question 0"));
}

#[test]
fn what_is_left_out_moves_in_steps_so_requests_keep_one_beginning() {
    let config = limited(2000);
    let cuts: Vec<usize> = (1..60).map(|n| cut(&config, &talked(n))).collect();
    assert!(cuts.is_sorted(), "nothing left out comes back: {cuts:?}");
    let mut moves = cuts.clone();
    moves.dedup();
    assert!(moves.len() > 10, "it goes on moving");
    assert!(moves.len() * 2 <= cuts.len(), "not at each one: {moves:?}");
}

#[test]
fn the_latest_message_always_stays() {
    let mut entries = talked(4);
    entries.push(Entry::User {
        text: "z".repeat(9000),
        origin: Origin::Prompt,
    });
    assert_eq!(cut(&limited(1000), &entries), entries.len() - 1);
}

/// An exchange in which June read one page of about `tokens`.
fn looked(id: &str, tokens: usize) -> Vec<Entry> {
    vec![
        Entry::User {
            text: format!("read {id}"),
            origin: Origin::Prompt,
        },
        Entry::Assistant {
            parts: read(id).parts,
            stop: StopReason::ToolUse,
            usage: Default::default(),
        },
        Entry::Result {
            call_id: id.into(),
            name: "read".into(),
            result: ToolResult::ok(&"x".repeat(tokens * 3)),
            reason: None,
        },
        Entry::Assistant {
            parts: vec![Part::Text(format!("{id} is read"))],
            stop: StopReason::Stop,
            usage: Default::default(),
        },
        Entry::End(Outcome::Answered),
    ]
}

#[test]
fn old_results_go_before_any_words_do() {
    let history = [looked("r1", 1400), talked(3)].concat();
    let mut driver = Driver::new(limited(2000), history, vec![Script::text("done")]);
    driver.run_all(Input::Prompt("and now?".into()));
    assert_eq!(cleared(&driver), [["r1"]]);
    assert_eq!(first(&driver.requests[0]), "read r1", "no words are lost");
}

#[test]
fn what_this_run_read_outlives_the_oldest_exchanges() {
    let replies = vec![read("n1"), read("n2"), Script::text("done")];
    let mut driver = Driver::new(limited(2000), talked(30), replies);
    let page = ToolResult::ok(&"x".repeat(1500));
    driver.tool("read", Box::new(move |_| Some(page.clone())));
    driver.run_all(Input::Prompt("and now?".into()));
    assert!(cleared(&driver).is_empty());
    let last = driver.requests.last().unwrap();
    assert_eq!(bodies(last), [("n1", false), ("n2", false)]);
    assert!(estimate(last) <= 2000);
    assert_eq!(driver.end.unwrap().outcome, Outcome::Answered);
}
