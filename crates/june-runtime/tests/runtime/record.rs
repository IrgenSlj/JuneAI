//! The journal format. `tests/fixtures/journal/v1.jsonl` holds every shape
//! a record can take; journals on disk depend on these bytes.

use std::collections::BTreeMap;

use june_agent::{Call, Entry, Origin, Outcome as RunOutcome, Reason, ToolResult};
use june_harness::prompt::PromptId;
use june_harness::task::{Approval, Commit, Limit, Open, Outcome, Record, Remote, Scope};
use june_llm::{Failure, Part, StopReason, Usage};
use june_runtime::record::{decode, encode};
use serde_json::{Value, json};

const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.jsonl");

fn s(text: &str) -> String {
    text.to_owned()
}

fn every_shape() -> Vec<Record> {
    let digest = PromptId::parse(&"0123456789abcdef".repeat(4)).unwrap();
    let call = |id: &str, to: &str| Call {
        id: s(id),
        name: s("calendar.list"),
        arguments: json!({"from": "2026-12-15", "to": to}),
    };
    let mut records = vec![
        Record::Started {
            target: s("morning-brief"),
            prompt_id: digest.clone(),
            variables: BTreeMap::from([
                (s("home_city"), json!("Lisbon")),
                (s("today"), json!("2026-12-15")),
            ]),
            request: Some(s("What is on today?")),
            loaded: None,
        },
        Record::Started {
            target: s("week-planning"),
            prompt_id: digest,
            variables: BTreeMap::new(),
            request: None,
            loaded: None,
        },
        Record::Dispatched {
            step: s("events"),
            calls: vec![
                call("events.0", "2026-12-16"),
                call("events.1", "2026-12-17"),
            ],
        },
        Record::Result {
            call_id: s("events.0"),
            result: ToolResult {
                content: s("2 events"),
                is_error: false,
                details: Some(json!({"card": "events"})),
                structured: Some(json!([{"id": "e1"}, 0.1, 1.0715660391465826e-75])),
                terminate: true,
            },
            reason: None,
        },
    ];
    for reason in [
        Reason::Rejected,
        Reason::NotRun,
        Reason::Aborted,
        Reason::Interrupted,
    ] {
        records.push(Record::Result {
            call_id: s("events.1"),
            result: ToolResult::error("not run"),
            reason: Some(reason),
        });
    }
    for origin in [Origin::Prompt, Origin::Steer, Origin::FollowUp] {
        records.push(Record::Run(Entry::User {
            text: s("Plan my week."),
            origin,
        }));
    }
    records.push(Record::Run(Entry::Assistant {
        parts: vec![
            Part::Thinking {
                text: s("Check the notes."),
                signature: Some(s("sig")),
            },
            Part::Thinking {
                text: s("Then the calendar."),
                signature: None,
            },
            Part::RedactedThinking(s("opaque")),
            Part::Text(s("Looking.")),
            Part::ToolCall {
                id: s("call_1"),
                name: s("notes.search"),
                arguments: json!({"query": "week"}),
                malformed: None,
            },
            Part::ToolCall {
                id: s("call_2"),
                name: s("notes.search"),
                arguments: json!({}),
                malformed: Some(s("{\"query\":")),
            },
        ],
        stop: StopReason::ToolUse,
        usage: Usage {
            input_tokens: Some(1200),
            output_tokens: Some(80),
            cache_read_tokens: Some(1000),
            cache_write_tokens: Some(0),
        },
    }));
    for stop in [
        StopReason::Stop,
        StopReason::Length,
        StopReason::Refusal,
        StopReason::Error,
        StopReason::Aborted,
    ] {
        records.push(Record::Run(Entry::Assistant {
            parts: vec![Part::Text(s("Done."))],
            stop,
            usage: Usage::default(),
        }));
    }
    records.push(Record::Run(Entry::Dispatched {
        call_ids: vec![s("call_1"), s("call_2")],
    }));
    records.push(Record::Run(Entry::Result {
        call_id: s("call_1"),
        name: s("notes.search"),
        result: ToolResult {
            structured: Some(Value::Null),
            ..ToolResult::ok("3 notes")
        },
        reason: None,
    }));
    records.push(Record::Run(Entry::Result {
        call_id: s("call_2"),
        name: s("notes.search"),
        result: ToolResult::error("aborted"),
        reason: Some(Reason::Aborted),
    }));
    records.push(Record::Run(Entry::Cleared {
        call_ids: vec![s("call_1")],
    }));
    records.push(Record::Run(Entry::Summary {
        text: s("searched notes: 3 found"),
        call_ids: vec![s("call_1"), s("call_2")],
    }));
    let failures = [
        Failure::Incomplete,
        Failure::Provider(s("rate limited")),
        Failure::Malformed(s("bad frame")),
    ];
    let outcomes = [
        RunOutcome::Answered,
        RunOutcome::Cut,
        RunOutcome::Refused,
        RunOutcome::Terminated,
        RunOutcome::Budget,
        RunOutcome::Aborted,
        RunOutcome::Interrupted,
    ];
    let outcomes = outcomes.into_iter().chain(failures.map(RunOutcome::Failed));
    records.extend(outcomes.map(|outcome| Record::Run(Entry::End(outcome))));
    records.push(Record::Checked {
        check: s("cites-results"),
        passed: true,
    });
    records.push(Record::Checked {
        check: s("under-120-words"),
        passed: false,
    });
    records.push(Record::End(Outcome::Complete));
    records.push(Record::End(Outcome::Silent));
    let open = [
        Open::Checks(vec![s("cites-results"), s("under-120-words")]),
        Open::Missing {
            step: s("weather"),
            path: s("home_city"),
        },
        Open::NotArray {
            step: s("days"),
            name: s("events"),
        },
        Open::Invalid {
            step: s("events"),
            call_id: s("events.0"),
        },
        Open::Failed {
            step: s("weather"),
            call_id: s("weather"),
        },
        Open::EmptyPrompt,
        Open::Run(RunOutcome::Budget),
        Open::Budget(Limit::Turns),
        Open::Budget(Limit::Tokens),
        Open::Budget(Limit::Money),
        Open::Budget(Limit::Wall),
        Open::Unmetered,
        Open::Aborted,
        Open::Interrupted,
    ];
    records.extend(open.map(|why| Record::End(Outcome::Open(why))));
    let approval = Approval {
        call_id: s("c4"),
        proposal: s("preview-7"),
        target: s("sheet:Studio A"),
        revision: 12,
    };
    records.push(Record::Parked(approval.clone()));
    records.push(Record::Decided { approved: true });
    records.push(Record::Decided { approved: false });
    let commits = [
        Commit::Done { revision: 13 },
        Commit::Stale { revision: 14 },
        Commit::Refused {
            code: s("stale_revision"),
        },
    ];
    records.extend(commits.map(Record::Committed));
    let open = [
        Open::Declined,
        Open::Stale { revision: 14 },
        Open::Refused {
            code: s("forbidden"),
        },
        Open::Awaiting(approval.clone()),
    ];
    records.extend(open.map(|why| Record::End(Outcome::Open(why))));
    records.push(Record::Run(Entry::End(RunOutcome::Oversized)));
    records.push(Record::End(Outcome::Open(Open::Run(RunOutcome::Oversized))));
    // Added after the first release: earlier lines keep their bytes.
    let remote = Remote {
        route: s("anthropic"),
        account: s("0123456789abcdef0123456789abcdef"),
    };
    records.push(Record::Scope(Scope {
        remote: Some(remote.clone()),
        profile: None,
    }));
    records.push(Record::Scope(Scope {
        remote: Some(remote),
        profile: Some(s("study")),
    }));
    records.push(Record::Scope(Scope {
        remote: None,
        profile: Some(s("study")),
    }));
    records.push(Record::End(Outcome::Open(Open::Unsettled(approval))));
    records.push(Record::Reopened { preview: 51 });
    records.push(Record::Run(Entry::Refuted {
        text: s("Nothing was saved."),
    }));
    records.push(Record::Run(Entry::Withdrawn));
    records.push(Record::Changed {
        proposal: "{\"text\":\"theirs\"}".into(),
    });
    let empty = RunOutcome::Failed(Failure::Empty);
    records.push(Record::Run(Entry::End(empty)));
    records
}

#[test]
fn every_shape_writes_the_fixture_bytes() {
    let mut out = Vec::new();
    for record in every_shape() {
        encode(&record, &mut out);
    }
    assert_eq!(String::from_utf8(out).unwrap(), V1);
}

#[test]
fn every_fixture_line_reads_back() {
    let read: Vec<Record> = V1
        .lines()
        .map(|line| decode(line.as_bytes()).unwrap())
        .collect();
    assert_eq!(read, every_shape());
}

#[test]
fn a_line_this_build_cannot_read_is_refused_with_the_reason() {
    let refused = [
        (
            r#"{"check":"c","passed":true,"type":"checked","v":2}"#,
            "record version 2 is not supported",
        ),
        (
            r#"{"check":"c","passed":true,"type":"checked"}"#,
            "record: missing v",
        ),
        (r#"{"type":"paused","v":1}"#, "record: unknown type paused"),
        (
            r#"{"check":"c","passed":"yes","type":"checked","v":1}"#,
            "record: passed is not a boolean",
        ),
        (
            r#"{"prompt_id":"ABC","target":"t","type":"started","v":1,"variables":{}}"#,
            "record: prompt_id is not a digest",
        ),
        (
            r#"{"entry":{"origin":"shout","text":"hi","type":"user"},"type":"run","v":1}"#,
            "entry: unknown origin shout",
        ),
        (
            r#"{"entry":{"call_ids":["a",1],"type":"dispatched"},"type":"run","v":1}"#,
            "entry: call_ids holds a value that is not a string",
        ),
        (
            r#"{"account":"a","route":"r","source":"s","type":"scope","v":1}"#,
            "record: unknown field source",
        ),
        (
            r#"{"route":"r","type":"scope","v":1}"#,
            "record: missing account",
        ),
        (
            r#"{"account":"a","profile":"study","type":"scope","v":1}"#,
            "record: missing route",
        ),
        ("[1]", "record is not an object"),
        (r#"{"type":"checked""#, "not JSON: "),
    ];
    for (line, reason) in refused {
        let error = decode(line.as_bytes()).unwrap_err().to_string();
        assert!(error.starts_with(reason), "{line} gave {error}");
    }
}

#[test]
fn unknown_fields_are_ignored() {
    let line = r#"{"call_id":"c","later":1,"result":{"content":"x","details":null,"is_error":false,"terminate":false},"type":"result","v":1}"#;
    let Record::Result { result, .. } = decode(line.as_bytes()).unwrap() else {
        panic!("a result record")
    };
    assert_eq!(result.details, Some(Value::Null));
    assert_eq!(result.structured, None);
}
