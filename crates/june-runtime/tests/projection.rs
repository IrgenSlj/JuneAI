//! What a client sees of a journal: committed records become protocol
//! events anchored to the records that made them.

use std::collections::BTreeMap;

use june_agent::{Call, Entry, Origin, Outcome as RunOutcome, ToolResult};
use june_harness::prompt::PromptId;
use june_harness::task::{Outcome, Record, resume};
use june_llm::{Part, StopReason, Usage};
use june_protocol::{Event, EventBody, Item, ItemKind, ItemStatus, ThreadId};
use june_runtime::Projection;
use june_runtime::record::decode;
use serde_json::json;

const V1: &str = include_str!("../../../tests/fixtures/journal/v1.jsonl");
const V1_EVENTS: &str = include_str!("../../../tests/fixtures/journal/v1.events.jsonl");

fn project(records: &[Record]) -> Vec<Event> {
    let mut projection = Projection::new(ThreadId::from("t1"));
    let mut out = Vec::new();
    for record in records {
        projection.record(record, &mut out);
    }
    out
}

/// The items a client holds after applying `events` in order.
fn apply<'a>(events: impl IntoIterator<Item = &'a Event>) -> BTreeMap<String, Item> {
    let mut items = BTreeMap::new();
    for event in events {
        let EventBody::Upsert { item } = &event.body else {
            panic!("only upserts are committed");
        };
        items.insert(item.id.0.clone(), item.clone());
    }
    items
}

fn started(request: &str) -> Record {
    Record::Started {
        target: "day".into(),
        prompt_id: PromptId::parse(&"0123456789abcdef".repeat(4)).unwrap(),
        variables: BTreeMap::new(),
        request: Some(request.into()),
    }
}

fn reply(parts: Vec<Part>, stop: StopReason) -> Record {
    Record::Run(Entry::Assistant {
        parts,
        stop,
        usage: Usage::default(),
    })
}

fn result(content: &str) -> ToolResult {
    ToolResult {
        content: content.into(),
        is_error: false,
        details: Some(json!({"card": "events"})),
        structured: None,
        terminate: false,
    }
}

/// Two tasks: the first reads the calendar in a data step, then its run
/// calls a tool, is steered and answers; the second asks a follow-up.
fn conversation() -> Vec<Record> {
    let list = |id: &str| Call {
        id: id.into(),
        name: "calendar.list".into(),
        arguments: json!({"day": "2026-12-16"}),
    };
    vec![
        started("What is on today?"),
        Record::Dispatched {
            step: "events".into(),
            calls: vec![list("events.0")],
        },
        Record::Result {
            call_id: "events.0".into(),
            result: result("2 events"),
            reason: None,
        },
        Record::Run(Entry::User {
            text: "What is on today?\n\n<events>\n2\n</events>".into(),
            origin: Origin::Prompt,
        }),
        reply(
            vec![
                Part::Thinking {
                    text: "Check the times.".into(),
                    signature: None,
                },
                Part::Text("Let me look.".into()),
                Part::ToolCall {
                    id: "c1".into(),
                    name: "agenda_list".into(),
                    arguments: json!({"day": "2026-12-16"}),
                    malformed: None,
                },
            ],
            StopReason::ToolUse,
        ),
        Record::Run(Entry::Dispatched {
            call_ids: vec!["c1".into()],
        }),
        Record::Run(Entry::Result {
            call_id: "c1".into(),
            name: "agenda_list".into(),
            result: result("A review at ten, a call at four."),
            reason: None,
        }),
        Record::Run(Entry::User {
            text: "Only the morning.".into(),
            origin: Origin::Steer,
        }),
        reply(
            vec![Part::Text("A review at ten.".into())],
            StopReason::Stop,
        ),
        Record::Run(Entry::End(RunOutcome::Answered)),
        Record::End(Outcome::Complete),
        started("And tomorrow?"),
        reply(vec![Part::Text("Nothing yet.".into())], StopReason::Stop),
    ]
}

fn shown(item: &Item) -> String {
    let kind = match &item.kind {
        ItemKind::UserText { text } => format!("user {text}"),
        ItemKind::AssistantText { text } => format!("reply {text}"),
        ItemKind::Thinking { text } => format!("thinking {}", text.as_deref().unwrap_or("-")),
        ItemKind::ToolCall { call, name, .. } => format!("call {} {name}", call.0),
        ItemKind::ToolResult { call, text, .. } => format!("result {} {text}", call.0),
        other => format!("{other:?}"),
    };
    let turn = item.turn.as_ref().map_or("-", |turn| &turn.0);
    format!("{} turn {turn} {:?} {kind}", item.id.0, item.status)
}

#[test]
fn a_conversation_projects_to_the_items_a_client_shows() {
    let events = project(&conversation());
    let shown: Vec<String> = events
        .iter()
        .map(|event| match &event.body {
            EventBody::Upsert { item } => shown(item),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        shown,
        [
            "1.0 turn 1 Done user What is on today?",
            "2.0 turn 1 Done call events.0 calendar.list",
            "3.0 turn 1 Done result events.0 2 events",
            "5.0 turn 1 Done thinking Check the times.",
            "5.1 turn 1 Done reply Let me look.",
            "5.2 turn 1 Done call c1 agenda_list",
            "7.0 turn 1 Done result c1 A review at ten, a call at four.",
            "8.0 turn 1 Done user Only the morning.",
            "9.0 turn 1 Done reply A review at ten.",
            "12.0 turn 12 Done user And tomorrow?",
            "13.0 turn 12 Done reply Nothing yet.",
        ],
        "the prompt June composed stays out"
    );
    let seqs: Vec<u64> = events.iter().map(|event| event.seq.0).collect();
    assert_eq!(seqs[3..6], [5 << 32, 5 << 32 | 1, 5 << 32 | 2]);
    assert!(seqs.windows(2).all(|pair| pair[0] < pair[1]), "seq rises");
}

#[test]
fn every_prefix_projects_to_a_prefix_and_resumes_after_its_last_seq() {
    let records = conversation();
    let whole = project(&records);
    for cut in 0..=records.len() {
        let seen = project(&records[..cut]);
        assert_eq!(seen, whole[..seen.len()], "cut at {cut}");
        let last = seen.last().map_or(0, |event| event.seq.0);
        let missed = whole.iter().filter(|event| event.seq.0 > last);
        assert_eq!(
            apply(seen.iter().chain(missed)),
            apply(&whole),
            "cut at {cut}"
        );
    }
}

#[test]
fn a_live_reply_sorts_between_records_and_leaves_only_what_commits() {
    let request = started("What is due?");
    let aborted = reply(vec![Part::Text("Noth".into())], StopReason::Aborted);
    let thinking = Part::Thinking {
        text: "Look.".into(),
        signature: None,
    };
    let answered = reply(
        vec![thinking, Part::Text("Nothing is due.".into())],
        StopReason::Stop,
    );
    // The reply commits whole, cut short or not at all.
    for next in [answered, aborted, Record::End(Outcome::Complete)] {
        let mut projection = Projection::new(ThreadId::from("t1"));
        let mut events = Vec::new();
        projection.record(&request, &mut events);
        events.push(projection.live(1, "Noth".into()));
        events.push(projection.append(2, "ing".into()));
        let live = &held(&events)["2.live"];
        assert_eq!(live.status, ItemStatus::Streaming);
        assert_eq!(live.turn, Some(june_protocol::TurnId("1".into())));
        assert_eq!(
            live.kind,
            ItemKind::AssistantText {
                text: "Nothing".into()
            }
        );
        let live: Vec<_> = events[events.len() - 2..].iter().map(|e| e.seq.0).collect();
        let versions: Vec<_> = live.iter().map(|&s| Projection::live_version(s)).collect();
        assert_eq!(versions, [Some((1, 1)), Some((1, 2))]);
        assert_eq!(Projection::live_version(events[0].seq.0), None);
        events.push(projection.settle());
        assert_eq!(Projection::live_version(events.last().unwrap().seq.0), None);
        projection.record(&next, &mut events);
        assert!(events.windows(2).all(|pair| pair[0].seq < pair[1].seq));
        let committed = project(&[request.clone(), next]);
        assert_eq!(held(&events), apply(&committed));
    }
}

/// The items a client holds after applying `events`, live ones included.
fn held(events: &[Event]) -> BTreeMap<String, Item> {
    let mut items: BTreeMap<String, Item> = BTreeMap::new();
    for event in events {
        match &event.body {
            EventBody::Upsert { item } => {
                items.insert(item.id.0.clone(), item.clone());
            }
            EventBody::Append { item, text } => {
                let held = items.get_mut(&item.0).expect("a held item");
                let ItemKind::AssistantText { text: shown } = &mut held.kind else {
                    panic!("text streams onto a reply");
                };
                shown.push_str(text);
            }
            EventBody::Remove { item } => {
                items.remove(&item.0).expect("a held item");
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    items
}

#[test]
fn a_journal_cut_during_a_call_shows_it_interrupted() {
    let records = conversation();
    for (cut, call) in [(2, "events.0"), (6, "c1")] {
        let mut journal = records[..cut].to_vec();
        journal.extend(resume(&journal));
        let items = apply(&project(&journal));
        let result = items
            .values()
            .find(
                |item| matches!(&item.kind, ItemKind::ToolResult { call: id, .. } if id.0 == call),
            )
            .unwrap();
        assert_eq!(result.status, ItemStatus::Interrupted, "{call}");
    }
}

#[test]
fn the_format_1_fixture_projects_to_its_pinned_events() {
    let records: Vec<Record> = V1
        .lines()
        .map(|line| decode(line.as_bytes()).unwrap())
        .collect();
    let mut lines = String::new();
    for event in project(&records) {
        lines.push_str(&serde_json::to_string(&event).unwrap());
        lines.push('\n');
    }
    assert_eq!(lines, V1_EVENTS);
    for line in V1_EVENTS.lines() {
        let event: Event = serde_json::from_str(line).unwrap();
        assert_eq!(
            serde_json::to_string(&event).unwrap(),
            line,
            "a client reads it back"
        );
    }
}
