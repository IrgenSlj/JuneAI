//! What a client sees of a journal: committed records become protocol
//! events anchored to the records that made them.

use std::collections::BTreeMap;

use june_agent::{Call, Entry, Origin, Outcome as RunOutcome, ToolResult};
use june_harness::prompt::PromptId;
use june_harness::task::{Approval, Commit, Loaded, Open, Outcome, Record, resume};
use june_llm::{Part, StopReason, Usage};
use june_protocol::{Cue, Event, EventBody, Item, ItemKind, ItemStatus, ThreadId, WaitingOn};
use june_runtime::Projection;
use june_runtime::record::{decode, encode};
use serde_json::json;

const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.jsonl");
const V1_EVENTS: &str = include_str!("../../../../tests/fixtures/journal/v1.events.jsonl");
/// The low half of a record's cue seq.
const CUE: u64 = (1 << 31) - 1;

fn project(records: &[Record]) -> Vec<Event> {
    let mut projection = Projection::new(ThreadId::from("t1"));
    let mut out = Vec::new();
    for record in records {
        projection.record(record, &mut out);
    }
    out
}

/// What a client holds after applying events in order.
#[derive(Debug, Default, PartialEq)]
struct Client {
    items: BTreeMap<String, Item>,
    cue: Option<Cue>,
}

fn client<'a>(events: impl IntoIterator<Item = &'a Event>) -> Client {
    let mut held = Client::default();
    for event in events {
        match &event.body {
            EventBody::Upsert { item } => {
                held.items.insert(item.id.0.clone(), item.clone());
            }
            EventBody::Append { item, text } => {
                let item = held.items.get_mut(&item.0).expect("a held item");
                let ItemKind::AssistantText { text: shown } = &mut item.kind else {
                    panic!("text streams onto a reply");
                };
                shown.push_str(text);
            }
            EventBody::Remove { item } => {
                held.items.remove(&item.0).expect("a held item");
            }
            EventBody::Cue { cue } => held.cue = Some(cue.clone()),
            other => panic!("unexpected {other:?}"),
        }
    }
    held
}

fn started(request: &str) -> Record {
    Record::Started {
        target: "day".into(),
        prompt_id: PromptId::parse(&"0123456789abcdef".repeat(4)).unwrap(),
        variables: BTreeMap::new(),
        request: Some(request.into()),
        loaded: None,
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
            EventBody::Cue { cue } => format!("cue {cue:?}"),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        shown,
        [
            "1.0 turn 1 Done user What is on today?",
            "cue Thinking",
            "2.0 turn 1 Done call events.0 calendar.list",
            "cue Working { tools: 1 }",
            "3.0 turn 1 Done result events.0 2 events",
            "cue Thinking",
            "5.0 turn 1 Done thinking Check the times.",
            "5.1 turn 1 Done reply Let me look.",
            "5.2 turn 1 Done call c1 agenda_list",
            "cue Working { tools: 1 }",
            "7.0 turn 1 Done result c1 A review at ten, a call at four.",
            "cue Thinking",
            "8.0 turn 1 Done user Only the morning.",
            "9.0 turn 1 Done reply A review at ten.",
            "cue Idle",
            "12.0 turn 12 Done user And tomorrow?",
            "cue Thinking",
            "13.0 turn 12 Done reply Nothing yet.",
        ],
        "the prompt June composed stays out"
    );
    let seqs: Vec<u64> = events.iter().map(|event| event.seq.0).collect();
    assert_eq!(
        seqs[6..10],
        [5 << 32, 5 << 32 | 1, 5 << 32 | 2, 5 << 32 | CUE]
    );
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
            client(seen.iter().chain(missed)),
            client(&whole),
            "cut at {cut}"
        );
    }
}

#[test]
fn a_task_cues_what_it_is_doing_and_how_it_ended() {
    let call = |id: &str| Part::ToolCall {
        id: id.into(),
        name: "notes_search".into(),
        arguments: json!({}),
        malformed: None,
    };
    let answer = |id: &str| {
        Record::Run(Entry::Result {
            call_id: id.into(),
            name: "notes_search".into(),
            result: result("1 note"),
            reason: None,
        })
    };
    let approval = Approval {
        call_id: "c3".into(),
        proposal: "p1".into(),
        target: "week".into(),
        revision: 4,
    };
    let records = [
        started("Plan my week."),
        reply(vec![call("c1"), call("c2")], StopReason::ToolUse),
        Record::Run(Entry::Dispatched {
            call_ids: vec!["c1".into(), "c2".into()],
        }),
        answer("c1"),
        answer("c2"),
        reply(
            vec![Part::Text("Moved the review.".into())],
            StopReason::Stop,
        ),
        Record::Run(Entry::End(RunOutcome::Answered)),
        Record::Parked(approval),
        Record::Decided { approved: false },
        Record::End(Outcome::Open(Open::Declined)),
        started("Again."),
        Record::Checked {
            check: "cites-results".into(),
            passed: true,
        },
        Record::Checked {
            check: "keeps-free-evenings".into(),
            passed: false,
        },
        Record::End(Outcome::Open(Open::Checks(vec![
            "keeps-free-evenings".into(),
        ]))),
    ];
    let cues: Vec<(u64, Cue)> = project(&records)
        .into_iter()
        .filter_map(|event| match event.body {
            EventBody::Cue { cue } => Some((event.seq.0 >> 32, cue)),
            _ => None,
        })
        .collect();
    let error = Cue::Error {
        code: "checks".into(),
    };
    let person = Cue::Waiting {
        on: WaitingOn::Person,
    };
    assert_eq!(
        cues,
        [
            (1, Cue::Thinking),
            (2, Cue::Working { tools: 2 }),
            (4, Cue::Working { tools: 1 }),
            (5, Cue::Thinking),
            (8, person),
            (9, Cue::Thinking),
            (10, Cue::Idle),
            (11, Cue::Thinking),
            (12, Cue::Passed),
            (14, error),
        ],
        "a declined preview settles; a passing check is a moment and failed checks leave an error"
    );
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
        let live = &client(&events).items["2.live"];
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
        assert_eq!(client(&events), client(&committed));
    }
}

/// The outbox ids and summaries a client shows after `records`.
#[test]
fn a_withdrawn_reply_is_taken_away_and_the_next_one_stands() {
    let said = |text: &str| reply(vec![Part::Text(text.into())], StopReason::Stop);
    let events = project(&[
        started("How long do I boil an egg?"),
        said("I have no tool for that."),
        Record::Run(Entry::Withdrawn),
        said("About eight minutes."),
    ]);
    assert!(events.is_sorted_by_key(|event| event.seq.0));
    let shows: Vec<String> = client(&events).items.values().map(shown).collect();
    let read = shows.join("\n");
    assert!(read.contains("About eight minutes."), "{read}");
    assert!(!read.contains("no tool"), "{read}");
    assert_eq!(shows.len(), 2, "{read}");
}

fn outbox(records: &[Record]) -> Vec<(String, String)> {
    let held = client(&project(records));
    let held = held.items.into_values().filter_map(|item| match item.kind {
        ItemKind::Held {
            outbox, summary, ..
        } => Some((outbox.0, summary)),
        _ => None,
    });
    held.collect()
}

#[test]
fn a_preview_stays_in_the_outbox_until_it_is_decided() {
    let approval = Approval {
        call_id: "c1".into(),
        proposal: "p1".into(),
        target: "week".into(),
        revision: 4,
    };
    let result = Record::Run(Entry::Result {
        call_id: "c1".into(),
        name: "notes_edit".into(),
        result: result("Move the review to Friday."),
        reason: None,
    });
    let mut records = vec![
        started("Plan my week."),
        result,
        Record::Parked(approval.clone()),
    ];
    let waiting = [("3".to_owned(), "Move the review to Friday.".to_owned())];
    assert_eq!(outbox(&records), waiting);
    // A restart keeps it there, and the eye still waits.
    records.extend(resume(&records));
    assert_eq!(outbox(&records), waiting);
    let person = Cue::Waiting {
        on: WaitingOn::Person,
    };
    assert_eq!(client(&project(&records)).cue, Some(person.clone()));

    // So does another question, whether June answers it or not.
    let mut later = records.clone();
    later.push(started("What day is it?"));
    assert_eq!(outbox(&later), waiting);
    assert_eq!(client(&project(&later)).cue, Some(Cue::Thinking));
    later.push(Record::End(Outcome::Complete));
    assert_eq!(client(&project(&later)).cue, Some(person));
    for decision in [
        Record::Decided { approved: true },
        Record::Committed(Commit::Done { revision: 5 }),
        Record::End(Outcome::Open(Open::Declined)),
    ] {
        let mut decided = later.clone();
        decided.extend([Record::Reopened { preview: 3 }, decision]);
        assert!(outbox(&decided).is_empty());
    }

    let reopened = Record::Reopened { preview: 3 };
    records.extend([reopened.clone(), Record::Decided { approved: true }]);
    assert!(outbox(&records).is_empty());
    // The host's answer was lost: the person must look again.
    records.extend(resume(&records));
    assert_eq!(outbox(&records), waiting);
    let unsettled = Cue::Error {
        code: "unsettled".into(),
    };
    assert_eq!(client(&project(&records)).cue, Some(unsettled));
    records.extend([reopened, Record::Committed(Commit::Done { revision: 5 })]);
    assert!(outbox(&records).is_empty());
}

#[test]
fn a_calls_result_is_done_only_once_its_change_is() {
    let approval = Approval {
        call_id: "c1".into(),
        proposal: "p1".into(),
        target: "week".into(),
        revision: 4,
    };
    let state = |records: &[Record]| {
        let items = client(&project(records)).items.into_values();
        let mut results = items.filter(|item| matches!(item.kind, ItemKind::ToolResult { .. }));
        let result = results.next().expect("one result");
        assert!(results.next().is_none(), "the same item, changed");
        result.status
    };
    let mut records = vec![
        started("Plan my week."),
        Record::Run(Entry::Result {
            call_id: "c1".into(),
            name: "notes_edit".into(),
            result: result("Move the review to Friday."),
            reason: None,
        }),
        Record::Parked(approval.clone()),
    ];
    assert_eq!(state(&records), ItemStatus::Waiting);
    records.extend(resume(&records));
    records.extend([started("What day is it?"), Record::End(Outcome::Complete)]);
    assert_eq!(state(&records), ItemStatus::Waiting, "through later tasks");

    let approved = Record::Decided { approved: true };
    let done = Record::Committed(Commit::Done { revision: 5 });
    let stale = Record::Committed(Commit::Stale { revision: 6 });
    let refused = Record::Committed(Commit::Refused { code: "no".into() });
    let declined = Record::Decided { approved: false };
    for (decision, expected) in [
        (vec![approved.clone()], ItemStatus::Streaming),
        (vec![approved.clone(), done.clone()], ItemStatus::Done),
        (
            vec![approved.clone(), done, Record::End(Outcome::Complete)],
            ItemStatus::Done,
        ),
        (vec![approved.clone(), stale], ItemStatus::Dropped),
        (vec![approved.clone(), refused], ItemStatus::Dropped),
        (
            vec![
                approved,
                Record::End(Outcome::Open(Open::Unsettled(approval))),
            ],
            ItemStatus::Waiting,
        ),
        (
            vec![declined, Record::End(Outcome::Open(Open::Declined))],
            ItemStatus::Dropped,
        ),
    ] {
        let mut records = records.clone();
        records.push(Record::Reopened { preview: 3 });
        records.extend(decision.clone());
        assert_eq!(state(&records), expected, "{decision:?}");
    }
}

#[test]
fn a_journal_cut_during_a_call_shows_it_interrupted() {
    let records = conversation();
    for (cut, call) in [(2, "events.0"), (6, "c1")] {
        let mut journal = records[..cut].to_vec();
        journal.extend(resume(&journal));
        let held = client(&project(&journal));
        let result = held
            .items
            .values()
            .find(
                |item| matches!(&item.kind, ItemKind::ToolResult { call: id, .. } if id.0 == call),
            )
            .unwrap();
        assert_eq!(result.status, ItemStatus::Interrupted, "{call}");
        let interrupted = Cue::Error {
            code: "interrupted".into(),
        };
        assert_eq!(held.cue, Some(interrupted), "{call}");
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

#[test]
fn the_start_says_what_was_offered_and_whose_the_first_calls_are() {
    let call = |id: &str| {
        let part = Part::ToolCall {
            id: id.into(),
            name: "about_june".into(),
            arguments: json!({}),
            malformed: None,
        };
        reply(vec![part], StopReason::ToolUse)
    };
    let mut begun = started("Which model are you?");
    let Record::Started { loaded, .. } = &mut begun else {
        unreachable!()
    };
    *loaded = Some(Loaded {
        nodes: vec!["june".into(), "chat".into()],
        tools: vec!["about_june".into()],
        looks: true,
    });
    let mut line = Vec::new();
    encode(&begun, &mut line);
    assert_eq!(decode(line.trim_ascii_end()).unwrap(), begun);
    let items: Vec<Item> = client(&project(&[begun, call("a"), call("b")]))
        .items
        .into_values()
        .collect();
    let ItemKind::RunSpec { nodes, eager, .. } = &items[1].kind else {
        panic!("{items:?}")
    };
    assert_eq!(
        (nodes.len(), &eager[..]),
        (2, &["about_june".to_owned()][..])
    );
    let own = |item: &Item| matches!(item.kind, ItemKind::ToolCall { own: true, .. });
    assert!(own(&items[2]) && !own(&items[3]), "June looks once");
}

#[test]
fn a_waiting_call_can_be_changed_and_then_tells_both() {
    let theirs = json!({"to": "eva", "text": "at six"});
    let mine = json!({"to": "eva", "text": "at seven"});
    let call = |target: &str, proposal: String| Approval {
        call_id: "c1".into(),
        proposal,
        target: target.into(),
        revision: 0,
    };
    let result = Record::Run(Entry::Result {
        call_id: "c1".into(),
        name: "send".into(),
        result: ToolResult::ok("For approval: send\ntext: \"at six\"\nto: \"eva\""),
        reason: None,
    });
    let held = |records: &[Record]| {
        let items = client(&project(records)).items.into_values();
        let mut held = items.filter_map(|item| match item.kind {
            ItemKind::Held {
                summary, arguments, ..
            } => Some((summary, arguments)),
            _ => None,
        });
        held.next()
    };
    let approval = call("send", theirs.to_string());
    let awaiting = Record::End(Outcome::Open(Open::Awaiting(approval.clone())));
    let mut records = vec![
        started("Tell Eva."),
        result.clone(),
        Record::Parked(approval),
        awaiting,
    ];
    assert_eq!(held(&records).unwrap().1, Some(theirs));

    // June stopped after the change was kept: it waits as changed.
    records.push(Record::Reopened { preview: 3 });
    records.push(Record::Changed {
        proposal: mine.to_string(),
    });
    let (summary, arguments) = held(&records).unwrap();
    assert_eq!(
        summary,
        "For approval: send\ntext: \"at seven\"\nto: \"eva\""
    );
    assert_eq!(arguments, Some(mine));
    records.push(Record::Decided { approved: true });
    records.push(Record::Committed(Commit::Done { revision: 1 }));
    assert_eq!(held(&records), None);
    let told: Vec<serde_json::Value> = client(&project(&records))
        .items
        .into_values()
        .filter_map(|item| match item.kind {
            ItemKind::ToolResult { details, .. } => details,
            _ => None,
        })
        .collect();
    let both = r#"you changed text from "at six" to "at seven""#;
    assert_eq!(told, [json!({ "said": both })]);

    // The handle of a host's preview is nothing to edit.
    let sheet = call("sheet:week", "{\"plan\":1}".to_owned());
    let records = [started("Plan."), result, Record::Parked(sheet)];
    assert_eq!(held(&records).unwrap().1, None);
}
