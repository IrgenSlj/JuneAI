//! What a conversation shows: one block per message, tool call, held
//! change and notice, and the line that says what June is doing.

use june_protocol::{Cue, Event, EventBody, Item, ItemKind, ItemStatus, ReleaseMode, Seq};
use june_screen::Conversation;
use june_screen::page::{Block, Detail, Shows, ToolState, blocks, doing, is_running};
use serde_json::{Value, json};

const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.events.jsonl");

fn event(seq: u64, body: EventBody) -> Event {
    serde_json::from_value(json!({ "seq": seq, "body": serde_json::to_value(body).unwrap() }))
        .unwrap()
}

/// A conversation with `items`, each named by its place, then `cue`.
fn conversation(items: Vec<(ItemStatus, ItemKind)>, cue: Option<Cue>) -> Conversation {
    let mut conversation = Conversation::default();
    let items = items.into_iter().enumerate().map(|(n, (status, kind))| {
        let item = Item {
            id: n.to_string().as_str().into(),
            thread: "t".into(),
            turn: None,
            status,
            kind,
        };
        EventBody::Upsert { item }
    });
    for (seq, body) in (1..).zip(items.chain(cue.map(|cue| EventBody::Cue { cue }))) {
        assert!(conversation.apply(&event(seq, body)));
    }
    conversation
}

fn call(call: &str, name: &str, arguments: Value) -> (ItemStatus, ItemKind) {
    let kind = ItemKind::ToolCall {
        call: call.into(),
        name: name.into(),
        arguments,
        own: false,
    };
    (ItemStatus::Done, kind)
}

fn result(status: ItemStatus, call: &str, text: &str, error: bool) -> (ItemStatus, ItemKind) {
    let kind = ItemKind::ToolResult {
        call: call.into(),
        text: text.into(),
        is_error: error,
        details: None,
    };
    (status, kind)
}

fn shows(conversation: &Conversation) -> Vec<Shows<'_>> {
    blocks(conversation).into_iter().map(|b| b.shows).collect()
}

#[test]
fn a_call_and_its_result_are_one_block_in_the_calls_place() {
    let shown = conversation(
        vec![
            call(
                "a",
                "calendar.list",
                json!({"from": "2026-12-22", "days": 2}),
            ),
            call("b", "notes.search", json!({})),
            result(ItemStatus::Done, "b", "3 notes", false),
            result(ItemStatus::Done, "a", "no such calendar", true),
        ],
        Some(Cue::Thinking),
    );
    let blocks = blocks(&shown);
    let ids: Vec<&str> = blocks.iter().map(|b| b.id.0.as_str()).collect();
    assert_eq!(ids, ["0", "1"]);
    let [
        Block {
            shows: Shows::Tool(calendar),
            ..
        },
        Block {
            shows: Shows::Tool(notes),
            ..
        },
    ] = blocks.as_slice()
    else {
        panic!("{blocks:?}");
    };
    assert_eq!(
        (calendar.name, calendar.state),
        ("calendar.list", ToolState::Failed)
    );
    assert_eq!(calendar.asked, "days 2 · from 2026-12-22");
    assert_eq!(calendar.answer, Some("no such calendar"));
    assert_eq!((notes.name, notes.state), ("notes.search", ToolState::Done));
    assert_eq!((notes.asked.as_str(), notes.answer), ("", Some("3 notes")));
}

#[test]
fn a_call_runs_only_while_june_works() {
    let state = |cue| {
        let shown = conversation(vec![call("a", "notes.search", json!({}))], cue);
        match shows(&shown).as_slice() {
            [Shows::Tool(tool)] => tool.state,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(state(Some(Cue::Working { tools: 1 })), ToolState::Running);
    assert_eq!(state(Some(Cue::Idle)), ToolState::Unanswered);
    assert_eq!(state(None), ToolState::Unanswered);
}

#[test]
fn a_call_takes_the_state_of_its_own_result() {
    let shown = conversation(
        vec![
            call("a", "notes.search", json!({"query": "tea"})),
            result(ItemStatus::Done, "a", "1 note", false),
            call("a", "notes.search", json!({"query": "coffee"})),
            result(ItemStatus::Interrupted, "a", "not run", true),
            call("b", "mail.send", json!({})),
            result(ItemStatus::Waiting, "b", "it waits", false),
            call("d", "mail.send", json!({})),
            result(ItemStatus::Streaming, "d", "it runs", false),
            call("c", "mail.send", json!({})),
            result(ItemStatus::Dropped, "c", "it waits", false),
        ],
        None,
    );
    let tools: Vec<_> = shows(&shown)
        .into_iter()
        .map(|shows| match shows {
            Shows::Tool(tool) => (tool.answer, tool.state),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        tools,
        [
            (Some("1 note"), ToolState::Done),
            (Some("not run"), ToolState::Stopped),
            (None, ToolState::Waiting),
            (Some("it runs"), ToolState::Running),
            (Some("it waits"), ToolState::Dropped),
        ]
    );
}

#[test]
fn only_a_call_that_saved_something_can_be_taken_back() {
    let undo = json!({"file": "habits/2026.md", "line": "- walk"});
    for (details, shown) in [
        (json!({"said": "saved walk", "undo": undo}), Some(&undo)),
        (json!({"said": "read 2 entries"}), None),
    ] {
        let kind = ItemKind::ToolResult {
            call: "a".into(),
            text: "ok".into(),
            is_error: false,
            details: Some(details),
        };
        let items = vec![call("a", "x", json!({})), (ItemStatus::Done, kind)];
        match shows(&conversation(items, None)).as_slice() {
            [Shows::Tool(tool)] => assert_eq!(tool.undo, shown),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn details_say_where_a_result_came_from_and_what_a_script_used() {
    let detailed = |details| {
        let kind = ItemKind::ToolResult {
            call: "a".into(),
            text: "ok".into(),
            is_error: false,
            details: Some(details),
        };
        let shown = conversation(
            vec![call("a", "x", json!({})), (ItemStatus::Done, kind)],
            None,
        );
        match shows(&shown).as_slice() {
            [Shows::Tool(tool)] => tool.about.clone(),
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        detailed(json!({"said": "saved 2026-12-22 walk"})),
        Some("saved 2026-12-22 walk".to_owned())
    );
    assert_eq!(
        detailed(json!({"source": "mcp", "server": "home", "tool": "lights"})),
        Some("from home".to_owned())
    );
    assert_eq!(
        detailed(json!({"calls": [
            {"call": {"name": "notes.search"}, "result": {}},
            {"call": {"name": "calendar.list"}, "result": {}},
        ]})),
        Some("used notes.search, calendar.list".to_owned())
    );
    assert_eq!(detailed(json!({"calls": []})), None);
    assert_eq!(detailed(json!("odd")), None);
}

#[test]
fn what_the_person_need_not_see_shows_nothing() {
    let shown = conversation(
        vec![
            (ItemStatus::Done, ItemKind::Thinking { text: None }),
            (
                ItemStatus::Streaming,
                ItemKind::AssistantText {
                    text: String::new(),
                },
            ),
            result(ItemStatus::Done, "nowhere", "an answer to no call", false),
            (ItemStatus::Done, ItemKind::Unknown),
        ],
        None,
    );
    assert_eq!(shows(&shown), []);
}

#[test]
fn little_leaves_out_junes_steps_and_never_a_fault_or_an_undo() {
    let mut saved = result(ItemStatus::Done, "saved", "Kept.", false);
    if let ItemKind::ToolResult { details, .. } = &mut saved.1 {
        *details = Some(json!({ "undo": { "kind": "line" } }));
    }
    let thought = Some("The calendar first.".into());
    let shown = conversation(
        vec![
            (ItemStatus::Done, ItemKind::Thinking { text: thought }),
            call("read", "notes.search", json!({})),
            result(ItemStatus::Done, "read", "Two notes.", false),
            call("saved", "save_habit", json!({})),
            saved,
            call("failed", "calendar.list", json!({})),
            result(ItemStatus::Done, "failed", "No calendar.", true),
            call("held", "notes.append", json!({})),
            result(ItemStatus::Waiting, "held", "", false),
        ],
        None,
    );
    let seen = |detail: Detail| -> Vec<String> {
        let kept = shows(&shown).into_iter().filter(|one| detail.shows(one));
        kept.map(|one| match one {
            Shows::Tool(tool) => tool.name.to_owned(),
            _ => "a thought".to_owned(),
        })
        .collect()
    };
    let all = [
        "a thought",
        "notes.search",
        "save_habit",
        "calendar.list",
        "notes.append",
    ];
    assert_eq!(seen(Detail::Some), all);
    assert_eq!(seen(Detail::All), all);
    assert_eq!(seen(Detail::Little), all[2..]);
}

#[test]
fn a_detail_is_read_by_the_name_it_is_saved_under() {
    for detail in Detail::EACH {
        assert_eq!(Detail::read(detail.name()), detail);
    }
    assert_eq!(Detail::read("no such"), Detail::Some);
}

#[test]
fn a_message_a_later_task_asks_again_shows_once_if_nothing_came_between() {
    let shown = |said: &[(&str, &str)]| {
        let mut conversation = Conversation::default();
        for (n, (turn, words)) in (1..).zip(said) {
            let kind = match words.strip_prefix("> ") {
                Some(text) => ItemKind::UserText { text: text.into() },
                None => ItemKind::AssistantText {
                    text: (*words).into(),
                },
            };
            let item = Item {
                id: n.to_string().as_str().into(),
                thread: "t".into(),
                turn: Some((*turn).into()),
                status: ItemStatus::Done,
                kind,
            };
            assert!(conversation.apply(&event(n, EventBody::Upsert { item })));
        }
        blocks(&conversation).len()
    };
    let again = [("1", "> When?"), ("2", "> When?"), ("3", "> When?")];
    assert_eq!(shown(&again), 1);
    assert_eq!(shown(&[("1", "> When?"), ("1", "> When?")]), 2, "one task");
    let between = [("1", "> Yes"), ("1", "Sure"), ("2", "> Yes"), ("3", "> No")];
    assert_eq!(shown(&between), 4);
}

#[test]
fn the_line_says_what_june_does_until_her_words_come() {
    let reply = |status, text: &str| (status, ItemKind::AssistantText { text: text.into() });
    let thinking = conversation(vec![], Some(Cue::Thinking));
    assert_eq!(doing(&thinking).as_deref(), Some("Thinking"));
    assert!(is_running(&thinking));

    let speaking = conversation(
        vec![reply(ItemStatus::Streaming, "Good")],
        Some(Cue::Thinking),
    );
    assert_eq!(doing(&speaking), None, "the words themselves show it");
    assert!(is_running(&speaking));

    let empty = conversation(vec![reply(ItemStatus::Streaming, "")], Some(Cue::Thinking));
    assert_eq!(doing(&empty).as_deref(), Some("Thinking"));

    let working = |tools| doing(&conversation(vec![], Some(Cue::Working { tools })));
    assert_eq!(working(1).as_deref(), Some("Using a tool"));
    assert_eq!(working(3).as_deref(), Some("Using 3 tools"));
}

#[test]
fn a_task_that_waits_for_the_person_no_longer_runs() {
    let held = ItemKind::Held {
        outbox: "3".into(),
        summary: "Add a line to notes/tea.md".into(),
        release: ReleaseMode::Approve,
        arguments: None,
    };
    let on = june_protocol::WaitingOn::Person;
    let shown = conversation(vec![(ItemStatus::Done, held)], Some(Cue::Waiting { on }));
    let [
        Shows::Held {
            outbox, summary, ..
        },
    ] = shows(&shown)[..]
    else {
        panic!("{:?}", shows(&shown));
    };
    assert_eq!(
        (outbox.0.as_str(), summary),
        ("3", "Add a line to notes/tea.md")
    );
    assert!(!is_running(&shown));
    assert_eq!(doing(&shown), None, "the held change itself shows it");
}

#[test]
fn an_error_is_told_in_words_and_a_stop_is_not_an_error() {
    let ended = |code: &str| {
        let cue = Cue::Error { code: code.into() };
        doing(&conversation(vec![], Some(cue))).unwrap()
    };
    assert_eq!(ended("budget"), "Stopped: this task's limit is used up");
    assert_eq!(ended("a_new_code"), "Ended: a_new_code");
    assert_eq!(doing(&conversation(vec![], Some(Cue::Idle))), None);
    assert_eq!(doing(&Conversation::default()), None);
}

#[test]
fn a_failed_model_is_told_with_its_own_reason_on_one_line() {
    let why = ItemKind::Notice {
        code: "failure".into(),
        text: "What went wrong: rate limited".into(),
    };
    let failed = Cue::Error {
        code: "model_failed".into(),
    };
    let shown = conversation(vec![(ItemStatus::Done, why)], Some(failed));
    let line = "The model failed. What went wrong: rate limited";
    assert_eq!(doing(&shown).as_deref(), Some(line));
    assert_eq!(shows(&shown), [], "not told twice");
}

/// Every code the recorded journal ends with has words of its own.
#[test]
fn the_recording_shows_every_message_and_tool_once() {
    let mut shown = Conversation::default();
    let (mut most, mut last) = (0, Seq(0));
    for line in V1.lines() {
        let event: Event = serde_json::from_str(line).unwrap();
        last = event.seq;
        assert!(shown.apply(&event));
        most = most.max(blocks(&shown).len());
        if let Some(line) = doing(&shown) {
            assert!(!line.starts_with("Ended:"), "{line} at {last:?}");
        }
    }
    let count = |test: fn(&Shows<'_>) -> bool| shows(&shown).iter().filter(|s| test(s)).count();
    assert_eq!(count(|s| matches!(s, Shows::You(_))), 3);
    assert_eq!(count(|s| matches!(s, Shows::June { .. })), 6);
    assert_eq!(count(|s| matches!(s, Shows::Tool(_))), 4);
    assert_eq!(count(|s| matches!(s, Shows::Thought(_))), 2);
    assert_eq!(count(|s| matches!(s, Shows::Note(_))), 2);
    assert_eq!(count(|s| matches!(s, Shows::Held { .. })), 0, "decided");
    assert_eq!(most, 17, "the held change came and went");
    assert_eq!(shown.last(), Some(last));
}
