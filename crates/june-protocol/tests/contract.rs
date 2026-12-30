use std::collections::BTreeMap;

use june_protocol::{
    Cue, Event, EventBody, Item, ItemId, ItemKind, ItemStatus, LeftOut, Method, ReleaseMode,
    WaitingOn,
};
use serde_json::{Value, json};

const STREAM: &str = include_str!("fixtures/stream.jsonl");

fn events() -> Vec<Event> {
    STREAM
        .lines()
        .map(|line| serde_json::from_str(line).expect(line))
        .collect()
}

#[test]
fn fixture_lines_round_trip_byte_for_byte() {
    for line in STREAM.lines() {
        let event: Event = serde_json::from_str(line).expect(line);
        assert_eq!(serde_json::to_string(&event).unwrap(), line);
    }
}

#[test]
fn applying_events_in_order_rebuilds_the_thread() {
    let mut items: BTreeMap<ItemId, Item> = BTreeMap::new();
    let mut cue = Cue::Unknown;
    let mut last = 0;
    for event in events() {
        assert!(event.seq.0 > last, "seq rises");
        last = event.seq.0;
        match event.body {
            EventBody::Upsert { item } => {
                items.insert(item.id.clone(), item);
            }
            EventBody::Append { item, text } => {
                let target = items.get_mut(&item).expect("append to a known item");
                assert_eq!(target.status, ItemStatus::Streaming);
                if let ItemKind::AssistantText { text: t } = &mut target.kind {
                    t.push_str(&text);
                }
            }
            EventBody::Remove { item } => {
                items.remove(&item).expect("remove a known item");
            }
            EventBody::Cue { cue: c } => cue = c,
            EventBody::Unknown => unreachable!("fixture has no unknown events"),
        }
    }
    assert_eq!(cue, Cue::Idle);
    assert_eq!(items.len(), 6);
    let answer = &items[&ItemId::from("i6")];
    assert_eq!(answer.status, ItemStatus::Done);
    assert_eq!(
        answer.kind,
        ItemKind::AssistantText {
            text: "Two things: a review at ten and a call at four.".into()
        }
    );
    let held = &items[&ItemId::from("i7")];
    assert!(matches!(
        held.kind,
        ItemKind::Held {
            release: ReleaseMode::Approve,
            ..
        }
    ));
}

#[test]
fn an_older_client_reads_what_a_newer_engine_adds() {
    let event: Event =
        serde_json::from_value(json!({"seq": 1, "body": {"type": "hologram", "x": 1}})).unwrap();
    assert_eq!(event.body, EventBody::Unknown);

    let item: Item = serde_json::from_value(json!({
        "id": "i1", "thread": "t1", "status": "paused", "future_field": true,
        "kind": {"type": "map_pin", "lat": 1.0}
    }))
    .unwrap();
    assert_eq!(item.status, ItemStatus::Unknown);
    assert_eq!(item.kind, ItemKind::Unknown);
    assert_eq!(item.turn, None);

    let cue: Cue = serde_json::from_value(json!({"type": "dreaming"})).unwrap();
    assert_eq!(cue, Cue::Unknown);
    let cue: Cue = serde_json::from_value(json!({"type": "waiting", "on": "weather"})).unwrap();
    assert_eq!(
        cue,
        Cue::Waiting {
            on: WaitingOn::Unknown
        }
    );
    let release: ReleaseMode = serde_json::from_value(json!("when_cheap")).unwrap();
    assert_eq!(release, ReleaseMode::Unknown);
}

#[test]
fn optional_fields_are_left_out_of_the_wire() {
    let thinking = serde_json::to_value(ItemKind::Thinking { text: None }).unwrap();
    assert_eq!(thinking, json!({"type": "thinking"}));
    let result = serde_json::to_value(ItemKind::ToolResult {
        call: "c1".into(),
        text: "ok".into(),
        is_error: false,
        details: None,
    })
    .unwrap();
    assert_eq!(result.get("details"), None::<&Value>);
}

#[test]
fn method_names_are_unique_and_parse_back() {
    let mut seen = std::collections::BTreeSet::new();
    for method in Method::ALL {
        assert!(seen.insert(method.name()), "duplicate {}", method.name());
        assert_eq!(Method::parse(method.name()), Some(method));
        let (scope, verb) = method.name().split_once('.').expect("dotted");
        assert!(!scope.is_empty() && !verb.is_empty());
    }
    assert_eq!(Method::parse("turn.launch"), None);
}

#[test]
fn a_shortened_conversation_is_told_when_more_goes_and_not_each_time() {
    let left = |withheld, shortened| LeftOut {
        withheld,
        shortened,
        summed: false,
    };
    let none = LeftOut::default();
    assert_eq!(none.words(none), None);
    let told = left(0, 4).words(none).unwrap();
    assert!(told.ends_with("June leaves out its 4 oldest exchanges"));
    let summed = LeftOut {
        summed: true,
        ..left(0, 4)
    };
    let told = summed.words(none).unwrap();
    assert!(told.ends_with("June goes by a short summary of its 4 oldest exchanges"));
    assert_eq!(left(0, 4).words(left(0, 4)), None);
    assert!(left(0, 7).words(left(0, 4)).is_some());
    assert_eq!(none.words(left(0, 4)), None);
    let both = left(1, 1).words(none).unwrap();
    assert!(both.starts_with("1 earlier exchange used another route"));
    assert!(both.ends_with(". This conversation is longer than this model can read, so June leaves out its oldest exchange"));
}

#[test]
fn an_answer_without_the_counts_says_nothing_is_left_out() {
    let read: LeftOut = serde_json::from_str(r#"{"thread":"t"}"#).unwrap();
    assert_eq!(read, LeftOut::default());
}

#[test]
fn an_error_of_the_system_is_told_without_its_number() {
    for (told, plain) in [
        ("a: No such file (os error 2)", "a: No such file"),
        ("a (os error 13), b (os error -5).", "a, b."),
        (
            "a (os error x) and (os error )",
            "a (os error x) and (os error )",
        ),
        ("nothing of it", "nothing of it"),
    ] {
        assert_eq!(june_protocol::plainly(told), plain);
    }
}
