//! The look behind the cover: the steps of one request in order, a refusal
//! with its rule, the model's words as its own, and no key anywhere.

use june_protocol::Event;
use june_screen::Conversation;
use june_screen::steps::{Refusal, Run, State, What, count, read};
use serde_json::{Value, json};

const COVER: &str = include_str!("../../../../tests/fixtures/desk/cover.events.jsonl");
const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.events.jsonl");

fn recorded(stream: &str) -> Conversation {
    let mut conversation = Conversation::default();
    for line in stream.lines() {
        let event: Event = serde_json::from_str(line).unwrap();
        conversation.apply(&event);
    }
    conversation
}

/// A conversation of one request, from its items as `(id, status, kind)`,
/// with `cue` as June's state now.
fn made(items: &[(&str, &str, Value)], cue: Value) -> Conversation {
    let items = items.iter().map(|(id, status, kind)| {
        json!({"type": "upsert", "item": {
            "id": id, "thread": "t", "turn": "1", "status": status, "kind": kind,
        }})
    });
    let bodies = items.chain([json!({"type": "cue", "cue": cue})]);
    let events = (1..).zip(bodies).map(|(seq, body): (u64, Value)| {
        serde_json::to_string(&json!({"seq": seq, "body": body})).unwrap()
    });
    recorded(&events.collect::<Vec<_>>().join("\n"))
}

fn lines(run: &Run) -> Vec<String> {
    let line = |step: &june_screen::steps::Step| match step.words.as_str() {
        "" => step.what.name().to_owned(),
        words => format!("{}: {words}", step.what.name()),
    };
    run.steps.iter().map(line).collect()
}

#[test]
fn a_good_run_shows_each_step_in_order() {
    let day = recorded(COVER);
    assert_eq!(count(&day), 2);
    let run = read(&day, 1).unwrap();
    let asked = "What is on today, and what still waits for me?";
    assert_eq!(run.asked.as_deref(), Some(asked));
    assert_eq!(
        lines(&run),
        [
            "Rules loaded: june, chat · 5 tools offered",
            "Model asked",
            "The model wrote: The calendar for today first, then the notes that name something open.",
            "Tool called: calendar.list · from 2026-04-14 · to 2026-04-15",
            "Tool called: notes.search · query waiting for",
            "Result: calendar.list · from home-calendar: 09:30 Plumber, about the balcony tap 18:00 Parcel, at the corner shop (2 events)",
            "Result: notes.search · 2 notes: Balcony tap, Garden order",
            "Model asked",
            "Answer: The plumber comes at 09:30 and a parcel waits until 18:00. The garden order is still open.",
        ]
    );
    assert_eq!(run.picked, ["calendar.list", "notes.search"]);
    assert_eq!(run.offered.unwrap().len(), 5);
    assert!(run.refused.is_empty());
    assert!(run.steps.iter().all(|step| step.state == State::Done));
}

#[test]
fn a_refusal_names_its_rule_and_a_held_change_waits() {
    let run = read(&recorded(COVER), 0).unwrap();
    let rule = "only a tool that June offers can run";
    let refusal = Refusal {
        tool: "notes.delete".into(),
        rule: rule.into(),
    };
    assert_eq!(run.refused, [refusal]);
    let refused = run.steps.iter().find(|step| step.what == What::Refused);
    assert_eq!(refused.unwrap().words, format!("notes.delete · {rule}"));
    assert_eq!(refused.unwrap().state, State::Failed);
    let last = run.steps.last().unwrap();
    assert_eq!((last.what, last.state), (What::Held, State::Waits));
    assert!(!run.offered.unwrap().contains(&"notes.delete".to_owned()));
}

#[test]
fn no_key_shows_in_any_word_of_a_request() {
    let key = "4f9Kq27TzPw81mXbR6vYc3";
    assert_eq!(COVER.matches(key).count(), 5, "the stream holds it");
    let day = recorded(COVER);
    for back in 0..count(&day) {
        let all = format!("{:?}", read(&day, back).unwrap());
        assert!(!all.contains(key) && !all.contains("sk-live"), "{all}");
    }
    let run = read(&day, 0).unwrap();
    let asked = run.asked.unwrap();
    assert!(
        asked.ends_with("key is [hidden: it looks like a key]."),
        "{asked}"
    );
    // Plain words, dates, names and addresses stay as they are.
    let plain = "See 2026-04-14-plumber-about-the-tap.md at https://example.org/a/long/path, \
                 id 123e4567-e89b-12d3-a456-426614174000, unbelievably-long-word";
    let text = json!({"type": "assistant_text", "text": plain});
    let said = made(&[("2.0", "done", text)], json!({"type": "idle"}));
    assert_eq!(read(&said, 0).unwrap().steps[1].words, plain);
    for key in [
        "AbCdEfGhIjKlMnOpQrStUv123",
        "0123456789abcdef0123456789abcdef",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0",
        "k_a1B2-c3D4_e5F6-g7H8_i9J0",
    ] {
        let text = json!({"type": "assistant_text", "text": format!("(\"{key}\")")});
        let said = made(&[("2.0", "done", text)], json!({"type": "idle"}));
        let words = &read(&said, 0).unwrap().steps[1].words;
        assert!(!words.contains(&key[..12]), "{words}");
        assert!(
            words.starts_with("(\"[hidden") && words.ends_with("\")"),
            "{words}"
        );
    }
}

#[test]
fn a_look_of_junes_own_is_not_called_the_models_choice() {
    let call = |id: &str, own| {
        json!({"type": "tool_call", "call": id, "name": "about_june",
               "arguments": {"subject": "model"}, "own": own})
    };
    let result =
        |id| json!({"type": "tool_result", "call": id, "text": "facts", "is_error": false});
    let run = made(
        &[
            (
                "1.0",
                "done",
                json!({"type": "user_text", "text": "Which model are you?"}),
            ),
            ("3.0", "done", call("a", true)),
            ("4.0", "done", result("a")),
        ],
        json!({"type": "thinking"}),
    );
    let run = read(&run, 0).unwrap();
    assert_eq!(
        lines(&run),
        [
            "June looked: about_june · subject model",
            "Result: about_june · facts",
            "Model asked"
        ]
    );
    assert!(run.picked.is_empty());
    // The model has the request now, and has said nothing yet.
    assert_eq!(run.steps[2].state, State::Now);
    assert_eq!(run.offered, None, "an older record does not say");
}

#[test]
fn a_run_that_ends_badly_says_how() {
    let asked = json!({"type": "user_text", "text": "Go"});
    let run = made(
        &[("1.0", "done", asked)],
        json!({"type": "error", "code": "budget"}),
    );
    let run = read(&run, 0).unwrap();
    assert_eq!(
        lines(&run),
        ["Ended: Stopped: this task's limit is used up"]
    );
}

#[test]
fn every_request_of_the_recorded_journal_reads() {
    let v1 = recorded(V1);
    let runs: Vec<Run> = (0..count(&v1))
        .map(|back| read(&v1, back).unwrap())
        .collect();
    assert!(runs.len() > 1 && read(&v1, runs.len()).is_none());
    assert!(runs.iter().any(|run| run.steps.len() > 10));
    assert_eq!(
        (
            count(&Conversation::default()),
            read(&Conversation::default(), 0)
        ),
        (0, None)
    );
}
