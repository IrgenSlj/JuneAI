use super::*;

/// The person's words among the records appended, in order.
fn words(effects: &[Effect]) -> Vec<(&str, Origin)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Append(Record::Run(Entry::User { text, origin })) => {
                Some((text.as_str(), *origin))
            }
            _ => None,
        })
        .collect()
}

fn steer(task: &mut Task, text: &str) -> Vec<Effect> {
    feed(task, Input::Steer(text.to_owned()))
}

#[test]
fn words_said_during_a_reply_go_with_the_next_request_in_order() {
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Plan my week."));
    assert!(steer(&mut task, "Only the mornings.").is_empty());
    assert!(steer(&mut task, "In French.").is_empty());
    let out = feed(&mut task, reply("Here it is.", StopReason::Stop));
    let said = [
        ("Only the mornings.", Origin::Steer),
        ("In French.", Origin::Steer),
    ];
    assert_eq!(words(&out), said);
    assert!(matches!(out.last(), Some(Effect::CallModel(_))));
    let out = feed(&mut task, reply("Voici.", StopReason::Stop));
    assert_eq!(ended(&out), Some(&Outcome::Complete));
}

#[test]
fn words_said_during_the_data_steps_wait_for_the_model_step() {
    let mut task = new_task(json!({
        "tools": {"allow": ["a"]},
        "steps": [
            {"id": "one", "tool": "a", "args": {"q": "x"}, "bind": "found"},
            {"id": "two", "model": true, "inputs": ["found"]}
        ],
    }));
    assert_eq!(batches(&start(&mut task, None)), [["one"]]);
    assert!(steer(&mut task, "Keep it short.").is_empty());
    let out = feed(&mut task, done("one", json!("a long text")));
    assert_eq!(words(&out).len(), 1, "the prompt alone");
    let out = feed(&mut task, reply("Long.", StopReason::Stop));
    assert_eq!(words(&out), [("Keep it short.", Origin::Steer)]);
}

#[test]
fn a_task_that_cannot_read_words_records_none() {
    let mut task = new_task(json!({"kind": "task"}));
    assert!(steer(&mut task, "Too early.").is_empty());
    let out = start(&mut task, Some("Plan my week."));
    assert_eq!(words(&out), [("Plan my week.", Origin::Prompt)]);
    steer(&mut task, "Wait.");
    feed(&mut task, Input::Abort);
    let out = feed(&mut task, reply("", StopReason::Aborted));
    assert!(words(&out).is_empty() && ended(&out).is_some());
    assert!(steer(&mut task, "Too late.").is_empty());
}
