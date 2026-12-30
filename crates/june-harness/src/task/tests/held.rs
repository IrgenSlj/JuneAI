use super::park::{approval, calls, proposed};
use super::*;
use crate::task::history::decision;

/// A procedure that reads twice, then previews a change, then is checked.
fn procedure() -> Value {
    json!({
        "tests": ["ok"],
        "steps": [
            {"id": "list", "tool": "a", "bind": "rows"},
            {"id": "read", "tool": "b", "for_each": "rows", "args": {"q": "{item.k}"}, "bind": "got"},
            {"id": "plan", "model": true, "inputs": ["got"], "when": "rows"},
        ],
    })
}

/// The procedure driven to its park, and the records it wrote.
fn parked(rows: Value) -> (Task, Vec<Record>) {
    let mut task = new_task(procedure());
    let mut effects = start(&mut task, Some("Shorten the line."));
    let many = rows.as_array().unwrap().len();
    effects.extend(feed(&mut task, done("list", rows)));
    for item in (0..many).rev() {
        effects.extend(feed(&mut task, done(&format!("read.{item}"), json!(item))));
    }
    effects.extend(feed(&mut task, calls(&[("c1", "w")])));
    effects.extend(feed(&mut task, proposed("c1", 3)));
    (task, appended(effects))
}

fn appended(effects: Vec<Effect>) -> Vec<Record> {
    let records = effects.into_iter().filter_map(|effect| match effect {
        Effect::Append(record) => Some(record),
        _ => None,
    });
    records.collect()
}

/// The task of the oldest preview that waits.
fn reopen(records: &[Record], committing: bool) -> Task {
    let spec = new_task(procedure()).spec;
    Task::reopen(spec, records, &held(records)[0], committing).unwrap()
}

/// The previews that wait: each record, and whether it is unsettled.
fn waiting(records: &[Record]) -> Vec<(u64, bool)> {
    let held = held(records).into_iter();
    held.map(|held| (held.record, held.unsettled)).collect()
}

#[test]
fn a_reopened_task_goes_on_exactly_as_the_one_that_parked() {
    let (mut live, mut records) = parked(json!([{"k": "x"}, {"k": "y"}]));
    let preview = records.len() as u64;
    records.extend(resume(&records));
    assert_eq!(waiting(&records), [(preview, false)]);
    let found = &held(&records)[0];
    assert_eq!(
        (&found.approval, found.tool.as_str()),
        (&approval("c1", 3), "w")
    );
    let named = Effect::Append(Record::Reopened { preview });

    let mut late = reopen(&records, false);
    assert_eq!(late.bindings()["got"], json!([0, 1]));
    assert_eq!(late.bindings(), live.bindings());
    let approved = feed(&mut late, Input::Decided(true));
    assert_eq!(approved[0], named);
    assert_eq!(approved[1..], feed(&mut live, Input::Decided(true)));
    let done = Input::Committed(Commit::Done { revision: 4 });
    let checked = feed(&mut late, done.clone());
    assert_eq!(checked, feed(&mut live, done.clone()));
    assert!(matches!(checked.last(), Some(Effect::Check(_))));

    // The host's answer was lost: found again, it goes to the same checks.
    records.extend(appended(approved));
    records.extend(resume(&records));
    assert_eq!(waiting(&records), [(preview, true)]);
    let found = feed(&mut reopen(&records, true), done);
    assert_eq!(found[0], named);
    assert_eq!(found[1..], checked);

    // A journal torn after the name lost the decision, not the doubt.
    records.push(Record::Reopened { preview });
    let closing = resume(&records);
    let unsettled = Open::Unsettled(approval("c1", 3));
    assert_eq!(closing, [Record::End(Outcome::Open(unsettled))]);
    records.extend(closing);
    assert_eq!(waiting(&records), [(preview, true)]);
}

#[test]
fn a_reopened_task_sends_no_request_when_its_target_changed() {
    let (_, mut records) = parked(json!([{"k": "x"}]));
    records.extend(resume(&records));
    let mut task = reopen(&records, false);
    records.extend(appended(feed(&mut task, Input::Decided(true))));
    let stale = Commit::Stale { revision: 5 };
    let outcome = Outcome::Open(Open::Stale { revision: 5 });
    assert_eq!(
        feed(&mut task, Input::Committed(stale.clone())),
        [
            Effect::Append(Record::Committed(stale)),
            Effect::Append(Record::End(outcome.clone())),
            Effect::Done(outcome),
        ]
    );
}

#[test]
fn previews_wait_through_later_tasks_until_each_is_decided() {
    let (_, mut records) = parked(json!([{"k": "x"}]));
    let first = records.len() as u64;
    assert_eq!(waiting(&records), [], "the journal is not closed");
    records.extend(resume(&records));

    let mut later = new_task(json!({"kind": "task"}));
    records.extend(appended(start(&mut later, Some("What does it change?"))));
    records.extend(appended(feed(
        &mut later,
        reply("One line.", StopReason::Stop),
    )));
    assert_eq!(records.last(), Some(&Record::End(Outcome::Complete)));
    assert_eq!(waiting(&records), [(first, false)]);

    // A second preview, whose calls have the same names, waits beside it.
    let (_, more) = parked(json!([{"k": "y"}, {"k": "z"}]));
    records.extend(more);
    let second = records.len() as u64;
    records.extend(resume(&records));
    assert_eq!(waiting(&records), [(first, false), (second, false)]);
    let mut task = reopen(&records, false);
    assert_eq!(task.bindings()["got"], json!([0]), "the first task's own");

    // June stops right after the first decision: only that one is in doubt.
    let mut lost = records.clone();
    lost.extend(appended(feed(&mut task, Input::Decided(true))));
    lost.extend(resume(&lost));
    assert_eq!(waiting(&lost), [(first, true), (second, false)]);

    let mut task = reopen(&records, false);
    records.extend(appended(feed(&mut task, Input::Decided(false))));
    assert_eq!(waiting(&records), [(second, false)]);
}

#[test]
fn what_the_person_changed_is_what_the_host_gets_even_after_a_crash() {
    let (_, mut records) = parked(json!([{"k": "x"}]));
    let preview = records.len() as u64;
    records.extend(resume(&records));
    let theirs = || "theirs".to_owned();
    let is_theirs = |approval: &Approval| approval.proposal == "theirs";

    let mut task = reopen(&records, false).change(theirs());
    let effects = feed(&mut task, Input::Decided(true));
    let word = [
        Record::Reopened { preview },
        Record::Changed { proposal: theirs() },
        Record::Decided { approved: true },
    ];
    let expected = word.iter().cloned().map(Effect::Append);
    assert_eq!(effects[..3], expected.collect::<Vec<_>>());
    assert!(matches!(&effects[3], Effect::Commit(approval) if is_theirs(approval)));

    // June may stop after each record: the change is kept with the preview.
    for kept in 2..=3 {
        let mut records = records.clone();
        records.extend_from_slice(&word[..kept]);
        let closing = resume(&records);
        let [Record::End(Outcome::Open(open))] = &closing[..] else {
            panic!("{closing:?}");
        };
        let unsettled = match open {
            Open::Awaiting(approval) if is_theirs(approval) => false,
            Open::Unsettled(approval) if is_theirs(approval) => true,
            other => panic!("{other:?}"),
        };
        assert_eq!(unsettled, kept == 3);
        records.extend(closing);
        assert_eq!(waiting(&records), [(preview, unsettled)]);
        assert!(is_theirs(&held(&records)[0].approval));
        // Approved once more as it stands, it is still theirs.
        let again = feed(&mut reopen(&records, false), Input::Decided(true));
        assert!(matches!(&again[2], Effect::Commit(approval) if is_theirs(approval)));
    }

    // A change that is then declined goes nowhere.
    let mut declined = reopen(&records, false).change(theirs());
    let effects = feed(&mut declined, Input::Decided(false));
    assert!(
        !appended(effects)
            .iter()
            .any(|r| matches!(r, Record::Changed { .. }))
    );
}

#[test]
fn the_model_is_told_what_the_person_made_of_its_words() {
    let told = |records: &[Record]| match decision(&approval("c1", 3), records) {
        Entry::User { text, .. } => text,
        other => panic!("{other:?}"),
    };
    let changed = Record::Changed {
        proposal: "theirs".into(),
    };
    let done = Record::Committed(Commit::Done { revision: 4 });
    let yes = Record::Decided { approved: true };
    let applied = told(&[changed.clone(), yes.clone(), done.clone()]);
    assert!(applied.contains(r#""changed":"theirs""#) && applied.contains("not what you wrote"));
    for other in [vec![yes.clone(), done], vec![changed, yes]] {
        assert!(!told(&other).contains("theirs"));
    }
}
