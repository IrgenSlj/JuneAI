use super::*;

fn shown_at(call_id: &str, revision: u64) -> Approval {
    Approval {
        call_id: call_id.into(),
        proposal: format!("plan@{revision}"),
        target: "note:week".into(),
        revision,
    }
}

#[test]
fn a_preview_waits_parked_and_an_approval_commits_it_once() {
    let mut owner = editor(Memory::new(), vec![search("c1")]);
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(owner.outcome, None);
    assert_eq!(owner.model_calls(), 1);
    assert_eq!(owner.note().shown, Some(shown_at("c1", 3)));
    assert_eq!(
        owner.records().last(),
        Some(&Record::Parked(shown_at("c1", 3)))
    );
    let parked = owner.records().len();

    owner.send(Input::Decided(true)).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    let note = owner.note();
    assert_eq!((note.applied, note.revision), (1, 4));
    drop(note);
    assert_eq!(
        owner.records()[parked..parked + 2],
        [
            Record::Decided { approved: true },
            Record::Committed(Commit::Done { revision: 4 }),
        ]
    );
    assert!(resume(owner.records()).is_empty());

    let mut declined = editor(Memory::new(), vec![search("c1")]);
    declined.note().decisions = [false].into();
    declined.start(Some("Plan my week.")).unwrap();
    assert_eq!(declined.outcome, Some(Outcome::Open(Open::Declined)));
    assert_eq!(declined.note().applied, 0);
}

#[test]
fn nothing_is_shown_or_applied_before_its_record_is_durable() {
    let parks = |group: &[Record]| group.iter().any(|r| matches!(r, Record::Parked(_)));
    let mut owner = editor(Memory::failing(Fault::Lost, parks), vec![search("c1")]);
    assert!(matches!(
        owner.start(Some("Plan my week.")),
        Err(Error::Journal(_))
    ));
    assert_eq!(owner.note().shown, None);
    assert_eq!(
        resume(owner.records()).last(),
        Some(&Record::End(Outcome::Open(Open::Interrupted)))
    );

    let decides = |group: &[Record]| group.iter().any(|r| matches!(r, Record::Decided { .. }));
    let mut owner = editor(Memory::failing(Fault::Lost, decides), vec![search("c1")]);
    owner.start(Some("Plan my week.")).unwrap();
    assert!(matches!(
        owner.send(Input::Decided(true)),
        Err(Error::Journal(_))
    ));
    assert_eq!(owner.note().applied, 0);
    assert_eq!(
        resume(owner.records()),
        [Record::End(Outcome::Open(Open::Awaiting(shown_at(
            "c1", 3
        ))))]
    );
}

#[test]
fn a_note_changed_while_waiting_is_inspected_again_once() {
    let mut owner = editor(Memory::new(), vec![search("c1"), search("c2")]);
    owner.note().decisions = [true, true].into();
    owner.note().drift = [true, false].into();
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    assert_eq!(owner.model_calls(), 2);
    let note = owner.note();
    assert_eq!((note.applied, note.revision), (1, 5));
    drop(note);
    let june_llm::Input::User(prompt) = &owner.faux.requests()[1].messages[0] else {
        panic!("a fresh run starts with the prompt")
    };
    assert!(prompt.starts_with("Plan my week.\n\n<stale>\n"), "{prompt}");
    assert!(
        prompt.contains(r#"{"current_revision":4,"previewed_revision":3,"target":"note:week"}"#)
    );
    assert_eq!(owner.faux.requests()[1].messages.len(), 1);
    let commits: Vec<&Commit> = owner
        .records()
        .iter()
        .filter_map(|r| match r {
            Record::Committed(commit) => Some(commit),
            _ => None,
        })
        .collect();
    assert_eq!(
        commits,
        [
            &Commit::Stale { revision: 4 },
            &Commit::Done { revision: 5 }
        ]
    );

    let mut owner = editor(Memory::new(), vec![search("c1"), search("c2")]);
    owner.note().decisions = [true, true].into();
    owner.note().drift = [true, true].into();
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(
        owner.outcome,
        Some(Outcome::Open(Open::Stale { revision: 5 }))
    );
    assert_eq!((owner.model_calls(), owner.note().applied), (2, 0));
}

#[test]
fn a_parked_task_reopened_from_its_file_awaits_the_same_preview() {
    let dir = TempDir::new();
    let path = dir.join("plan.jsonl");
    let mut owner = editor(Disk::create(&path).unwrap(), vec![search("c1")]);
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(owner.outcome, None);
    drop(owner);

    let Opened {
        mut disk, records, ..
    } = Disk::open(&path).unwrap();
    let closing = resume(&records);
    assert_eq!(
        closing,
        [Record::End(Outcome::Open(Open::Awaiting(shown_at(
            "c1", 3
        ))))]
    );
    disk.commit(&closing).unwrap();
    drop(disk);
    assert!(resume(&Disk::open(&path).unwrap().records).is_empty());
}
