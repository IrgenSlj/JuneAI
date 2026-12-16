use super::*;

#[test]
fn the_morning_brief_reads_back_from_its_journal_file() {
    let dir = TempDir::new();
    let path = dir.join("brief.jsonl");
    let mut owner = brief(Disk::create(&path).unwrap(), two_events());
    owner.start(None).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    drop(owner);

    let mut memory = brief(Memory::new(), two_events());
    memory.start(None).unwrap();
    let opened = Disk::open(&path).unwrap();
    assert_eq!(opened.records, memory.records());
    assert_eq!(opened.dropped, 0);
}

#[test]
fn a_journal_reopened_after_a_dispatch_closes_the_call_as_interrupted() {
    let dir = TempDir::new();
    let path = dir.join("brief.jsonl");
    let mut owner = brief(Disk::create(&path).unwrap(), two_events());
    owner.running.insert("calendar.list");
    owner.start(None).unwrap();
    assert_eq!(owner.executed, ["calendar.list"]);
    // June stops while the calendar call runs.
    drop(owner);

    let Opened {
        mut disk, records, ..
    } = Disk::open(&path).unwrap();
    assert!(matches!(records.last(), Some(Record::Dispatched { step, .. }) if step == "events"));
    let closing = resume(&records);
    assert!(
        matches!(
            &closing[..],
            [
                Record::Result { call_id, reason: Some(Reason::Interrupted), .. },
                Record::End(Outcome::Open(Open::Interrupted)),
            ] if call_id == "events"
        ),
        "{closing:?}"
    );
    disk.commit(&closing).unwrap();
    drop(disk);
    let records = Disk::open(&path).unwrap().records;
    assert!(resume(&records).is_empty());
}

/// A kill can keep any whole-line prefix of the group being written, so
/// every prefix of a journal must resume to an end with no call left open.
#[test]
fn every_prefix_of_a_journal_resumes_to_a_closed_task() {
    let mut planning = Owner::new("week-planning", Memory::new(), search_then_answer());
    planning.answer("notes.search", json!([]));
    planning.start(Some("Plan my week.")).unwrap();
    let mut brief = brief(Memory::new(), two_events());
    brief.start(None).unwrap();

    let mut edited = editor(Memory::new(), vec![search("c1"), search("c2")]);
    edited.note().decisions = [true, true].into();
    edited.note().drift = [true, false].into();
    edited.start(Some("Plan my week.")).unwrap();
    assert_eq!(edited.outcome, Some(Outcome::Complete));

    for owner in [&planning, &brief, &edited] {
        let records = owner.records();
        assert!(matches!(records.last(), Some(Record::End(_))));
        for cut in 1..=records.len() {
            let prefix = &records[..cut];
            let closed = [prefix, &resume(prefix)].concat();
            assert!(resume(&closed).is_empty(), "cut at {cut}");
            assert!(matches!(closed.last(), Some(Record::End(_))));
            let mut dispatched = BTreeSet::new();
            let mut finished = BTreeSet::new();
            for record in &closed {
                match record {
                    Record::Dispatched { calls, .. } => {
                        dispatched.extend(calls.iter().map(|call| call.id.as_str()));
                    }
                    Record::Run(Entry::Dispatched { call_ids }) => {
                        dispatched.extend(call_ids.iter().map(String::as_str));
                    }
                    Record::Result { call_id, .. } | Record::Run(Entry::Result { call_id, .. }) => {
                        finished.insert(call_id.as_str());
                    }
                    _ => {}
                }
            }
            assert!(dispatched.is_subset(&finished), "cut at {cut}");
        }
    }
}
