use super::*;

pub(super) fn calls(ids: &[(&str, &str)]) -> Input {
    let parts = ids
        .iter()
        .map(|(id, name)| Part::ToolCall {
            id: (*id).into(),
            name: (*name).into(),
            arguments: json!({}),
            malformed: None,
        })
        .collect();
    Input::ModelDone(Message {
        parts,
        stop: StopReason::ToolUse,
        usage: used(),
        failure: None,
    })
}

pub(super) fn approval(call_id: &str, revision: u64) -> Approval {
    Approval {
        call_id: call_id.into(),
        proposal: format!("p{revision}"),
        target: "sheet".into(),
        revision,
    }
}

pub(super) fn proposed(call_id: &str, revision: u64) -> Input {
    Input::Proposed {
        result: ToolResult::ok("previewed"),
        approval: approval(call_id, revision),
    }
}

/// A task with one check, parked on the preview of call `c1` at revision 3.
fn parked() -> Task {
    let mut task = new_task(json!({"kind": "task", "tests": ["ok"]}));
    start(&mut task, Some("Shorten the line."));
    feed(&mut task, calls(&[("c1", "w")]));
    feed(&mut task, proposed("c1", 3));
    task
}

#[test]
fn a_preview_parks_the_task_and_an_approved_commit_goes_to_the_checks() {
    let mut task = new_task(json!({"kind": "task", "tests": ["ok"]}));
    start(&mut task, Some("Shorten the line."));
    feed(&mut task, calls(&[("c1", "w")]));
    assert!(feed(&mut task, proposed("c2", 3)).is_empty(), "not a call");
    let out = feed(&mut task, proposed("c1", 3));
    assert!(matches!(
        &out[0],
        Effect::Append(Record::Run(Entry::Result { call_id, result, .. })) if call_id == "c1" && result.terminate
    ));
    assert_eq!(
        out[1..],
        [
            Effect::Append(Record::Run(Entry::End(RunOutcome::Terminated))),
            Effect::Append(Record::Parked(approval("c1", 3))),
            Effect::Park(approval("c1", 3)),
        ]
    );
    assert!(feed(&mut task, Input::Committed(Commit::Done { revision: 4 })).is_empty());
    let out = feed(&mut task, Input::Decided(true));
    assert_eq!(
        out,
        [
            Effect::Append(Record::Decided { approved: true }),
            Effect::Commit(approval("c1", 3)),
        ]
    );
    assert!(feed(&mut task, Input::Decided(true)).is_empty());
    let out = feed(&mut task, Input::Committed(Commit::Done { revision: 4 }));
    assert_eq!(
        out[0],
        Effect::Append(Record::Committed(Commit::Done { revision: 4 }))
    );
    assert!(matches!(&out[1], Effect::Check(checks) if checks.names == ["ok"]));
    let out = feed(&mut task, Input::Checked([("ok".to_owned(), true)].into()));
    assert_eq!(ended(&out), Some(&Outcome::Complete));
}

#[test]
fn a_declined_refused_or_aborted_preview_leaves_the_task_open() {
    let mut task = parked();
    let out = feed(&mut task, Input::Decided(false));
    assert_eq!(out[0], Effect::Append(Record::Decided { approved: false }));
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Declined)));
    assert!(!out.iter().any(|e| matches!(e, Effect::Commit(_))));

    let mut task = parked();
    feed(&mut task, Input::Decided(true));
    let code = "forbidden".to_owned();
    let out = feed(
        &mut task,
        Input::Committed(Commit::Refused { code: code.clone() }),
    );
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Refused { code })));

    let mut task = parked();
    let out = feed(&mut task, Input::Abort);
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
    assert!(feed(&mut task, Input::Decided(true)).is_empty());

    let mut task = parked();
    feed(&mut task, Input::Decided(true));
    assert!(
        feed(&mut task, Input::Abort).is_empty(),
        "the commit is out"
    );
    let out = feed(&mut task, Input::Committed(Commit::Done { revision: 4 }));
    assert_eq!(
        out[0],
        Effect::Append(Record::Committed(Commit::Done { revision: 4 }))
    );
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
}

#[test]
fn a_stale_commit_reinspects_once_with_the_first_prompt() {
    let mut task = parked();
    feed(&mut task, Input::Decided(true));
    let out = feed(&mut task, Input::Committed(Commit::Stale { revision: 5 }));
    assert_eq!(
        out[0],
        Effect::Append(Record::Committed(Commit::Stale { revision: 5 }))
    );
    let Effect::Append(Record::Run(Entry::User { text, .. })) = &out[1] else {
        panic!("{out:?}")
    };
    assert!(text.starts_with("Shorten the line.\n\n<stale>\n"), "{text}");
    assert!(text.contains(r#""current_revision":5,"previewed_revision":3,"target":"sheet""#));
    assert!(text.ends_with(STALE));
    assert!(matches!(out.last(), Some(Effect::CallModel(_))));

    feed(&mut task, calls(&[("c2", "w")]));
    let out = feed(&mut task, proposed("c2", 5));
    assert_eq!(out.last(), Some(&Effect::Park(approval("c2", 5))));
    feed(&mut task, Input::Decided(true));
    let out = feed(&mut task, Input::Committed(Commit::Stale { revision: 6 }));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Stale { revision: 6 }))
    );
    assert!(!out.iter().any(|e| matches!(e, Effect::CallModel(_))));
}

#[test]
fn the_re_inspection_run_counts_the_turns_of_the_first() {
    let mut task = new_task(json!({"kind": "task", "budget": {"turns": 1}}));
    start(&mut task, Some("Shorten the line."));
    feed(&mut task, calls(&[("c1", "w")]));
    feed(&mut task, proposed("c1", 3));
    feed(&mut task, Input::Decided(true));
    let out = feed(&mut task, Input::Committed(Commit::Stale { revision: 5 }));
    assert_eq!(
        out[1..],
        [
            Effect::Append(Record::End(Outcome::Open(Open::Budget(Limit::Turns)))),
            Effect::Done(Outcome::Open(Open::Budget(Limit::Turns))),
        ]
    );
    assert_eq!(task.spent().calls, 1);
}

#[test]
fn a_parked_preview_outlives_the_wall_time() {
    let mut task = parked();
    assert!(feed(&mut task, Input::Expired).is_empty());
    let out = feed(&mut task, Input::Abort);
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
}

#[test]
fn a_preview_beside_other_calls_parks_when_the_run_ends() {
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Shorten the line."));
    feed(&mut task, calls(&[("c1", "w"), ("c2", "a")]));
    feed(&mut task, proposed("c1", 3));
    let out = feed(&mut task, done("c2", json!("read")));
    assert!(matches!(out.last(), Some(Effect::CallModel(_))));
    let out = feed(
        &mut task,
        reply("Shortened in the preview.", StopReason::Stop),
    );
    assert_eq!(out.last(), Some(&Effect::Park(approval("c1", 3))));
    feed(&mut task, Input::Decided(true));
    let out = feed(&mut task, Input::Committed(Commit::Done { revision: 4 }));
    assert_eq!(ended(&out), Some(&Outcome::Complete));

    let mut failed = new_task(json!({"kind": "task"}));
    start(&mut failed, Some("Shorten the line."));
    feed(&mut failed, calls(&[("c1", "w"), ("c2", "a")]));
    feed(&mut failed, proposed("c1", 3));
    feed(&mut failed, done("c2", json!("read")));
    let out = feed(&mut failed, reply("No.", StopReason::Refusal));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Run(RunOutcome::Refused)))
    );
    assert!(!out.iter().any(|e| matches!(e, Effect::Park(_))));
}

#[test]
fn a_data_step_cannot_propose() {
    let manifest = json!({"steps": [{"id": "one", "tool": "a", "bind": "found"}]});
    let mut task = new_task(manifest.clone());
    let mut twin = new_task(manifest);
    start(&mut task, None);
    start(&mut twin, None);
    let result = ToolResult::ok("previewed");
    let out = feed(
        &mut task,
        Input::Proposed {
            result: result.clone(),
            approval: approval("one", 3),
        },
    );
    let call_id = "one".to_owned();
    assert_eq!(out, feed(&mut twin, Input::ToolDone { call_id, result }));
    assert!(!out.iter().any(|e| matches!(e, Effect::Park(_))));
}

#[test]
fn an_action_that_would_wait_fails_its_data_step() {
    let steps = json!([
        {"id": "one", "tool": "a", "bind": "found"},
        {"id": "two", "model": true, "inputs": ["found"]},
    ]);
    let mut task = new_task(json!({ "steps": steps }));
    start(&mut task, None);
    let waits = ToolResult {
        terminate: true,
        ..ToolResult::ok("It waits.")
    };
    let out = feed(
        &mut task,
        Input::Proposed {
            result: waits,
            approval: approval("one", 0),
        },
    );
    let failed = Outcome::Open(Open::Failed {
        step: "one".into(),
        call_id: "one".into(),
    });
    assert_eq!(out.last(), Some(&Effect::Done(failed)), "{out:?}");
}

#[test]
fn a_later_preview_replaces_an_earlier_one_and_only_a_running_call_can_propose() {
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Shorten both lines."));
    let out = feed(&mut task, calls(&[("c1", "w"), ("c2", "w")]));
    assert!(matches!(out.last(), Some(Effect::RunTools(group)) if group.len() == 1));
    assert!(feed(&mut task, proposed("c2", 3)).is_empty(), "c2 waits");
    let out = feed(&mut task, proposed("c1", 3));
    assert!(matches!(out.last(), Some(Effect::RunTools(group)) if group[0].id == "c2"));
    assert!(feed(&mut task, proposed("c1", 9)).is_empty(), "c1 is done");
    let out = feed(&mut task, proposed("c2", 4));
    assert_eq!(
        out[out.len() - 2..],
        [
            Effect::Append(Record::Parked(approval("c2", 4))),
            Effect::Park(approval("c2", 4)),
        ]
    );
}

#[test]
fn a_preview_that_lands_after_an_abort_is_not_parked() {
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Shorten the line."));
    feed(&mut task, calls(&[("c1", "w")]));
    let out = feed(&mut task, Input::Abort);
    assert!(out.iter().any(|e| matches!(e, Effect::CancelTools(_))));
    let out = feed(&mut task, proposed("c1", 3));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Run(RunOutcome::Aborted)))
    );
    assert!(!out.iter().any(|e| matches!(e, Effect::Park(_))));
}

#[test]
fn resume_keeps_a_parked_preview_and_leaves_an_unanswered_commit_unsettled() {
    let mut task = new_task(json!({"kind": "task"}));
    let mut effects = start(&mut task, Some("Shorten the line."));
    effects.extend(feed(&mut task, calls(&[("c1", "w")])));
    effects.extend(feed(&mut task, proposed("c1", 3)));
    let mut records: Vec<Record> = effects
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Append(record) => Some(record),
            _ => None,
        })
        .collect();
    assert_eq!(
        resume(&records),
        [Record::End(Outcome::Open(Open::Awaiting(approval(
            "c1", 3
        ))))]
    );
    records.push(Record::Decided { approved: true });
    assert_eq!(
        resume(&records),
        [Record::End(Outcome::Open(Open::Unsettled(approval(
            "c1", 3
        ))))],
        "the commit may have applied; only the host knows"
    );
    records.pop();
    records.push(Record::Decided { approved: false });
    assert_eq!(
        resume(&records),
        [Record::End(Outcome::Open(Open::Declined))]
    );

    let mut task = new_task(json!({"kind": "task"}));
    let mut records = Vec::new();
    let mut keep = |effects: Vec<Effect>| {
        records.extend(effects.into_iter().filter_map(|effect| match effect {
            Effect::Append(record) => Some(record),
            _ => None,
        }));
        resume(&records)
    };
    keep(start(&mut task, Some("Shorten the line.")));
    keep(feed(&mut task, calls(&[("c1", "w")])));
    keep(feed(&mut task, proposed("c1", 3)));
    keep(feed(&mut task, Input::Decided(true)));
    let cut = Record::End(Outcome::Open(Open::Interrupted));
    let stale = Input::Committed(Commit::Stale { revision: 5 });
    assert_eq!(
        keep(feed(&mut task, stale)),
        [
            Record::Run(Entry::End(RunOutcome::Interrupted)),
            cut.clone()
        ],
        "only the fresh run is closed"
    );
    let mid_run = keep(feed(&mut task, calls(&[("c2", "w")])));
    assert!(matches!(
        &mid_run[0],
        Record::Run(Entry::Result { call_id, .. }) if call_id == "c2"
    ));
    assert_eq!(mid_run.last(), Some(&cut));
}

#[test]
fn a_call_that_is_done_previews_nothing_and_one_of_several_can() {
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Look at three."));
    let out = feed(&mut task, calls(&[("c1", "a"), ("c2", "a"), ("c3", "a")]));
    assert_eq!(batches(&out), [["c1", "c2", "c3"]]);
    feed(&mut task, done("c1", json!(1)));
    feed(&mut task, done("c2", json!(2)));
    assert!(feed(&mut task, proposed("c1", 3)).is_empty(), "done before");
    feed(&mut task, proposed("c3", 3));
    let out = feed(&mut task, reply("One line.", StopReason::Stop));
    assert!(out.contains(&Effect::Park(approval("c3", 3))), "{out:?}");
}
