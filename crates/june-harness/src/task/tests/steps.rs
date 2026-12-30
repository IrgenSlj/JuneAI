use super::*;

#[test]
fn bindings_fill_arguments_in_step_order_and_a_lone_placeholder_keeps_its_type() {
    let mut task = new_task(json!({
        "defaults": {"limit": 3, "today": "never"},
        "steps": [
            {"id": "one", "tool": "a", "args": {"from": "{today}", "n": "{limit}", "q": "at {limit}"}, "bind": "found"},
            {"id": "two", "tool": "b", "args": {"q": "{found.0.title}"}, "bind": "more"},
        ],
    }));
    let out = start(&mut task, None);
    let Effect::Append(Record::Started { variables, .. }) = &out[0] else {
        panic!("{out:?}")
    };
    assert_eq!(variables["today"], json!("2026-12-15"));
    let Effect::RunTools(calls) = &out[2] else {
        panic!("{out:?}")
    };
    assert_eq!(
        calls[0].arguments,
        json!({"from": "2026-12-15", "n": 3, "q": "at 3"}),
        "the host variable wins over the default"
    );
    assert!(matches!(&out[1], Effect::Append(Record::Dispatched { step, .. }) if step == "one"));

    let out = feed(&mut task, done("one", json!([{"title": "Dentist"}])));
    let Effect::RunTools(calls) = &out[2] else {
        panic!("{out:?}")
    };
    assert_eq!(calls[0].arguments, json!({"q": "Dentist"}));

    assert!(feed(&mut task, done("one", json!("again"))).is_empty());
    assert!(feed(&mut task, done("zzz", json!("x"))).is_empty());
    assert!(start(&mut task, None).is_empty(), "a second start");
    let out = feed(&mut task, done("two", json!("x")));
    assert_eq!(ended(&out), Some(&Outcome::Complete));
    assert_eq!(task.bindings()["more"], json!("x"));
    assert!(task.is_done());
    assert!(feed(&mut task, done("two", json!("late"))).is_empty());
}

#[test]
fn for_each_reads_in_one_batch_writes_one_at_a_time_and_binds_in_item_order() {
    let steps = json!([
        {"id": "list", "tool": "a", "bind": "rows"},
        {"id": "read", "tool": "b", "for_each": "rows", "args": {"q": "{item.k}"}, "bind": "got"},
        {"id": "hold", "tool": "w", "for_each": "rows", "args": {"text": "{item.k}!"}},
    ]);
    let mut task = new_task(json!({"steps": steps}));
    start(&mut task, None);
    let out = feed(&mut task, done("list", json!([{"k": "x"}, {"k": "y"}])));
    assert_eq!(batches(&out), [["read.0", "read.1"]]);
    feed(&mut task, done("read.1", json!(1)));
    let out = feed(&mut task, done("read.0", json!(0)));
    assert_eq!(task.bindings()["got"], json!([0, 1]));
    let Effect::RunTools(calls) = &out[2] else {
        panic!("{out:?}")
    };
    assert_eq!(calls[0].arguments, json!({"text": "x!"}));
    assert_eq!(batches(&out), [["hold.0"]]);
    let out = feed(&mut task, done("hold.0", json!(null)));
    assert_eq!(batches(&out), [["hold.1"]]);
    let out = feed(&mut task, done("hold.1", json!(null)));
    assert_eq!(ended(&out), Some(&Outcome::Complete));

    let mut task = new_task(json!({"steps": steps}));
    start(&mut task, None);
    let out = feed(&mut task, done("list", json!([])));
    assert!(batches(&out).is_empty());
    assert_eq!(task.bindings()["got"], json!([]));
    assert_eq!(ended(&out), Some(&Outcome::Complete));
}

#[test]
fn an_item_alone_keeps_its_type_and_inside_text_is_written_as_json() {
    let mut task = new_task(json!({"steps": [
        {"id": "list", "tool": "a", "bind": "rows"},
        {"id": "each", "tool": "b", "for_each": "rows", "args": {"q": "{item}"}},
        {"id": "note", "tool": "w", "for_each": "rows", "args": {"text": "{item.1}: {item}"}},
    ]}));
    start(&mut task, None);
    let out = feed(&mut task, done("list", json!([[1, "x"]])));
    let Effect::RunTools(calls) = &out[2] else {
        panic!("{out:?}")
    };
    assert_eq!(calls[0].arguments, json!({"q": [1, "x"]}));
    let out = feed(&mut task, done("each.0", json!(null)));
    let Effect::RunTools(calls) = &out[2] else {
        panic!("{out:?}")
    };
    assert_eq!(calls[0].arguments, json!({"text": "x: [1,\"x\"]"}));
}

#[test]
fn a_step_that_cannot_run_or_fails_leaves_the_task_open() {
    let open = |steps: Value, first: Option<Value>| {
        let mut task = new_task(json!({"steps": steps}));
        let mut out = start(&mut task, None);
        if let Some(value) = first {
            out = feed(&mut task, done("one", value));
        }
        ended(&out).cloned()
    };
    let one = json!({"id": "one", "tool": "a", "bind": "found"});
    let step = |two: Value| json!([one, two]);
    let open_with = |reason: Open| Some(Outcome::Open(reason));

    let missing = step(json!({"id": "two", "tool": "b", "args": {"q": "{found.9}"}}));
    assert_eq!(
        open(missing, Some(json!([]))),
        open_with(Open::Missing {
            step: "two".into(),
            path: "found.9".into()
        })
    );
    let scalar = step(json!({"id": "two", "tool": "b", "for_each": "found"}));
    assert_eq!(
        open(scalar, Some(json!("text"))),
        open_with(Open::NotArray {
            step: "two".into(),
            name: "found".into()
        })
    );
    let invalid = json!([{"id": "one", "tool": "a", "args": {"zzz": 1}}]);
    assert_eq!(
        open(invalid, None),
        open_with(Open::Invalid {
            step: "one".into(),
            call_id: "one".into()
        })
    );

    let reads = step(json!({"id": "two", "tool": "b", "for_each": "found"}));
    let three = json!({"id": "three", "tool": "b"});
    let mut task = new_task(json!({"steps": [reads[0], reads[1], three]}));
    start(&mut task, None);
    feed(&mut task, done("one", json!([1, 2])));
    let failed = Input::ToolDone {
        call_id: "two.0".into(),
        result: ToolResult::error("down"),
    };
    let out = feed(&mut task, failed);
    assert!(ended(&out).is_none(), "the batch is still running");
    let out = feed(&mut task, done("two.1", json!(2)));
    assert!(matches!(
        &out[0],
        Effect::Append(Record::Result { call_id, reason: None, .. }) if call_id == "two.1"
    ));
    assert!(batches(&out).is_empty(), "the next step never runs");
    assert_eq!(
        ended(&out),
        open_with(Open::Failed {
            step: "two".into(),
            call_id: "two.0".into()
        })
        .as_ref()
    );

    let mut silent = new_task(json!({"kind": "task"}));
    let out = start(&mut silent, None);
    assert_eq!(ended(&out), open_with(Open::EmptyPrompt).as_ref());
}

#[test]
fn a_task_without_steps_asks_the_model_and_a_failed_check_keeps_it_open() {
    let mut task = new_task(json!({"kind": "task", "tests": ["ok"]}));
    let out = start(&mut task, Some("Plan my week."));
    assert!(matches!(
        &out[1],
        Effect::Append(Record::Run(Entry::User { text, origin: Origin::Prompt })) if text == "Plan my week."
    ));
    assert!(matches!(out[2], Effect::CallModel(_)));
    let out = feed(&mut task, reply("Done.", StopReason::Stop));
    let Some(Effect::Check(checks)) = out.last() else {
        panic!("{out:?}")
    };
    assert_eq!(checks.names, ["ok"]);
    assert_eq!(checks.answer, "Done.");
    assert!(!task.is_done());
    let check = |passed| Input::Checked([("ok".to_owned(), passed)].into());
    let out = feed(&mut task, check(false));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Checks(vec!["ok".into()])))
    );
    assert!(feed(&mut task, check(true)).is_empty());

    let mut aborted = new_task(json!({"kind": "task", "tests": ["ok"]}));
    start(&mut aborted, Some("Plan my week."));
    feed(&mut aborted, reply("Done.", StopReason::Stop));
    let out = feed(&mut aborted, Input::Abort);
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
    assert!(feed(&mut aborted, check(true)).is_empty());

    let mut refused = new_task(json!({"kind": "task"}));
    start(&mut refused, Some("Plan my week."));
    let out = feed(&mut refused, reply("No.", StopReason::Refusal));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Run(RunOutcome::Refused)))
    );
    assert!(!out.iter().any(|e| matches!(e, Effect::Check(_))));
}

#[test]
fn the_model_step_runs_its_own_tools_and_an_abort_goes_to_the_run() {
    let call = Part::ToolCall {
        id: "c1".into(),
        name: "a".into(),
        arguments: json!({"q": "x"}),
        malformed: None,
    };
    let uses_a_tool = Input::ModelDone(Message {
        parts: vec![call],
        stop: StopReason::ToolUse,
        usage: used(),
        failure: None,
    });
    let mut task = new_task(json!({"kind": "task"}));
    start(&mut task, Some("Find x."));
    let out = feed(&mut task, uses_a_tool);
    assert!(matches!(
        &out[1],
        Effect::Append(Record::Run(Entry::Dispatched { call_ids })) if call_ids == &["c1"]
    ));
    assert_eq!(batches(&out), [["c1"]]);
    let out = feed(&mut task, done("c1", json!("found")));
    assert!(matches!(out.last(), Some(Effect::CallModel(_))));
    let out = feed(&mut task, reply("x is found.", StopReason::Stop));
    assert_eq!(ended(&out), Some(&Outcome::Complete));

    let mut task = new_task(json!({"kind": "task"}));
    assert!(feed(&mut task, Input::Abort).is_empty(), "before start");
    start(&mut task, Some("Find x."));
    assert_eq!(feed(&mut task, Input::Abort), [Effect::CancelModel]);
    let out = feed(&mut task, reply("", StopReason::Aborted));
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Run(RunOutcome::Aborted)))
    );
}

#[test]
fn an_abort_cancels_running_data_calls_and_closes_the_rest_at_grace() {
    let steps = json!([
        {"id": "list", "tool": "a", "bind": "rows"},
        {"id": "read", "tool": "b", "for_each": "rows", "bind": "got"},
    ]);
    let mut task = new_task(json!({"steps": steps}));
    start(&mut task, None);
    feed(&mut task, done("list", json!([1, 2])));
    let out = feed(&mut task, Input::Abort);
    assert_eq!(
        out,
        [Effect::CancelTools(vec!["read.0".into(), "read.1".into()])]
    );
    assert!(feed(&mut task, Input::Abort).is_empty());
    feed(&mut task, done("read.0", json!(0)));
    let out = feed(&mut task, Input::GraceOver);
    assert!(matches!(
        &out[0],
        Effect::Append(Record::Result { call_id, reason: Some(Reason::Aborted), .. }) if call_id == "read.1"
    ));
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
}

#[test]
fn resume_closes_dispatched_calls_and_the_run_as_interrupted() {
    let mut task = new_task(json!({"steps": [{"id": "one", "tool": "a", "bind": "found"}]}));
    let records: Vec<Record> = start(&mut task, None)
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Append(record) => Some(record),
            _ => None,
        })
        .collect();
    let closing = resume(&records);
    assert_eq!(
        closing,
        [
            Record::Result {
                call_id: "one".into(),
                result: ToolResult::error(text::INTERRUPTED),
                reason: Some(Reason::Interrupted),
            },
            Record::End(Outcome::Open(Open::Interrupted)),
        ]
    );
    let mut closed = records.clone();
    closed.extend(closing);
    assert!(resume(&closed).is_empty());

    let mut partial = new_task(json!({"steps": [
        {"id": "list", "tool": "a", "bind": "rows"},
        {"id": "read", "tool": "b", "for_each": "rows"},
    ]}));
    let mut effects = start(&mut partial, None);
    effects.extend(feed(&mut partial, done("list", json!([1, 2]))));
    effects.extend(feed(&mut partial, done("read.0", json!(0))));
    let records: Vec<Record> = effects
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Append(record) => Some(record),
            _ => None,
        })
        .collect();
    let closing = resume(&records);
    let closed: Vec<&str> = closing
        .iter()
        .filter_map(|record| match record {
            Record::Result { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(closed, ["read.1"]);

    let answered = [
        records[0].clone(),
        Record::Run(Entry::End(RunOutcome::Answered)),
    ];
    assert_eq!(
        resume(&answered),
        [Record::End(Outcome::Open(Open::Interrupted))],
        "a crash during checks"
    );

    let user = Record::Run(Entry::User {
        text: "hi".into(),
        origin: Origin::Prompt,
    });
    let closing = resume(&[records[0].clone(), user]);
    assert_eq!(
        closing,
        [
            Record::Run(Entry::End(RunOutcome::Interrupted)),
            Record::End(Outcome::Open(Open::Interrupted)),
        ]
    );
}

#[test]
fn a_scoped_task_appends_its_scope_with_the_start_before_any_other_effect() {
    let scope = Scope {
        remote: Some(Remote {
            route: "anthropic".into(),
            account: "0123456789abcdef".into(),
        }),
        profile: None,
    };
    let mut task = new_task(json!({"kind": "task"})).scoped(scope.clone());
    let out = start(&mut task, Some("Plan my week."));
    assert!(matches!(out[0], Effect::Append(Record::Started { .. })));
    assert!(matches!(&out[1], Effect::Append(Record::Scope(s)) if *s == scope));
    assert!(matches!(out[2], Effect::Append(Record::Run(_))));
    assert!(matches!(out[3], Effect::CallModel(_)));

    let mut local = new_task(json!({"kind": "task"}));
    let out = start(&mut local, Some("Plan my week."));
    let scoped = |e: &Effect| matches!(e, Effect::Append(Record::Scope(_)));
    assert!(!out.iter().any(scoped));
}

#[test]
fn a_task_writes_down_what_it_loaded_and_offered_when_it_starts() {
    let look = Call {
        id: String::new(),
        name: "about_june".into(),
        arguments: json!({}),
    };
    for (calls, looks) in [(vec![], false), (vec![look], true)] {
        let mut task = new_task(json!({"kind": "task"})).opening(calls);
        let offered: Vec<String> = task
            .spec
            .config
            .tools
            .iter()
            .map(|t| t.spec().name.clone())
            .collect();
        let out = start(&mut task, Some("Plan my week."));
        let Effect::Append(Record::Started {
            loaded: Some(loaded),
            ..
        }) = &out[0]
        else {
            panic!("{out:?}")
        };
        assert_eq!(loaded.nodes.last().map(String::as_str), Some("proc"));
        assert_eq!((&loaded.tools, loaded.looks), (&offered, looks));
    }
}

#[test]
fn after_an_abort_no_waiting_write_begins() {
    let steps = json!([
        {"id": "list", "tool": "a", "bind": "rows"},
        {"id": "hold", "tool": "w", "for_each": "rows", "args": {"text": "{item}!"}},
    ]);
    let mut task = new_task(json!({"steps": steps}));
    start(&mut task, None);
    let out = feed(&mut task, done("list", json!(["x", "y"])));
    assert_eq!(batches(&out), [["hold.0"]]);
    let out = feed(&mut task, Input::Abort);
    assert_eq!(out, [Effect::CancelTools(vec!["hold.0".into()])]);
    let out = feed(&mut task, done("hold.0", json!(null)));
    assert!(batches(&out).is_empty(), "{out:?}");
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
}
