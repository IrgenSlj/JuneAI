use super::*;

fn dispatches_weather(group: &[Record]) -> bool {
    group
        .iter()
        .any(|record| matches!(record, Record::Dispatched { step, .. } if step == "weather"))
}

#[test]
fn the_morning_brief_completes_in_one_sync_per_wait() {
    let mut owner = brief(Memory::new(), two_events());
    owner.start(None).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    assert_eq!(owner.executed, ["calendar.list", "weather.get"]);
    assert_eq!(owner.model_calls(), 1);
    // One sync before each data call, the model call, the checks and the end.
    assert_eq!(owner.driver.journal().commits(), 5);
    assert!(owner.driver.is_done());
    assert_eq!(
        owner.records().last(),
        Some(&Record::End(Outcome::Complete))
    );
    assert!(resume(owner.records()).is_empty());
}

#[test]
fn an_empty_calendar_ends_silently_without_a_model_call() {
    let mut owner = brief(Memory::new(), json!([]));
    owner.start(None).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Silent));
    assert_eq!(owner.model_calls(), 0);
    assert_eq!(owner.driver.journal().commits(), 3);
}

#[test]
fn a_failed_dispatch_commit_runs_nothing_and_resumes_interrupted() {
    // A lost group takes the calendar result with it; a kept one leaves the
    // weather call dispatched. Either way it never runs.
    for (fault, open_call) in [(Fault::Lost, "events"), (Fault::Kept, "weather")] {
        let mut owner = brief(Memory::failing(fault, dispatches_weather), two_events());
        assert!(matches!(owner.start(None), Err(Error::Journal(_))));
        assert_eq!(owner.executed, ["calendar.list"], "weather never runs");
        assert_eq!(owner.model_calls(), 0);
        assert!(matches!(owner.send(Input::Abort), Err(Error::Poisoned)));
        assert_eq!(owner.driver.deadline(), None);
        assert!(matches!(owner.tick(GRACE), Err(Error::Poisoned)));
        let closing = resume(owner.records());
        assert!(
            matches!(
                &closing[..],
                [
                    Record::Result { call_id, reason: Some(Reason::Interrupted), .. },
                    Record::End(Outcome::Open(Open::Interrupted)),
                ] if call_id == open_call
            ),
            "{fault:?}: {closing:?}"
        );
    }
}

#[test]
fn a_failed_end_commit_releases_no_outcome() {
    let ends = |group: &[Record]| group.iter().any(|r| matches!(r, Record::End(_)));
    for fault in [Fault::Lost, Fault::Kept] {
        let mut owner = brief(Memory::failing(fault, ends), two_events());
        assert!(matches!(owner.start(None), Err(Error::Journal(_))));
        assert_eq!(owner.outcome, None, "{fault:?}");
        // A kept end is found on reopening; a lost one leaves the checks open.
        let closing = resume(owner.records());
        match fault {
            Fault::Kept => assert!(closing.is_empty()),
            Fault::Lost => assert_eq!(closing, [Record::End(Outcome::Open(Open::Interrupted))]),
        }
    }
}

#[test]
fn a_failed_first_commit_makes_no_model_call() {
    let reply = Script::text("Two priorities.");
    let journal = Memory::failing(Fault::Lost, |_| true);
    let mut owner = Owner::new("week-planning", journal, vec![reply]);
    assert!(matches!(
        owner.start(Some("Plan my week.")),
        Err(Error::Journal(_))
    ));
    assert_eq!(owner.model_calls(), 0);
    assert!(owner.records().is_empty());
    assert!(resume(owner.records()).is_empty());

    let reply = Script::text("Two priorities, free evenings kept.");
    let mut owner = Owner::new("week-planning", Memory::new(), vec![reply]);
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(owner.model_calls(), 1);
    assert_eq!(
        owner.outcome,
        Some(Outcome::Open(Open::Checks(vec![
            "keeps-free-evenings".into()
        ])))
    );
}

#[test]
fn a_scope_commits_with_the_start_before_the_model_call() {
    let scope = Scope {
        remote: Some(Remote {
            route: "anthropic".into(),
            account: "0123456789abcdef".into(),
        }),
        profile: None,
    };
    let scoped = |group: &[Record]| group.iter().any(|r| matches!(r, Record::Scope(_)));
    let reply = || vec![Script::text("Two priorities.")];
    let task = || task("week-planning").scoped(scope.clone());
    let journal = Memory::failing(Fault::Lost, scoped);
    let mut owner = Owner::run(task(), journal, Receipts::new(), reply());
    assert!(owner.start(Some("Plan my week.")).is_err());
    assert_eq!(owner.model_calls(), 0);

    let mut owner = Owner::run(task(), Memory::new(), Receipts::new(), reply());
    owner.start(Some("Plan my week.")).unwrap();
    assert!(matches!(owner.records()[0], Record::Started { .. }));
    assert_eq!(owner.records()[1], Record::Scope(scope));
}

#[test]
fn a_failed_commit_of_a_model_tool_call_runs_nothing() {
    let search = search("c1");
    let dispatch = |group: &[Record]| {
        let dispatched = |r: &Record| matches!(r, Record::Run(Entry::Dispatched { .. }));
        group.iter().any(dispatched)
    };
    let journal = Memory::failing(Fault::Lost, dispatch);
    let mut owner = Owner::new("week-planning", journal, vec![search]);
    owner.answer("notes.search", json!([]));
    assert!(matches!(
        owner.start(Some("Plan my week.")),
        Err(Error::Journal(_))
    ));
    assert!(owner.executed.is_empty());
    // The reply shared the failed group, so the run resumes after the prompt.
    assert_eq!(owner.driver.journal().commits(), 1);
    assert_eq!(
        resume(owner.records()),
        [
            Record::Run(Entry::End(june_agent::Outcome::Interrupted)),
            Record::End(Outcome::Open(Open::Interrupted)),
        ]
    );
}

#[test]
fn an_abort_closes_a_hung_data_call_when_the_grace_window_ends() {
    let mut owner = brief(Memory::new(), two_events());
    owner.running.insert("weather.get");
    owner.start(None).unwrap();
    assert_eq!(
        owner.driver.deadline(),
        Some(Duration::from_secs(60)),
        "wall"
    );
    owner.tick(Duration::from_secs(5)).unwrap();
    assert_eq!(owner.outcome, None, "nothing due before a cancel");

    owner.now = Duration::from_secs(10);
    owner.send(Input::Abort).unwrap();
    assert_eq!(owner.driver.deadline(), Some(Duration::from_secs(12)));
    owner.now = Duration::from_secs(11);
    owner.send(Input::Abort).unwrap();
    owner.tick(Duration::from_secs(11)).unwrap();
    assert_eq!(owner.outcome, None, "still inside the window");
    assert_eq!(owner.driver.deadline(), Some(Duration::from_secs(12)));

    owner.tick(Duration::from_secs(12)).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Open(Open::Aborted)));
    assert_eq!(owner.driver.deadline(), None);
    assert!(owner.records().iter().any(|record| matches!(
        record,
        Record::Result { call_id, reason: Some(Reason::Aborted), .. } if call_id == "weather"
    )));
    assert!(resume(owner.records()).is_empty());
}

#[test]
fn a_model_abort_sets_no_deadline() {
    let secs = Duration::from_secs;
    let gate = Receipts::new();
    let mut driver = Driver::new(task("week-planning"), Memory::new(), gate, GRACE);
    let mut out = Vec::new();
    driver
        .step(start(Some("Plan my week.")), secs(0), &mut out)
        .unwrap();
    let [Command::CallModel(request)] = &out[..] else {
        panic!("one model call: {out:?}")
    };
    let mut faux = FauxProvider::new(vec![Script::text("Half a plan.")]);
    let Some(Event::Done(message)) = faux.respond(request).pop() else {
        panic!("faux ends with done")
    };

    out.clear();
    driver.step(Input::Abort, secs(5), &mut out).unwrap();
    assert_eq!(out, [Command::CancelModel]);
    assert_eq!(driver.deadline(), Some(secs(120)), "wall only");

    out.clear();
    driver
        .step(Input::ModelDone(message), secs(6), &mut out)
        .unwrap();
    let aborted = Outcome::Open(Open::Run(june_agent::Outcome::Aborted));
    assert_eq!(out, [Command::Done(aborted)]);
}
