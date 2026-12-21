use super::*;

#[test]
fn every_model_request_has_a_receipt_before_it_leaves() {
    let mut owner = Owner::new("week-planning", Memory::new(), search_then_answer());
    owner.answer("notes.search", json!([]));
    owner.start(Some("Plan my week.")).unwrap();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    assert_eq!(owner.model_calls(), 2);
    assert_eq!(owner.driver.gate().admitted(), owner.faux.requests());
}

#[test]
fn a_summary_is_its_own_command_with_a_receipt_before_it_leaves() {
    let replies = vec![
        talk("c1"),
        talk("c2"),
        note("c1 found the long note."),
        talk("c3"),
        note("c2 found it again."),
        Script::text("Two priorities."),
    ];
    let task = task_within("week-planning", Some(CONTEXT));
    let mut owner = Owner::run(task, Memory::new(), Receipts::new(), replies);
    owner.tools.add("notes.search", |_: &june_agent::Call| {
        Answer::Done(ToolResult::ok(&"x".repeat(3000)))
    });
    owner.start(Some("Plan my week.")).unwrap();
    let notes = owner
        .records()
        .iter()
        .filter(|record| matches!(record, Record::Run(Entry::Summary { .. })))
        .count();
    assert_eq!(owner.outcome, Some(Outcome::Complete));
    assert_eq!((notes, owner.summaries), (2, 2));
    assert_eq!(owner.driver.gate().admitted(), owner.faux.requests());
}

/// Holds one talking search with its result, not two, so older replies
/// need summarising.
const CONTEXT: u32 = 2400;

/// A search whose reply first says about 1000 tokens, which clearing cannot
/// remove.
fn talk(call_id: &str) -> Script {
    let mut script = search(call_id);
    script.parts.insert(0, Part::Text("y".repeat(3000)));
    script
}

/// A summary reply, metered like any reply that leads to another request.
fn note(text: &str) -> Script {
    Script {
        usage: Usage {
            input_tokens: Some(400),
            output_tokens: Some(10),
            ..Usage::default()
        },
        ..Script::text(text)
    }
}

#[test]
fn a_failed_receipt_sends_nothing_and_the_task_resumes_interrupted() {
    // The second request carries the search result; its receipt fails.
    let after_a_tool = |request: &june_llm::Request| {
        let result = |input: &june_llm::Input| matches!(input, june_llm::Input::ToolResult { .. });
        request.messages.iter().any(result)
    };
    let gate = Receipts::failing(after_a_tool);
    let mut owner = Owner::gated("week-planning", Memory::new(), gate, search_then_answer());
    owner.answer("notes.search", json!([]));
    let error = owner.start(Some("Plan my week.")).err().unwrap();
    assert!(matches!(error, Error::Receipt(_)), "{error}");
    assert!(error.to_string().starts_with("nothing was sent"), "{error}");
    assert_eq!(owner.model_calls(), 1);
    assert_eq!(owner.executed, ["notes.search"]);
    assert_eq!(owner.driver.gate().admitted().len(), 1);
    // The search result was committed before the receipt was asked for.
    let committed =
        |r: &Record| matches!(r, Record::Run(Entry::Result { call_id, .. }) if call_id == "c1");
    assert!(owner.records().iter().any(committed));
    assert_eq!(
        resume(owner.records()),
        [
            Record::Run(Entry::End(june_agent::Outcome::Interrupted)),
            Record::End(Outcome::Open(Open::Interrupted)),
        ]
    );
    assert!(matches!(owner.send(Input::Abort), Err(Error::Poisoned)));
}

#[test]
fn journal_receipt_refusal_and_provider_failures_stay_distinct() {
    let any = |_: &[Record]| true;
    let mut journal = Owner::new("week-planning", Memory::failing(Fault::Lost, any), vec![]);
    let journal = journal.start(Some("Plan my week.")).err().unwrap();
    assert!(matches!(journal, Error::Journal(_)), "{journal}");

    let gate = Receipts::failing(|_| true);
    let mut receipt = Owner::gated("week-planning", Memory::new(), gate, vec![]);
    let receipt = receipt.start(Some("Plan my week.")).err().unwrap();
    assert!(matches!(receipt, Error::Receipt(_)), "{receipt}");
    assert_ne!(journal.to_string(), receipt.to_string());

    // A call outside the granted tools is refused as a result and never
    // reaches the host; the run goes on.
    let mut replies = search_then_answer();
    let Part::ToolCall { name, .. } = &mut replies[0].parts[0] else {
        unreachable!()
    };
    *name = "files.delete".into();
    let mut refusal = Owner::new("week-planning", Memory::new(), replies);
    refusal.start(Some("Plan my week.")).unwrap();
    assert!(refusal.executed.is_empty());
    let refused = |r: &Record| {
        matches!(
            r,
            Record::Run(Entry::Result {
                reason: Some(Reason::Rejected),
                ..
            })
        )
    };
    assert!(refusal.records().iter().any(refused));
    assert_eq!(refusal.outcome, Some(Outcome::Complete));

    let failed = Script {
        stop: StopReason::Error,
        ..Script::text("")
    };
    let mut provider = Owner::new("week-planning", Memory::new(), vec![failed]);
    provider.start(Some("Plan my week.")).unwrap();
    let Some(Outcome::Open(Open::Run(june_agent::Outcome::Failed(failure)))) = provider.outcome
    else {
        panic!("{:?}", provider.outcome)
    };
    assert!(
        matches!(failure, june_llm::Failure::Provider(_)),
        "{failure:?}"
    );
}

#[test]
fn a_grant_withdrawn_after_compiling_is_refused_before_the_tool_runs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let mut owner = Owner::new("week-planning", Memory::new(), search_then_answer());
    owner
        .tools
        .add("notes.search", move |_: &june_agent::Call| {
            counted.fetch_add(1, Ordering::SeqCst);
            Answer::Done(ToolResult::ok("ok"))
        });
    // The person withdraws the grant the task was compiled with.
    owner.tools.revoke("notes.search");
    owner.start(Some("Plan my week.")).unwrap();
    let offered = |request: &june_llm::Request| {
        let search = |tool: &ToolSpec| tool.name == "notes.search";
        request.tools.iter().any(search)
    };
    assert!(offered(&owner.faux.requests()[0]));
    assert_eq!(owner.executed, ["notes.search"]);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "the tool never sees the call"
    );
    let refused = |r: &Record| {
        matches!(r, Record::Run(Entry::Result { call_id, result, reason: None, .. })
            if call_id == "c1" && result.is_error && result.content.contains("not granted"))
    };
    assert!(owner.records().iter().any(refused));
    assert_eq!(owner.outcome, Some(Outcome::Complete));
}
