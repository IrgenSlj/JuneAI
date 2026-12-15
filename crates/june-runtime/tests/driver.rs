//! The driver runs the synthetic nodes in `june-harness/tests/fixtures/` with
//! a scripted model, fake tools behind the tool router, deterministic checks
//! and a fake clock, and a fake host that edits a note only through an
//! approved preview.

mod common;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use common::TempDir;
use june_agent::{Entry, Reason, ToolDef, ToolEffect, ToolResult};
use june_harness::node::{Host, Library, Model, compile};
use june_harness::task::{Approval, Checks, Commit, Input, Open, Outcome, Record, Task, resume};
use june_llm::{Event, FauxProvider, Part, Script, StopReason, ToolSpec};
use june_runtime::{
    Answer, Command, Disk, Driver, Error, Fault, Journal, Memory, Opened, Receipts, Tools,
};
use serde_json::{Value, json};

macro_rules! node_files {
    ($($id:literal),*) => {
        &[$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("../../june-harness/tests/fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("../../june-harness/tests/fixtures/nodes/", $id, "/node.json"))),
        )*]
    };
}

const FILES: &[(&str, &str)] = node_files!(
    "bills",
    "core",
    "days",
    "money",
    "morning-brief",
    "week-planning"
);

const GRACE: Duration = Duration::from_secs(2);

fn tool(name: &str, properties: Value) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("Synthetic {name}."),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
    };
    ToolDef::new(spec, vec![ToolEffect::Read]).unwrap()
}

fn task(target: &str) -> Task {
    let registry = [
        tool(
            "calendar.list",
            json!({"from": {"type": "string"}, "to": {"type": "string"}}),
        ),
        tool("notes.search", json!({})),
        tool("weather.get", json!({"city": {"type": "string"}})),
    ];
    let set =
        |names: &[&str]| -> BTreeSet<String> { names.iter().map(|n| n.to_string()).collect() };
    let granted = set(&["calendar.list", "notes.search", "weather.get"]);
    let variables = set(&["home_city", "today"]);
    let checks = set(&[
        "brief-cites-events",
        "brief-under-120-words",
        "cites-results",
        "keeps-free-evenings",
    ]);
    let host = Host {
        registry: &registry,
        granted: &granted,
        variables: &variables,
        checks: &checks,
    };
    let model = Model {
        name: "m",
        max_tokens: Some(512),
    };
    let library = Library::load(FILES).unwrap();
    Task::new(compile(&library, target, model, host).unwrap())
}

/// Every event ID appears in the answer, earliest event first.
fn cites_events(answer: &str, events: &Value) -> bool {
    let mut events: Vec<&Value> = events.as_array().into_iter().flatten().collect();
    events.sort_by_key(|event| event["at"].as_str());
    let at: Option<Vec<usize>> = events
        .iter()
        .map(|event| answer.find(&format!("[{}]", event["id"].as_str()?)))
        .collect();
    at.is_some_and(|at| at.is_sorted())
}

fn run_checks(checks: &Checks) -> BTreeMap<String, bool> {
    let answer = checks.answer.as_str();
    let events = checks.bindings.get("events").unwrap_or(&Value::Null);
    let results = checks.names.iter().map(|name| {
        let passed = match name.as_str() {
            "brief-cites-events" => cites_events(answer, events),
            "brief-under-120-words" => answer.split_whitespace().count() <= 120,
            "cites-results" => !answer.contains("[]"),
            "keeps-free-evenings" => !answer.contains("evening"),
            other => panic!("unknown check {other}"),
        };
        (name.clone(), passed)
    });
    results.collect()
}

/// A plan note whose host answers `notes.search` with a dry preview and
/// applies it only at the revision the preview was made on.
#[derive(Default)]
struct Note {
    revision: u64,
    /// The person's decision for each park in turn; none leaves it parked.
    decisions: VecDeque<bool>,
    /// Whether someone edits the note while each preview waits.
    drift: VecDeque<bool>,
    shown: Option<Approval>,
    applied: usize,
}

impl Note {
    fn preview(&self) -> Answer {
        Answer::Proposed {
            result: ToolResult::ok("Previewed the plan; nothing is applied yet."),
            proposal: format!("plan@{}", self.revision),
            target: "note:week".into(),
            revision: self.revision,
        }
    }

    fn park(&mut self, approval: Approval) -> Option<Input> {
        if self.drift.pop_front() == Some(true) {
            self.revision += 1;
        }
        self.shown = Some(approval);
        self.decisions.pop_front().map(Input::Decided)
    }

    fn commit(&mut self, approval: &Approval) -> Input {
        let revision = self.revision;
        if approval.revision != revision {
            return Input::Committed(Commit::Stale { revision });
        }
        self.revision += 1;
        self.applied += 1;
        let revision = self.revision;
        Input::Committed(Commit::Done { revision })
    }
}

/// The owner a daemon will be, with fake work: it performs each command
/// and feeds the result back. A call to a tool in `running` never answers.
struct Owner<J> {
    driver: Driver<J, Receipts>,
    faux: FauxProvider,
    tools: Tools,
    running: BTreeSet<&'static str>,
    note: Option<Arc<Mutex<Note>>>,
    executed: Vec<String>,
    inbox: VecDeque<Input>,
    outcome: Option<Outcome>,
    now: Duration,
}

impl<J: Journal> Owner<J> {
    fn new(target: &str, journal: J, replies: Vec<Script>) -> Self {
        Self::gated(target, journal, Receipts::new(), replies)
    }

    fn gated(target: &str, journal: J, gate: Receipts, replies: Vec<Script>) -> Self {
        Self {
            driver: Driver::new(task(target), journal, gate, GRACE),
            faux: FauxProvider::new(replies),
            tools: Tools::new(),
            running: BTreeSet::new(),
            note: None,
            executed: Vec::new(),
            inbox: VecDeque::new(),
            outcome: None,
            now: Duration::ZERO,
        }
    }

    fn start(&mut self, request: Option<&str>) -> Result<(), Error> {
        self.send(start(request))
    }

    /// Grants `name` as a tool that answers every call with `value`.
    fn answer(&mut self, name: &str, value: Value) {
        self.tools.add(name, move |_: &june_agent::Call| {
            Answer::Done(ToolResult {
                structured: Some(value.clone()),
                ..ToolResult::ok("ok")
            })
        });
    }

    /// Delivers `input` and every result it leads to.
    fn send(&mut self, input: Input) -> Result<(), Error> {
        self.inbox.push_back(input);
        while let Some(input) = self.inbox.pop_front() {
            let mut out = Vec::new();
            let result = self.driver.step(input, self.now, &mut out);
            out.into_iter().for_each(|command| self.perform(command));
            result?;
        }
        Ok(())
    }

    fn tick(&mut self, now: Duration) -> Result<(), Error> {
        self.now = now;
        let mut out = Vec::new();
        let result = self.driver.tick(now, &mut out);
        out.into_iter().for_each(|command| self.perform(command));
        result
    }

    fn perform(&mut self, command: Command) {
        match command {
            Command::CallModel(request) => {
                // The receipt for this request was written before it left.
                let sent = self.faux.requests().len();
                assert_eq!(self.driver.gate().admitted().get(sent), Some(&request));
                let Some(Event::Done(message)) = self.faux.respond(&request).pop() else {
                    panic!("faux ends with done")
                };
                self.inbox.push_back(Input::ModelDone(message));
            }
            Command::RunTools(calls) => {
                for call in calls {
                    self.executed.push(call.name.clone());
                    if !self.running.contains(call.name.as_str()) {
                        self.inbox.push_back(self.tools.run(call));
                    }
                }
            }
            Command::Check(checks) => self.inbox.push_back(Input::Checked(run_checks(&checks))),
            Command::Park(approval) => {
                let decided = self.note().park(approval);
                self.inbox.extend(decided);
            }
            Command::Commit(approval) => {
                let committed = self.note().commit(&approval);
                self.inbox.push_back(committed);
            }
            Command::CancelModel | Command::CancelTools(_) => {}
            Command::Done(outcome) => self.outcome = Some(outcome),
        }
    }

    fn model_calls(&self) -> usize {
        self.faux.requests().len()
    }

    fn note(&self) -> MutexGuard<'_, Note> {
        self.note
            .as_ref()
            .expect("only the note previews")
            .lock()
            .unwrap()
    }
}

impl Owner<Memory> {
    fn records(&self) -> &[Record] {
        self.driver.journal().records()
    }
}

fn start(request: Option<&str>) -> Input {
    let variables = [
        ("home_city".to_owned(), json!("Lisbon")),
        ("today".to_owned(), json!("2026-12-15")),
    ];
    Input::Start {
        variables: variables.into(),
        request: request.map(str::to_owned),
    }
}

fn brief<J: Journal>(journal: J, events: Value) -> Owner<J> {
    let reply = Script::text("09:00 Stand-up [e1], then 15:00 Review [e2]. High of 17.");
    let mut owner = Owner::new("morning-brief", journal, vec![reply]);
    owner.answer("calendar.list", events);
    owner.answer("weather.get", json!({"high": 17}));
    owner
}

fn two_events() -> Value {
    json!([
        {"id": "e2", "at": "15:00", "title": "Review"},
        {"id": "e1", "at": "09:00", "title": "Stand-up"},
    ])
}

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
fn a_failed_commit_of_a_model_tool_call_runs_nothing() {
    let search = Script {
        parts: vec![Part::ToolCall {
            id: "c1".into(),
            name: "notes.search".into(),
            arguments: json!({}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        ..Script::text("")
    };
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
    assert_eq!(owner.driver.deadline(), None);
    owner.tick(Duration::from_secs(5)).unwrap();
    assert_eq!(owner.outcome, None, "no deadline before a cancel");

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
    assert_eq!(driver.deadline(), None);

    out.clear();
    driver
        .step(Input::ModelDone(message), secs(6), &mut out)
        .unwrap();
    let aborted = Outcome::Open(Open::Run(june_agent::Outcome::Aborted));
    assert_eq!(out, [Command::Done(aborted)]);
}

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

fn search(call_id: &str) -> Script {
    Script {
        parts: vec![Part::ToolCall {
            id: call_id.into(),
            name: "notes.search".into(),
            arguments: json!({}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        ..Script::text("")
    }
}

fn search_then_answer() -> Vec<Script> {
    vec![search("c1"), Script::text("Two priorities.")]
}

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

fn editor<J: Journal>(journal: J, replies: Vec<Script>) -> Owner<J> {
    let mut owner = Owner::new("week-planning", journal, replies);
    let note = Arc::new(Mutex::new(Note {
        revision: 3,
        ..Note::default()
    }));
    let host = Arc::clone(&note);
    owner
        .tools
        .add("notes.search", move |_: &june_agent::Call| {
            host.lock().unwrap().preview()
        });
    owner.note = Some(note);
    owner
}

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
