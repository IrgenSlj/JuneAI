//! The driver runs the synthetic nodes in `june-harness/tests/fixtures/` with
//! a scripted model, fake tools behind the tool router, deterministic checks
//! and a fake clock, and a fake host that edits a note only through an
//! approved preview.

#[path = "../common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use common::TempDir;
use june_agent::{Entry, Reason, ToolDef, ToolEffect, ToolResult};
use june_harness::node::{Host, Library, Model, compile};
use june_harness::task::{
    Approval, Checks, Commit, Input, Limit, Meter, Open, Outcome, Pricing, Record, Remote, Scope,
    Task, resume,
};
use june_llm::{Event, FauxProvider, Part, Protocol, Script, StopReason, ToolSpec, Usage};
use june_runtime::{
    Answer, Command, Disk, Driver, Error, Fault, Journal, Memory, Opened, Receipts, Tools,
};
use serde_json::{Value, json};

macro_rules! node_files {
    ($($id:literal),*) => {
        &[$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("../../../june-harness/tests/fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("../../../june-harness/tests/fixtures/nodes/", $id, "/node.json"))),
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
    task_within(target, None)
}

/// The task for `target`, compiled for a model that fits `context` tokens.
fn task_within(target: &str, context: Option<u32>) -> Task {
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
        sources: &BTreeSet::new(),
    };
    let model = Model {
        name: "m",
        max_tokens: Some(512),
        disable_thinking: false,
        context,
    };
    let library = Library::load(FILES).unwrap();
    let meter = Meter {
        protocol: Protocol::OpenAiCompatible,
        price: Pricing::Free,
    };
    Task::new(compile(&library, target, None, model, host).unwrap(), meter)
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
    /// Model requests that came as `Summarise`.
    summaries: usize,
}

impl<J: Journal> Owner<J> {
    fn new(target: &str, journal: J, replies: Vec<Script>) -> Self {
        Self::gated(target, journal, Receipts::new(), replies)
    }

    fn gated(target: &str, journal: J, gate: Receipts, replies: Vec<Script>) -> Self {
        Self::run(task(target), journal, gate, replies)
    }

    fn run(task: Task, journal: J, gate: Receipts, replies: Vec<Script>) -> Self {
        Self {
            driver: Driver::new(task, journal, gate, GRACE),
            faux: FauxProvider::new(replies),
            tools: Tools::new(),
            running: BTreeSet::new(),
            note: None,
            executed: Vec::new(),
            inbox: VecDeque::new(),
            outcome: None,
            now: Duration::ZERO,
            summaries: 0,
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
        if matches!(command, Command::Summarise(_)) {
            self.summaries += 1;
        }
        match command {
            Command::CallModel(request) | Command::Summarise(request) => {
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

fn search(call_id: &str) -> Script {
    Script {
        parts: vec![Part::ToolCall {
            id: call_id.into(),
            name: "notes.search".into(),
            arguments: json!({}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        // A reply that leads to another request must report its usage.
        usage: Usage {
            input_tokens: Some(40),
            output_tokens: Some(8),
            ..Usage::default()
        },
        cut: false,
    }
}

fn search_then_answer() -> Vec<Script> {
    vec![search("c1"), Script::text("Two priorities.")]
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

mod commit;
mod gate;
mod journal;
mod park;
mod wall;
