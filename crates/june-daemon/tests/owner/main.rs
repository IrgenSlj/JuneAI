//! The daemon owns a conversation's tasks: its journal file in a temporary
//! vault, the vault's receipt log behind the gate and synthetic tools. The
//! live test runs the morning brief on a local model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use june_agent::{Entry, ToolDef, ToolEffect, ToolResult};
use june_core::{IdKind, format_id, payload_mac};
use june_daemon::net::HttpClient;
use june_daemon::owner::{
    Conversation, Model, Ports, ProviderModel, ReceiptLog, Stopped, journal_path,
};
use june_daemon::providers::{self, Provider};
use june_daemon::receipts;
use june_harness::node::{Host, Library, Model as Profile, compile};
use june_harness::task::{Checks, Meter, Open, Outcome, Record, Task};
use june_llm::{
    Event, FauxProvider, Message, Part, Protocol, Request, Script, StopReason, ToolSpec, Usage,
};
use june_runtime::{Answer, Disk, Follow, Tools};
use serde_json::{Value, json};

mod scheduled;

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

/// Set in the child process of the kill test: the vault it runs in.
const CHILD: &str = "JUNE_OWNER_CHILD";

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = format!(
            "june-owner-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        let path = std::env::temp_dir().join(unique);
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn conversation_id() -> String {
    format_id(IdKind::Thread, 1_765_000_000_000, 42)
}

fn tool(name: &str, properties: Value) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("Synthetic {name}."),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
    };
    ToolDef::new(spec, vec![ToolEffect::Read]).unwrap()
}

fn brief(model: &str, disable_thinking: bool) -> Task {
    node(
        "morning-brief",
        model,
        None,
        &["calendar.list", "weather.get"],
        disable_thinking,
    )
}

/// Node `target` of the fixture library for `model`, with `granted` tools
/// and requests fitted to `context`.
fn node(
    target: &str,
    model: &str,
    context: Option<u32>,
    granted: &[&str],
    disable_thinking: bool,
) -> Task {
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
    let host = Host {
        registry: &registry,
        granted: &set(granted),
        variables: &set(&["home_city", "today"]),
        checks: &set(&[
            "brief-cites-events",
            "brief-under-120-words",
            "cites-results",
            "keeps-free-evenings",
        ]),
    };
    let profile = Profile {
        name: model,
        max_tokens: Some(2000),
        disable_thinking,
        context,
    };
    let library = Library::load(FILES).unwrap();
    let meter = Meter {
        protocol: Protocol::OpenAiCompatible,
        price: None,
    };
    let mut spec = compile(&library, target, profile, host).unwrap();
    if target == "morning-brief" {
        spec.checks.insert("brief-no-action-claim".into());
    }
    Task::new(spec, meter)
}

fn variables() -> BTreeMap<String, Value> {
    [
        ("home_city".to_owned(), json!("Lisbon")),
        ("today".to_owned(), json!("2026-12-15")),
    ]
    .into()
}

/// Synthetic data: two events and a forecast.
fn tools() -> Tools {
    let answer = |value: Value| {
        move |_: &june_agent::Call| {
            Answer::Done(ToolResult {
                structured: Some(value.clone()),
                ..ToolResult::ok(&value.to_string())
            })
        }
    };
    let mut tools = Tools::new();
    tools.add(
        "calendar.list",
        answer(json!([
            {"id": "e2", "at": "15:00", "title": "Design review"},
            {"id": "e1", "at": "09:00", "title": "Stand-up"},
        ])),
    );
    tools.add(
        "weather.get",
        answer(json!({"high_c": 17, "sky": "rain after 14:00"})),
    );
    tools
}

/// Every event ID appears in brackets, earliest event first.
fn cites_events(answer: &str, events: &Value) -> bool {
    let mut events: Vec<&Value> = events.as_array().into_iter().flatten().collect();
    events.sort_by_key(|event| event["at"].as_str());
    let at: Option<Vec<usize>> = events
        .iter()
        .map(|event| answer.find(&format!("[{}]", event["id"].as_str()?)))
        .collect();
    at.is_some_and(|at| at.is_sorted())
}

#[test]
fn the_read_only_brief_rejects_claims_that_a_meeting_changed_or_already_happened() {
    for answer in [
        "09:00 Stand-up [e1]. I attended the stand-up.",
        "I skipped the design review [e2] because of the rain.",
        "Stand-up [e1] completed.",
        "I cancelled the meeting [e2].",
        "Design review [e2] was rescheduled.",
    ] {
        assert!(!brief_has_no_action_claim(answer), "{answer}");
    }
    for answer in [
        "09:00 Stand-up [e1]. 15:00 Design review [e2]. Rain after 14:00.",
        "Consider rescheduling the design review [e2] because of the rain.",
    ] {
        assert!(brief_has_no_action_claim(answer), "{answer}");
    }
}

/// The fixture has only read tools. Flag the past-tense action words seen
/// in failed briefs. Free-form claims outside this vocabulary need review.
fn brief_has_no_action_claim(answer: &str) -> bool {
    !answer.split(|c: char| !c.is_alphabetic()).any(|word| {
        matches!(
            word.to_ascii_lowercase().as_str(),
            "attended" | "skipped" | "completed" | "canceled" | "cancelled" | "rescheduled"
        )
    })
}

fn check(checks: &Checks) -> BTreeMap<String, bool> {
    let answer = checks.answer.as_str();
    let events = checks.bindings.get("events").unwrap_or(&Value::Null);
    let results = checks.names.iter().map(|name| {
        let passed = match name.as_str() {
            "brief-cites-events" => cites_events(answer, events),
            "brief-no-action-claim" => brief_has_no_action_claim(answer),
            "brief-under-120-words" => answer.split_whitespace().count() <= 120,
            "cites-results" => !answer.contains("[]"),
            other => panic!("unknown check {other}"),
        };
        (name.clone(), passed)
    });
    results.collect()
}

fn ollama() -> Provider {
    let host = providers::ollama_from_env(std::env::var("OLLAMA_HOST").ok().as_deref());
    let preset = providers::presets(host.as_deref())
        .into_iter()
        .find(|preset| preset.route.id == "ollama")
        .unwrap();
    Provider {
        route: preset.route,
        base_url: preset.base_url,
        protocol: preset.protocol,
        key: None,
    }
}

/// The receipt lines in the vault, read without the daemon.
fn receipts(root: &Path) -> Vec<Value> {
    let mut lines = Vec::new();
    for file in june_daemon::vault::receipt_files(root) {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        lines.extend(text.lines().map(|line| serde_json::from_str(line).unwrap()));
    }
    lines
}

fn records(root: &Path) -> Vec<Record> {
    Disk::open(&journal_path(root, &conversation_id()))
        .unwrap()
        .records
}

fn run(
    conversation: &mut Conversation,
    task: Task,
    model: &mut dyn Model,
    gate: &mut ReceiptLog,
) -> Stopped {
    let ports = Ports {
        model,
        gate,
        tools: &mut tools(),
        check: &mut check,
        interrupted: &|| false,
    };
    conversation.run(task, variables(), None, ports).unwrap()
}

#[test]
fn a_second_owner_of_a_conversation_is_refused() {
    let vault = TempDir::new();
    let first = Conversation::open(&vault.0, &conversation_id()).unwrap();
    let second = Conversation::open(&vault.0, &conversation_id())
        .err()
        .unwrap();
    assert_eq!(second.kind(), std::io::ErrorKind::WouldBlock);
    drop(first);
    assert!(Conversation::open(&vault.0, &conversation_id()).is_ok());
    let escape = Conversation::open(&vault.0, "../outside").err().unwrap();
    assert_eq!(escape.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn each_request_leaves_after_its_receipt_and_the_log_verifies() {
    let vault = TempDir::new();
    let root = vault.0.clone();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let provider = ollama();
    let mut gate = ReceiptLog::new(
        &root,
        runtime.handle().clone(),
        &conversation_id(),
        &provider,
    );
    let look = Script {
        parts: vec![Part::ToolCall {
            id: "c1".into(),
            name: "weather.get".into(),
            arguments: json!({"city": "Lisbon"}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        usage: Usage {
            input_tokens: Some(300),
            output_tokens: Some(20),
            ..Usage::default()
        },
        cut: false,
    };
    let answer = Script::text("09:00 Stand-up [e1], 15:00 Design review [e2]. Rain after 14:00.");
    let mut faux = FauxProvider::new(vec![look, answer]);
    let mut model = |request: &Request, _: Option<Instant>| -> Message {
        // This request's receipt is durable before it leaves.
        assert_eq!(receipts(&root).len(), faux.requests().len() + 1);
        let Some(Event::Done(message)) = faux.respond(request).pop() else {
            panic!("faux ends with done")
        };
        message
    };
    let mut conversation = Conversation::open(&root, &conversation_id()).unwrap();
    let task = brief("qwen3:8b", false);
    let stopped = run(&mut conversation, task, &mut model, &mut gate);
    assert_eq!(stopped, Stopped::Done(Outcome::Complete));

    let sent = faux.requests().to_vec();
    let lines = receipts(&root);
    assert_eq!((sent.len(), lines.len()), (2, 2));
    let salt = runtime.block_on(receipts::salt(&root, &conversation_id()));
    let salt = salt.unwrap().expect("the conversation's salt");
    for (request, line) in sent.iter().zip(&lines) {
        let body = june_llm::encode(Protocol::OpenAiCompatible, request).body;
        let mac = payload_mac(&salt, &serde_json::from_slice(&body).unwrap());
        assert_eq!(line["payloadMac"], json!(mac));
        assert_eq!(line["targets"], json!([conversation_id()]));
        assert_eq!(line["meta"]["leavesDevice"], json!(false));
        assert_eq!(line["meta"]["bytes"], json!(body.len()));
    }
    let verified = runtime.block_on(receipts::verify(&root)).unwrap();
    assert!(verified.ok && verified.count == 2);
}

/// A model that answers from a script and notes, for each request, the live
/// base it was given and the records the journal held as it was sent.
struct Watched<'a> {
    faux: FauxProvider,
    root: &'a Path,
    calls: Vec<(Option<u64>, u64)>,
}

impl Model for Watched<'_> {
    fn complete(&mut self, request: &Request, _: Option<Instant>, live: Option<u64>) -> Message {
        // The owner holds the journal, so this reads it as a follower.
        let path = journal_path(self.root, &conversation_id());
        let held = Follow::open(&path).unwrap().read().unwrap().len();
        self.calls.push((live, held as u64));
        let Some(Event::Done(message)) = self.faux.respond(request).pop() else {
            panic!("faux ends with done")
        };
        message
    }
}

#[test]
fn each_reply_streams_after_the_records_before_it_and_a_summary_streams_nothing() {
    let vault = TempDir::new();
    let root = vault.0.clone();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let mut gate = ReceiptLog::new(
        &root,
        runtime.handle().clone(),
        &conversation_id(),
        &ollama(),
    );
    let usage = |input| Usage {
        input_tokens: Some(input),
        output_tokens: Some(10),
        ..Usage::default()
    };
    let search = |id: &str| Script {
        parts: vec![Part::ToolCall {
            id: id.into(),
            name: "notes.search".into(),
            arguments: json!({}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        usage: usage(40),
        cut: false,
    };
    // A summary reply, metered like any reply that leads to another request.
    let note = |text: &str| Script {
        usage: usage(400),
        ..Script::text(text)
    };
    let replies = vec![
        search("c1"),
        search("c2"),
        note("c1 found the long note."),
        search("c3"),
        note("c2 found it again."),
        Script::text("Two priorities."),
        Script::text("One more."),
        Script::text("After a reopen."),
    ];
    let mut model = Watched {
        faux: FauxProvider::new(replies),
        root: &root,
        calls: Vec::new(),
    };
    let mut tools = Tools::new();
    tools.add("notes.search", |_: &june_agent::Call| {
        Answer::Done(ToolResult::ok(&"x".repeat(3000)))
    });
    let mut pass = |checks: &Checks| checks.names.iter().map(|n| (n.clone(), true)).collect();
    let granted = ["calendar.list", "notes.search", "weather.get"];
    let mut conversation = Conversation::open(&root, &conversation_id()).unwrap();
    // A task that summarises, one after it, and one after a reopen.
    for (context, reopen) in [(Some(500), false), (None, false), (None, true)] {
        if reopen {
            drop(conversation);
            conversation = Conversation::open(&root, &conversation_id()).unwrap();
        }
        let ports = Ports {
            model: &mut model,
            gate: &mut gate,
            tools: &mut tools,
            check: &mut pass,
            interrupted: &|| false,
        };
        let task = node("week-planning", "m", context, &granted, false);
        let request = Some("Plan my week.".to_owned());
        let stopped = conversation.run(task, variables(), request, ports).unwrap();
        assert_eq!(stopped, Stopped::Done(Outcome::Complete));
    }
    drop(conversation);
    let summaries = records(&root)
        .iter()
        .filter(|record| matches!(record, Record::Run(Entry::Summary { .. })))
        .count();
    let quiet = model
        .calls
        .iter()
        .filter(|(live, _)| live.is_none())
        .count();
    assert_eq!((model.calls.len(), summaries, quiet), (8, 2, 2));
    for (live, held) in &model.calls {
        assert!(
            live.is_none_or(|base| base == *held),
            "{live:?} after {held}"
        );
    }
}

/// The child process runs the brief until its model call, then waits to be
/// killed; the parent reopens the conversation after the kill.
#[test]
fn a_killed_owner_resumes_interrupted_and_repeats_no_call() {
    if let Ok(root) = std::env::var(CHILD) {
        let root = PathBuf::from(root);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut gate = ReceiptLog::new(
            &root,
            runtime.handle().clone(),
            &conversation_id(),
            &ollama(),
        );
        let mut conversation = Conversation::open(&root, &conversation_id()).unwrap();
        let mut model = |_: &Request, _: Option<Instant>| -> Message {
            std::fs::write(root.join("in-model"), b"").unwrap();
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        };
        run(
            &mut conversation,
            brief("qwen3:8b", false),
            &mut model,
            &mut gate,
        );
        unreachable!("the model call never returns");
    }
    let vault = TempDir::new();
    let root = vault.0.clone();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "a_killed_owner_resumes_interrupted_and_repeats_no_call",
            "--exact",
        ])
        .env(CHILD, &root)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let waited = Instant::now();
    while !root.join("in-model").exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "the child exited early"
        );
        assert!(
            waited.elapsed() < Duration::from_secs(60),
            "the child never reached the model"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    child.kill().unwrap();
    child.wait().unwrap();

    assert_eq!(receipts(&root).len(), 1);
    // Windows may release a dead process's lock a moment after it exits.
    let reopened = (0..50).find_map(|_| {
        let opened = Conversation::open(&root, &conversation_id());
        if opened.is_err() {
            std::thread::sleep(Duration::from_millis(100));
        }
        opened.ok()
    });
    let conversation = reopened.expect("the dead owner's lock is released");
    assert_eq!(
        conversation.recovered(),
        Some(&Outcome::Open(Open::Interrupted))
    );
    drop(conversation);

    let records = records(&root);
    let starts = records
        .iter()
        .filter(|r| matches!(r, Record::Started { .. }))
        .count();
    let calls: usize = records
        .iter()
        .map(|record| match record {
            Record::Dispatched { calls, .. } => calls.len(),
            _ => 0,
        })
        .sum();
    let results = records
        .iter()
        .filter(|r| matches!(r, Record::Result { .. }))
        .count();
    assert_eq!((starts, calls, results), (1, 2, 2));
    assert_eq!(
        records.last(),
        Some(&Record::End(Outcome::Open(Open::Interrupted)))
    );
    // Reopening sent nothing and ran nothing.
    assert_eq!(receipts(&root).len(), 1);
    assert!(
        Conversation::open(&root, &conversation_id())
            .unwrap()
            .recovered()
            .is_none()
    );
}

mod live;
