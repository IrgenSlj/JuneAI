//! One catalog of tools and checks behind every task start: a brief started
//! over HTTP and a turn from `june chat`'s console compile against it, run
//! its tools and checks, and lose a revoked tool before its next call.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use june_agent::{Call, Entry, ToolResult};
use june_core::{IdKind, format_id};
use june_daemon::console::seed;
use june_harness::task::{Outcome, Record};
use june_runtime::{Answer, Follow};
use serde_json::json;
use tokio::sync::mpsc;

use super::brief;
use super::console::{console, lines};
use super::*;

/// A catalog with the brief's read tools and checks. The calendar answers
/// with `agenda` and counts its calls in `calls`.
pub(super) fn catalog(agenda: Arc<Mutex<Value>>, calls: Arc<AtomicUsize>) -> Catalog {
    let answer = |value: Value| {
        Answer::Done(ToolResult {
            structured: Some(value.clone()),
            ..ToolResult::ok(&value.to_string())
        })
    };
    let mut catalog = Catalog::default();
    let calendar = brief::tool(
        "calendar.list",
        json!({"from": {"type": "string"}, "to": {"type": "string"}}),
    );
    let read = move |_: &BTreeSet<String>| {
        let (agenda, calls) = (Arc::clone(&agenda), Arc::clone(&calls));
        move |_: &Call| {
            calls.fetch_add(1, Ordering::SeqCst);
            answer(agenda.lock().unwrap().clone())
        }
    };
    catalog.tool(calendar.clone(), read).unwrap();
    let weather = brief::tool("weather.get", json!({"city": {"type": "string"}}));
    catalog
        .tool(weather, move |_: &BTreeSet<String>| {
            move |_: &Call| answer(brief::forecast())
        })
        .unwrap();
    for name in [
        "brief-cites-events",
        "brief-under-120-words",
        "cites-results",
    ] {
        catalog
            .check(name, move |checks| brief::passes(name, checks))
            .unwrap();
    }
    let duplicate = catalog.tool(calendar, move |_: &BTreeSet<String>| {
        move |_: &Call| answer(Value::Null)
    });
    assert_eq!(duplicate.unwrap_err().0, "calendar.list");
    let duplicate = catalog.check("cites-results", |_| true);
    assert_eq!(duplicate.unwrap_err().0, "cites-results");
    catalog
}

/// The conversation's journal once its task has ended.
pub(super) async fn ended(vault: &std::path::Path, id: &str) -> Vec<Record> {
    let path = vault.join("journals").join(format!("{id}.jsonl"));
    let path = &path;
    let what = format!("the task in {id} never ended");
    wait_until(&what, Duration::from_secs(5), || async move {
        let records = Follow::open(path).ok()?.read().ok()?;
        matches!(records.last(), Some(Record::End(_))).then_some(records)
    })
    .await
}

pub(super) async fn receipts(port: u16) -> u64 {
    let verified = json(&post(port, "/api/receipts/verify", "{}").await);
    assert_eq!(verified["ok"].as_bool(), Some(true), "{verified}");
    verified["count"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_brief_cites_both_events_and_an_empty_agenda_reaches_no_model() {
    let reply = ScriptedTurn {
        chunks: vec!["09:00 Stand-up [e1]. 15:00 Design review [e2]. Rain after 14:00.".into()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply]).await;
    let agenda = Arc::new(Mutex::new(brief::events()));
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = Arc::new(catalog(Arc::clone(&agenda), Arc::clone(&calls)));
    let fixture = ProviderFixture::with_catalog(url, catalog).await;
    let port = fixture.open_vault().await;
    for (path, text) in brief::FILES {
        let file = fixture.vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let body = json!({
        "route": "ollama",
        "model": "m",
        "target": "morning-brief",
        "variables": {"home_city": "Lisbon", "today": "2026-12-15"},
    })
    .to_string();
    let brief_in = |n| format_id(IdKind::Thread, 1_765_000_000_000, n);

    let busy = brief_in(1);
    let started = post(port, &format!("/api/threads/{busy}/tasks"), &body).await;
    assert_eq!(started.status, 202, "{}", started.body);
    let records = ended(&fixture.vault, &busy).await;
    let checked: Vec<(&str, bool)> = records
        .iter()
        .filter_map(|record| match record {
            Record::Checked { check, passed } => Some((check.as_str(), *passed)),
            _ => None,
        })
        .collect();
    let passed = [
        ("brief-cites-events", true),
        ("brief-under-120-words", true),
        ("cites-results", true),
    ];
    assert_eq!(checked, passed);
    assert_eq!(records.last(), Some(&Record::End(Outcome::Complete)));
    let requests = upstream.await.unwrap();
    let asked = requests[0].to_string();
    assert!(asked.contains("Stand-up") && asked.contains("rain after 14:00"));
    assert_eq!(receipts(port).await, 1, "one model request");

    *agenda.lock().unwrap() = json!([]);
    let quiet = brief_in(2);
    let started = post(port, &format!("/api/threads/{quiet}/tasks"), &body).await;
    assert_eq!(started.status, 202, "{}", started.body);
    let records = ended(&fixture.vault, &quiet).await;
    assert_eq!(records.last(), Some(&Record::End(Outcome::Silent)));
    assert_eq!(receipts(port).await, 1, "no model request");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    fixture.server.close().await;
}

/// A model upstream that withdraws the calendar's grant as its first
/// request arrives and answers it with a call to the calendar; it answers
/// the next with text. It hands back both requests.
async fn revoking_provider(catalog: Arc<Catalog>) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    let call = json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
        "function": {"name": "calendar.list", "arguments": "{}"}}]});
    let text = json!({"content": "I cannot read the calendar now."});
    let turns = vec![(call, "tool_calls"), (text, "stop")];
    scripted(turns, move || catalog.revoke("calendar.list")).await
}

/// A provider that answers each request with the next of `turns`, a delta and
/// why it stops, once `asked` has run. Returns the requests.
pub(super) async fn scripted(
    turns: Vec<(Value, &'static str)>,
    asked: impl Fn() + Send + 'static,
) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    listening(turns, "NONE", asked).await
}

/// The same, which `tells` of the person when June asks what a message told
/// of them. That is no turn of the talk, so it is not among the requests.
pub(super) async fn listening(
    turns: Vec<(Value, &'static str)>,
    tells: &'static str,
    asked: impl Fn() + Send + 'static,
) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let mut seen = Vec::new();
        let mut turns = turns.into_iter().peekable();
        while turns.peek().is_some() {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_http_request(&mut socket).await;
            let system = request["messages"][0]["content"].as_str().unwrap_or("");
            let (delta, stop) = if system.starts_with("You read one message and list") {
                (json!({ "content": tells }), "stop")
            } else if system.starts_with("Which kind of fact") {
                let of = request["messages"][1]["content"].as_str().unwrap_or("");
                let kind = if of.contains("shellfish") {
                    "diet"
                } else {
                    "light"
                };
                (json!({ "content": kind }), "stop")
            } else {
                seen.push(request);
                asked();
                turns.next().unwrap()
            };
            let end = json!({"choices": [{"delta": {}, "finish_reason": stop}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
            let sse = format!(
                "data: {}\n\ndata: {end}\n\ndata: [DONE]\n\n",
                json!({"choices": [{"delta": delta}]})
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{sse}",
                sse.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        }
        seen
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

/// The names of the tools a request offers.
pub(super) fn offered(request: &Value) -> Vec<&str> {
    let tools = request["tools"].as_array().into_iter().flatten();
    tools
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_console_offers_what_the_core_allows_and_a_revoked_tool_sees_no_call() {
    let ask = || async {
        let (send, said) = lines(&["What is on today?"]).await;
        drop(send);
        said
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let agenda = Arc::new(Mutex::new(brief::events()));

    // A new vault's core allows no tool, whatever the catalog grants.
    let reply = ScriptedTurn {
        chunks: vec!["Nothing I can see.".into()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply]).await;
    let granted = Arc::new(catalog(Arc::clone(&agenda), Arc::clone(&calls)));
    let fixture = ProviderFixture::with_catalog(url, granted).await;
    let chat = console(&fixture);
    chat.vault(Some(&fixture.vault.to_string_lossy()))
        .await
        .unwrap();
    assert_eq!(seed(&fixture.vault).await.unwrap(), ["core", "chat"]);
    let (_stop, mut stops) = mpsc::channel(1);
    chat.talk(&mut ask().await, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    assert!(offered(&upstream.await.unwrap()[0]).is_empty());
    fixture.server.close().await;

    // A core the person edited to allow the calendar keeps that edit.
    let catalog = Arc::new(catalog(agenda, Arc::clone(&calls)));
    let (url, upstream) = revoking_provider(Arc::clone(&catalog)).await;
    let fixture = ProviderFixture::with_catalog(url, catalog).await;
    let core = fixture.vault.join("skills/core");
    std::fs::create_dir_all(&core).unwrap();
    std::fs::write(
        core.join("SKILL.md"),
        "---\nname: core\ndescription: The rules every run keeps.\n---\n\nKeep replies short.\n",
    )
    .unwrap();
    std::fs::write(
        core.join("node.json"),
        r#"{"schema": 1, "kind": "core", "tools": {"allow": ["calendar.list"]}, "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local"]}, "budget": {"turns": 4, "tokens": 4000, "usd_micros": 0, "wall_s": 60}}"#,
    )
    .unwrap();
    let chat = console(&fixture);
    chat.vault(Some(&fixture.vault.to_string_lossy()))
        .await
        .unwrap();
    assert_eq!(seed(&fixture.vault).await.unwrap(), ["chat"]);
    chat.talk(&mut ask().await, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    let requests = upstream.await.unwrap();
    assert_eq!(offered(&requests[0]), ["calendar.list"]);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "the tool never sees the call"
    );
    let refused = |record: &Record| {
        matches!(record, Record::Run(Entry::Result { call_id, result, .. })
            if call_id == "c1" && result.is_error && result.content.contains("not granted"))
    };
    let journal = ended(&fixture.vault, &chat.thread).await;
    assert!(journal.iter().any(refused));
    assert!(requests[1].to_string().contains("not granted"));
    fixture.server.close().await;
}
