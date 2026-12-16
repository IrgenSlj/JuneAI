//! Tasks over HTTP: a start compiles a node of the vault's skills and runs
//! it on the conversation, whose items reach the event stream.

use june_agent::{Entry, Outcome as RunOutcome};
use june_core::{IdKind, format_id};
use june_harness::task::{Open, Outcome, Record};
use june_llm::StopReason;
use june_protocol::{EventBody, Item, ItemKind, ItemStatus};
use june_runtime::Follow;
use tokio::sync::oneshot;

use super::events::Stream;
use super::*;

/// A core node and a task node with no tools.
const SKILLS: &[(&str, &str)] = &[
    (
        "core/SKILL.md",
        "---\nname: core\ndescription: The rules every run keeps.\n---\n\nKeep replies short.\n",
    ),
    (
        "core/node.json",
        r#"{"schema": 1, "kind": "core", "tools": {"allow": []}, "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local"]}, "budget": {"turns": 4, "tokens": 4000, "usd_micros": 0, "wall_s": 60}}"#,
    ),
    (
        "reply/SKILL.md",
        "---\nname: reply\ndescription: One plain reply.\n---\n\nAnswer in one sentence.\n",
    ),
    (
        "reply/node.json",
        r#"{"schema": 1, "kind": "task", "parents": ["core"]}"#,
    ),
];

/// A model upstream that holds its one reply until `release` fires, and
/// hands back the request it read.
async fn held_provider() -> (String, oneshot::Sender<()>, tokio::task::JoinHandle<Value>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (release, held) = oneshot::channel();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        held.await.unwrap();
        let text =
            serde_json::json!({ "choices": [{ "delta": { "content": "Nothing is due." } }] });
        let end = serde_json::json!({
            "choices": [{ "delta": {}, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 4 }
        });
        let sse = format!("data: {text}\n\ndata: {end}\n\ndata: [DONE]\n\n");
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{sse}",
            sse.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        request
    });
    (format!("http://127.0.0.1:{port}/v1"), release, handle)
}

/// A model upstream that sends the start of a reply, tells the test, and
/// waits for the daemon to hang up.
async fn stalled_provider() -> (String, oneshot::Receiver<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (asked, waiting) = oneshot::channel();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        read_http_request(&mut socket).await;
        let text = serde_json::json!({ "choices": [{ "delta": { "content": "Nothing" } }] });
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        socket
            .write_all(format!("{head}data: {text}\n\n").as_bytes())
            .await
            .unwrap();
        asked.send(()).unwrap();
        let mut rest = Vec::new();
        let _ = socket.read_to_end(&mut rest).await;
    });
    (format!("http://127.0.0.1:{port}/v1"), waiting)
}

/// The vault's skills written, the conversation's id and its task route.
fn library(fixture: &ProviderFixture) -> (String, String) {
    for (path, text) in SKILLS {
        let file = fixture.vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 42);
    let route = format!("/api/threads/{id}/tasks");
    (id, route)
}

fn start(target: &str) -> String {
    serde_json::json!({
        "route": "ollama",
        "model": "m",
        "target": target,
        "request": "What is due today?"
    })
    .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_started_over_http_streams_its_items_and_holds_the_conversation() {
    let (url, release, upstream) = held_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);

    let unknown = post(port, &route, &start("brief")).await;
    assert_eq!(unknown.status, 400, "{}", unknown.body);
    assert!(!fixture.vault.join("journals").exists(), "nothing written");

    let started = post(port, &route, &start("reply")).await;
    assert_eq!(started.status, 202, "{}", started.body);
    let again = post(port, &route, &start("reply")).await;
    assert_eq!(again.status, 409, "{}", again.body);

    let mut events = Stream::get(port, &format!("/api/threads/{id}/events"), None).await;
    let asked = events.take(1).await;
    release.send(()).unwrap();
    let answered = events.take(1).await;
    let kinds: Vec<(ItemKind, ItemStatus)> = asked
        .into_iter()
        .chain(answered)
        .map(|event| match event.body {
            EventBody::Upsert {
                item: Item { kind, status, .. },
            } => (kind, status),
            other => panic!("an upsert, not {other:?}"),
        })
        .collect();
    let text = |text: &str| text.to_owned();
    assert_eq!(
        kinds,
        [
            (
                ItemKind::UserText {
                    text: text("What is due today?")
                },
                ItemStatus::Done
            ),
            (
                ItemKind::AssistantText {
                    text: text("Nothing is due.")
                },
                ItemStatus::Done
            ),
        ]
    );
    let request = upstream.await.unwrap();
    assert_eq!(request["model"], "m");
    assert!(request.to_string().contains("Answer in one sentence."));
    let verified = json(&post(port, "/api/receipts/verify", "{}").await);
    assert_eq!(
        (verified["ok"].as_bool(), verified["count"].as_u64()),
        (Some(true), Some(1))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_interrupt_mid_reply_aborts_the_task_and_frees_the_conversation() {
    let (url, asked) = stalled_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    let interrupt = format!("/api/threads/{id}/interrupt");

    assert_eq!(
        post(port, &interrupt, "{}").await.status,
        409,
        "nothing runs"
    );
    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    asked.await.unwrap();
    assert_eq!(post(port, &interrupt, "{}").await.status, 202);

    // The next start waits only for the aborted task to let go.
    let began = std::time::Instant::now();
    loop {
        let again = post(port, &route, &start("reply")).await;
        if again.status == 202 {
            break;
        }
        assert_eq!(again.status, 409, "{}", again.body);
        assert!(began.elapsed() < Duration::from_secs(5), "the task let go");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // End the second task too, so the vault outlives it.
    while post(port, &interrupt, "{}").await.status == 202 {
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "the second task ended"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let journal = fixture.vault.join("journals").join(format!("{id}.jsonl"));
    let records = Follow::open(&journal).unwrap().read().unwrap();
    let first: Vec<&Record> = records
        .iter()
        .take_while(|record| !matches!(record, Record::End(_)))
        .collect();
    let stops: Vec<StopReason> = first
        .iter()
        .filter_map(|record| match record {
            Record::Run(Entry::Assistant { stop, .. }) => Some(*stop),
            _ => None,
        })
        .collect();
    assert_eq!(stops, [StopReason::Aborted]);
    assert_eq!(
        records.get(first.len()),
        Some(&Record::End(Outcome::Open(Open::Run(RunOutcome::Aborted))))
    );
}
