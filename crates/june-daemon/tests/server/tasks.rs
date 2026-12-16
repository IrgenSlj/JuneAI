//! Tasks over HTTP: a start compiles a node of the vault's skills and runs
//! it on the conversation, whose items reach the event stream.

use june_core::{IdKind, format_id};
use june_protocol::{EventBody, Item, ItemKind, ItemStatus};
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
    for (path, text) in SKILLS {
        let file = fixture.vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 42);
    let route = format!("/api/threads/{id}/tasks");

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
