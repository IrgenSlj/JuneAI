//! Tasks over HTTP: a start compiles a node of the vault's skills and runs
//! it on the conversation, whose items reach the event stream.

use june_agent::{Entry, Outcome as RunOutcome};
use june_core::{IdKind, format_id};
use june_harness::task::{Open, Outcome, Record};
use june_llm::StopReason;
use june_protocol::{Event, EventBody, ItemKind};
use june_runtime::Follow;
use tokio::sync::{mpsc, oneshot};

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

/// A model upstream that streams its one reply in steps: a first delta at
/// once, a second at the test's first `next`, the end at its second. It
/// hands back the request it read.
async fn staged_provider() -> (
    String,
    mpsc::Sender<()>,
    oneshot::Receiver<()>,
    tokio::task::JoinHandle<Value>,
) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (next, mut steps) = mpsc::channel(2);
    let (received, first_request) = oneshot::channel();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_http_request(&mut socket).await;
        let _ = received.send(());
        let delta = |text: &str| {
            let chunk = serde_json::json!({ "choices": [{ "delta": { "content": text } }] });
            format!("data: {chunk}\n\n")
        };
        let end = serde_json::json!({
            "choices": [{ "delta": {}, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 3, "completion_tokens": 4 }
        });
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let stages = [
            format!("{head}{}", delta("Nothing")),
            delta(" is due."),
            format!("data: {end}\n\ndata: [DONE]\n\n"),
        ];
        for (n, stage) in stages.iter().enumerate() {
            if n > 0 {
                steps.recv().await.unwrap();
            }
            socket.write_all(stage.as_bytes()).await.unwrap();
        }
        request
    });
    (
        format!("http://127.0.0.1:{port}/v1"),
        next,
        first_request,
        handle,
    )
}

/// A model upstream that sends the start of a reply and waits for the
/// daemon to hang up.
pub(super) async fn stalled_provider() -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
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
        let mut rest = Vec::new();
        let _ = socket.read_to_end(&mut rest).await;
    });
    format!("http://127.0.0.1:{port}/v1")
}

/// The vault's skills written, the conversation's id and its task route.
pub(super) fn library(fixture: &ProviderFixture) -> (String, String) {
    write_skills(&fixture.vault);
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 42);
    let route = format!("/api/threads/{id}/tasks");
    (id, route)
}

pub(super) fn write_skills(vault: &std::path::Path) {
    for (path, text) in SKILLS {
        let file = vault.join("skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
}

pub(super) fn start(target: &str) -> String {
    serde_json::json!({
        "route": "ollama",
        "model": "m",
        "target": target,
        "request": "What is due today?"
    })
    .to_string()
}

/// An event as one line: what it does to which item, or the cue it gives.
fn line(event: &Event) -> String {
    match &event.body {
        EventBody::Upsert { item } => {
            let (kind, text) = match &item.kind {
                ItemKind::UserText { text } => ("user", text.clone()),
                ItemKind::AssistantText { text } => ("reply", text.clone()),
                ItemKind::RunSpec { nodes, .. } => ("loaded", nodes.join(", ")),
                other => panic!("a text item or what was loaded, not {other:?}"),
            };
            format!("upsert {} {:?} {kind}: {text}", item.id.0, item.status)
        }
        EventBody::Append { item, text } => format!("append {}: {text}", item.0),
        EventBody::Remove { item } => format!("remove {}", item.0),
        EventBody::Cue { cue } => format!("cue {cue:?}"),
        other => panic!("a change to an item or a cue, not {other:?}"),
    }
}

async fn lines(stream: &mut Stream, count: usize) -> Vec<String> {
    stream.take(count).await.iter().map(line).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn task_and_legacy_turn_share_one_conversation_reservation() {
    for legacy_first in [true, false] {
        let (url, next, received, upstream) = staged_provider().await;
        let fixture = ProviderFixture::new(url).await;
        let port = fixture.open_vault().await;
        library(&fixture);
        let id = fixture.new_thread().await;
        let task_route = format!("/api/threads/{id}/tasks");
        let turn_route = format!("/api/threads/{id}/turns");
        let task_body = start("reply");
        let turn_body = r#"{"route":"ollama","model":"m","text":"Hello"}"#;
        let (first_path, first_body, second_path, second_body, status) = if legacy_first {
            (&turn_route, turn_body, &task_route, task_body.as_str(), 200)
        } else {
            (&task_route, task_body.as_str(), &turn_route, turn_body, 202)
        };
        let path = first_path.clone();
        let body = first_body.to_owned();
        let first = tokio::spawn(async move { post(port, &path, &body).await });
        tokio::time::timeout(Duration::from_secs(3), received)
            .await
            .expect("first request reached the provider")
            .unwrap();
        let conflict =
            tokio::time::timeout(Duration::from_secs(3), post(port, second_path, second_body))
                .await
                .expect("the conflicting request returns immediately");
        assert_eq!(conflict.status, 409, "legacy first: {legacy_first}");
        next.send(()).await.unwrap();
        next.send(()).await.unwrap();
        upstream.await.unwrap();
        assert_eq!(first.await.unwrap().status, status);
        let verified = json(&post(port, "/api/receipts/verify", "{}").await);
        assert_eq!(verified["count"], 1);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_started_over_http_streams_its_reply_live_and_holds_the_conversation() {
    let (url, next, _received, upstream) = staged_provider().await;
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

    let events = format!("/api/threads/{id}/events");
    let mut watching = Stream::get(port, &events, None).await;
    let asked = watching.take(4).await;
    assert_eq!(
        asked.iter().map(line).collect::<Vec<_>>(),
        [
            "upsert 1.0 Done user: What is due today?",
            "upsert 1.1 Done loaded: core, reply",
            "cue Thinking",
            "upsert 3.live Streaming reply: Nothing",
        ]
    );
    next.send(()).await.unwrap();
    assert_eq!(lines(&mut watching, 1).await, ["append 3.live:  is due."]);

    // A client back from the reply's first event gets its whole text.
    let last = asked[3].seq.0.to_string();
    let mut back = Stream::get(port, &events, Some(&last)).await;
    let caught_up = ["upsert 3.live Streaming reply: Nothing is due."];
    assert_eq!(lines(&mut back, 1).await, caught_up);

    next.send(()).await.unwrap();
    let committed = [
        "remove 3.live",
        "upsert 3.0 Done reply: Nothing is due.",
        "cue Idle",
    ];
    assert_eq!(lines(&mut watching, 3).await, committed);
    assert_eq!(lines(&mut back, 3).await, committed);
    // A client that comes later sees only what was committed.
    let mut later = Stream::get(port, &events, None).await;
    let held = lines(&mut later, 5).await;
    assert_eq!(held[..3], asked[..3].iter().map(line).collect::<Vec<_>>());
    assert_eq!(held[3..], committed[1..]);
    assert!(later.quiet().await);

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
    let url = stalled_provider().await;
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
    // The live item shows the daemon has read the reply's start.
    let mut events = Stream::get(port, &format!("/api/threads/{id}/events"), None).await;
    let shown = lines(&mut events, 4).await;
    assert_eq!(shown[3], "upsert 3.live Streaming reply: Nothing");
    assert_eq!(post(port, &interrupt, "{}").await.status, 202);
    // The stream shows the task settled: stopped, not failed.
    let stopped = lines(&mut events, 3).await;
    assert_eq!(
        (&stopped[0][..], &stopped[2][..]),
        ("remove 3.live", "cue Idle")
    );

    // The next start waits only for the aborted task to let go.
    let (path, stop) = (route.as_str(), interrupt.as_str());
    wait_until("the task let go", Duration::from_secs(5), || async move {
        let again = post(port, path, &start("reply")).await;
        if again.status == 202 {
            return Some(());
        }
        assert_eq!(again.status, 409, "{}", again.body);
        None
    })
    .await;
    // End the second task too, so the vault outlives it.
    wait_until(
        "the second task ended",
        Duration::from_secs(10),
        || async move { (post(port, stop, "{}").await.status != 202).then_some(()) },
    )
    .await;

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

/// Reads `stream` until the conversation's cue says it is idle.
/// A client goes on with the model the person asked last, also when that
/// one never answers: they chose it.
#[tokio::test]
async fn the_model_the_person_asks_is_remembered_before_it_answers() {
    let (url, _next, _received, _upstream) = staged_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (_, route) = library(&fixture);
    let last = async || json(&get(port, "/api/settings").await)["lastChoice"].clone();

    let refused = post(port, &route, &start("brief")).await;
    assert_eq!(refused.status, 400, "{}", refused.body);
    assert_eq!(last().await, Value::Null, "nothing started");

    let started = post(port, &route, &start("reply")).await;
    assert_eq!(started.status, 202, "{}", started.body);
    let choice = serde_json::json!({ "route": "ollama", "model": "m" });
    assert_eq!(last().await, choice, "the reply is still to come");
}

/// A task that carries no message, such as a routine's, is not a choice.
#[tokio::test]
async fn a_task_without_a_message_leaves_the_choice_alone() {
    let fixture = ProviderFixture::new(stalled_provider().await).await;
    let port = fixture.open_vault().await;
    let (_, route) = library(&fixture);
    let mut body: Value = serde_json::from_str(&start("reply")).unwrap();
    body.as_object_mut().unwrap().remove("request");
    let started = post(port, &route, &body.to_string()).await;
    assert_eq!(started.status, 202, "{}", started.body);
    let settings = json(&get(port, "/api/settings").await);
    assert_eq!(settings["lastChoice"], Value::Null);
}

async fn until_idle(stream: &mut Stream) {
    while lines(stream, 1).await[0] != "cue Idle" {}
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_that_continues_sends_the_conversations_earlier_turns() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_string()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply("Hello, Ada."), reply("Ada.")]).await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    let body = |request: &str, more: Value| {
        let mut body = serde_json::json!({
            "route": "ollama", "model": "m", "target": "reply", "request": request
        });
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        body.to_string()
    };

    let first = post(port, &route, &body("I am Ada.", serde_json::json!({}))).await;
    assert_eq!(first.status, 202, "{}", first.body);
    let mut events = Stream::get(port, &format!("/api/threads/{id}/events"), None).await;
    until_idle(&mut events).await;

    let wrong = body("Who am I?", serde_json::json!({ "continue": "yes" }));
    assert_eq!(post(port, &route, &wrong).await.status, 400);
    let wrong = body("Who am I?", serde_json::json!({ "disableThinking": "yes" }));
    assert_eq!(post(port, &route, &wrong).await.status, 400);
    let next = body(
        "Who am I?",
        serde_json::json!({ "continue": true, "disableThinking": true }),
    );
    let (path, next) = (route.as_str(), next.as_str());
    wait_until(
        "the first task let go",
        Duration::from_secs(5),
        || async move {
            let started = post(port, path, next).await;
            if started.status == 202 {
                return Some(());
            }
            assert_eq!(started.status, 409, "{}", started.body);
            None
        },
    )
    .await;
    until_idle(&mut events).await;

    let requests = upstream.await.unwrap();
    assert!(requests[0].get("reasoning_effort").is_none());
    assert_eq!(requests[1]["reasoning_effort"], "none");
    let turns: Vec<(String, String)> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .map(|message| {
            let role = message["role"].as_str().unwrap().to_string();
            (role, message["content"].as_str().unwrap().to_string())
        })
        .collect();
    let turn = |role: &str, text: &str| (role.to_string(), text.to_string());
    assert_eq!(
        turns,
        [
            turn("user", "I am Ada."),
            turn("assistant", "Hello, Ada."),
            turn("user", "Who am I?"),
        ]
    );
    let verified = json(&post(port, "/api/receipts/verify", "{}").await);
    assert_eq!(
        (verified["ok"].as_bool(), verified["count"].as_u64()),
        (Some(true), Some(2))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closing_daemon_stops_its_tasks_and_writes_their_threads_first() {
    let fixture = ProviderFixture::new(stalled_provider().await).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    let mut events = Stream::get(port, &format!("/api/threads/{id}/events"), None).await;
    assert_eq!(
        lines(&mut events, 4).await[3],
        "upsert 3.live Streaming reply: Nothing"
    );

    let ProviderFixture {
        _root,
        vault,
        server,
    } = fixture;
    server.close().await;
    let (_, _, thread) = june_daemon::vault::find_thread_file(&vault, &id)
        .await
        .expect("the thread is written before the daemon closes");
    let turns: Vec<_> = thread
        .turns
        .iter()
        .map(|turn| {
            let status = turn.meta.as_ref().and_then(|meta| meta.get("status"));
            (turn.text.as_str(), status.and_then(Value::as_str))
        })
        .collect();
    assert_eq!(
        turns,
        [
            ("What is due today?", None),
            ("Nothing", Some("interrupted"))
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn losing_the_thread_mid_turn_does_not_replace_the_owners_file() {
    let (url, next, received, upstream) = staged_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let id = fixture.new_thread().await;
    let path = format!("/api/threads/{id}/turns");
    let response = tokio::spawn(async move {
        post(
            port,
            &path,
            r#"{"route":"ollama","model":"m","text":"Hello"}"#,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(3), received)
        .await
        .unwrap()
        .unwrap();
    let (path, _, thread) = june_daemon::vault::find_thread_file(&fixture.vault, &id)
        .await
        .unwrap();
    assert_eq!(thread.turns[0].text, "Hello");
    let path = fixture.vault.join(path);
    std::fs::write(&path, "unfinished edit").unwrap();
    next.send(()).await.unwrap();
    next.send(()).await.unwrap();
    upstream.await.unwrap();
    let frames = parse_sse_frames(&response.await.unwrap().body);
    assert!(
        frames.iter().any(|frame| frame["stage"] == "save"),
        "{frames:?}"
    );
    assert!(frames.iter().all(|frame| frame["type"] != "saved"));
    assert_eq!(std::fs::read_to_string(path).unwrap(), "unfinished edit");
    assert!(
        june_daemon::vault::find_thread(&fixture.vault, &id)
            .await
            .is_none()
    );
}
