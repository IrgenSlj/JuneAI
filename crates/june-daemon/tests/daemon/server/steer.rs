//! Words for the task that runs: read before its next request, or given back.

use june_harness::task::Record;
use june_runtime::Follow;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::events::Stream;
use super::tasks::{library, stalled_provider, start};
use super::*;

const SAID: &str = r#"{"text":" Only today. "}"#;

/// A model upstream that begins each reply at once and ends it at the
/// test's next `next`. It hands on each request it read.
async fn paced_provider() -> (String, mpsc::Sender<()>, mpsc::UnboundedReceiver<Value>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (next, mut steps) = mpsc::channel(1);
    let (read, requests) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            read.send(read_http_request(&mut socket).await).unwrap();
            let text = serde_json::json!({ "choices": [{ "delta": { "content": "Nothing." } }] });
            let end = serde_json::json!({
                "choices": [{ "delta": {}, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 3, "completion_tokens": 4 }
            });
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let begin = format!("{head}data: {text}\n\n");
            socket.write_all(begin.as_bytes()).await.unwrap();
            if steps.recv().await.is_none() {
                return;
            }
            let end = format!("data: {end}\n\ndata: [DONE]\n\n");
            socket.write_all(end.as_bytes()).await.unwrap();
        }
    });
    (format!("http://127.0.0.1:{port}/v1"), next, requests)
}

/// Says `body` to the running task. Returns once the daemon holds the words.
async fn say(port: u16, id: &str, body: &str) -> JoinHandle<HttpResponse> {
    let (path, body) = (format!("/api/threads/{id}/steer"), body.to_owned());
    let answer = tokio::spawn(async move { post(port, &path, &body).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!answer.is_finished(), "June has not read them yet");
    answer
}

/// What `work` gives, or a failed test when it takes too long.
async fn soon<T>(work: impl Future<Output = T>) -> T {
    let work = tokio::time::timeout(Duration::from_secs(5), work);
    work.await.expect("an answer in time")
}

/// Waits until the task that runs has begun its reply.
async fn replying(port: u16, id: &str) {
    let mut events = Stream::get(port, &format!("/api/threads/{id}/events"), None).await;
    events.take(3).await;
}

/// The outcome of each task in the journal.
fn ends(fixture: &ProviderFixture, id: &str) -> Vec<Record> {
    let journal = fixture.vault.join("journals").join(format!("{id}.jsonl"));
    let records = Follow::open(&journal).unwrap().read().unwrap();
    let end = |record: &Record| matches!(record, Record::End(_));
    records.into_iter().filter(end).collect()
}

async fn ended(fixture: &ProviderFixture, id: &str) {
    wait_until("the task ended", Duration::from_secs(5), || async move {
        (!ends(fixture, id).is_empty()).then_some(())
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_said_while_june_replies_are_read_before_the_next_request() {
    let (url, next, mut requests) = paced_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    let path = format!("/api/threads/{id}/steer");
    assert_eq!(post(port, &path, SAID).await.status, 409, "nothing runs");

    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    soon(requests.recv()).await.unwrap();
    for empty in [r#"{"text":"  "}"#, "{}"] {
        assert_eq!(post(port, &path, empty).await.status, 400);
    }
    let first = say(port, &id, SAID).await;
    let second = say(port, &id, r#"{"text":"In French."}"#).await;
    next.send(()).await.unwrap();
    for answer in [first, second] {
        let answer = soon(answer).await.unwrap();
        assert_eq!(answer.status, 200, "{}", answer.body);
        assert_eq!(json(&answer)["read"], true);
    }
    let request = soon(requests.recv()).await.unwrap();
    let messages = request["messages"].as_array().unwrap();
    let said: Vec<&str> = messages[messages.len() - 2..]
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(said, ["Only today.", "In French."]);
    next.send(()).await.unwrap();
    ended(&fixture, &id).await;

    // The readable copy keeps them where they were read.
    let thread = wait_until("the thread is written", Duration::from_secs(5), || async {
        june_daemon::vault::find_thread_file(&fixture.vault, &id).await
    })
    .await;
    let turns: Vec<&str> = thread.2.turns.iter().map(|turn| &turn.text[..]).collect();
    let kept = [
        "What is due today?",
        "Nothing.",
        "Only today.",
        "In French.",
        "Nothing.",
    ];
    assert_eq!(turns, kept);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_a_stopped_task_did_not_read_come_back() {
    let fixture = ProviderFixture::new(stalled_provider().await).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    replying(port, &id).await;
    let answer = say(port, &id, SAID).await;
    let stop = post(port, &format!("/api/threads/{id}/interrupt"), "{}").await;
    assert_eq!(stop.status, 202);
    let answer = soon(answer).await.unwrap();
    assert_eq!(answer.status, 200, "{}", answer.body);
    assert_eq!(json(&answer)["read"], false);
    let journal = fixture.vault.join("journals").join(format!("{id}.jsonl"));
    let journal = std::fs::read_to_string(journal).unwrap();
    assert!(!journal.contains("Only today."));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn words_are_read_after_the_window_that_sent_them_closed() {
    let (url, next, mut requests) = paced_provider().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let (id, route) = library(&fixture);
    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    soon(requests.recv()).await.unwrap();
    say(port, &id, SAID).await.abort();
    next.send(()).await.unwrap();
    let request = soon(requests.recv()).await.unwrap();
    assert!(request.to_string().contains("Only today."));
    next.send(()).await.unwrap();
    ended(&fixture, &id).await;
}
