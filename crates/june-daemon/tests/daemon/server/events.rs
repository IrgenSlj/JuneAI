//! A conversation's events over SSE: the journal's committed records, after
//! the client's last id, then each record a task appends.

use std::collections::BTreeMap;

use june_agent::{Entry, Origin, Outcome as RunOutcome, ToolResult};
use june_core::{IdKind, format_id};
use june_harness::prompt::PromptId;
use june_harness::task::{Outcome, Record};
use june_llm::{Part, StopReason, Usage};
use june_protocol::{Event, ThreadId};
use june_runtime::{Disk, Journal, Projection};
use tokio::io::AsyncBufReadExt;
use tokio::io::BufReader;
use tokio::net::tcp::OwnedReadHalf;

use super::*;

/// Records 1 to 8 make events from records 1, 3 (two), 5 and 6.
fn conversation() -> Vec<Record> {
    let reply = |parts, stop| {
        Record::Run(Entry::Assistant {
            parts,
            stop,
            usage: Usage::default(),
        })
    };
    vec![
        Record::Started {
            target: "day".into(),
            prompt_id: PromptId::parse(&"0123456789abcdef".repeat(4)).unwrap(),
            variables: BTreeMap::new(),
            request: Some("What is on today?".into()),
            loaded: None,
        },
        Record::Run(Entry::User {
            text: "What is on today?".into(),
            origin: Origin::Prompt,
        }),
        reply(
            vec![
                Part::Text("Let me look.".into()),
                Part::ToolCall {
                    id: "c1".into(),
                    name: "agenda_list".into(),
                    arguments: serde_json::json!({}),
                    malformed: None,
                },
            ],
            StopReason::ToolUse,
        ),
        Record::Run(Entry::Dispatched {
            call_ids: vec!["c1".into()],
        }),
        Record::Run(Entry::Result {
            call_id: "c1".into(),
            name: "agenda_list".into(),
            result: ToolResult::error("the agenda is empty"),
            reason: None,
        }),
        reply(vec![Part::Text("Nothing today.".into())], StopReason::Stop),
        Record::Run(Entry::End(RunOutcome::Answered)),
        Record::End(Outcome::Complete),
    ]
}

/// An open event stream.
pub(super) struct Stream {
    pub(super) status: u16,
    lines: tokio::io::Lines<BufReader<OwnedReadHalf>>,
    _writer: tokio::net::tcp::OwnedWriteHalf,
}

impl Stream {
    async fn open(port: u16, route: &str, last: Option<&str>, token: &str, host: &str) -> Self {
        let socket = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let (reader, mut writer) = socket.into_split();
        let mut request =
            format!("GET {route} HTTP/1.1\r\nHost: {host}\r\nx-june-token: {token}\r\n");
        if let Some(last) = last {
            request.push_str(&format!("Last-Event-ID: {last}\r\n"));
        }
        request.push_str("\r\n");
        writer.write_all(request.as_bytes()).await.unwrap();
        let mut lines = BufReader::new(reader).lines();
        let status = lines.next_line().await.unwrap().unwrap();
        let status = status.split_whitespace().nth(1).unwrap().parse().unwrap();
        Self {
            status,
            lines,
            _writer: writer,
        }
    }

    pub(super) async fn get(port: u16, route: &str, last: Option<&str>) -> Self {
        Self::open(port, route, last, TOKEN, &format!("127.0.0.1:{port}")).await
    }

    /// The next `count` events.
    pub(super) async fn take(&mut self, count: usize) -> Vec<Event> {
        let mut events = Vec::new();
        for _ in 0..count {
            events.push(serde_json::from_value(self.next().await).unwrap());
        }
        events
    }

    /// The data of the next event; chunk sizes and comments are skipped.
    pub(super) async fn next(&mut self) -> Value {
        loop {
            let line = tokio::time::timeout(Duration::from_secs(5), self.lines.next_line())
                .await
                .expect("an event in time")
                .unwrap()
                .expect("the stream stays open");
            if let Some(data) = line.strip_prefix("data: ") {
                return serde_json::from_str(data).unwrap();
            }
        }
    }

    /// Whether the daemon ends the stream within five seconds. Events still
    /// unread are skipped.
    pub(super) async fn ends(&mut self) -> bool {
        let end = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match self.lines.next_line().await {
                    // The body's last chunk has size zero.
                    Ok(Some(line)) if line == "0" => return,
                    Ok(Some(_)) => {}
                    Ok(None) | Err(_) => return,
                }
            }
        });
        end.await.is_ok()
    }

    /// Whether another event arrives within half a second.
    pub(super) async fn quiet(&mut self) -> bool {
        let wait = tokio::time::timeout(Duration::from_millis(500), async {
            loop {
                match self.lines.next_line().await {
                    Ok(Some(line)) if line.starts_with("data: ") => return,
                    Ok(Some(_)) => {}
                    _ => std::future::pending::<()>().await,
                }
            }
        });
        wait.await.is_err()
    }
}

/// Opens the fixture's vault and creates the journal of a conversation.
async fn journal(fixture: &Fixture) -> (String, Disk) {
    let opened = post(fixture.port(), "/api/vault/open", r#"{"path":"~/June"}"#).await;
    assert_eq!(opened.status, 200);
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 42);
    let path = fixture
        .home
        .join("June/journals")
        .join(format!("{id}.jsonl"));
    (id, Disk::create(&path).unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_client_resumes_after_its_last_id_and_follows_the_journal() {
    let fixture = Fixture::new(false).await;
    let port = fixture.port();
    let (id, mut disk) = journal(&fixture).await;
    let records = conversation();
    let route = format!("/api/threads/{id}/events");

    disk.commit(&records[..3]).unwrap();
    let mut first = Stream::get(port, &route, None).await;
    assert_eq!(first.status, 200);
    let mut seen = first.take(2).await;
    drop(first);

    disk.commit(&records[3..5]).unwrap();
    let last = seen[1].seq.0.to_string();
    let mut second = Stream::get(port, &route, Some(&last)).await;
    seen.extend(second.take(5).await);
    disk.commit(&records[5..]).unwrap();
    seen.extend(second.take(2).await);
    assert!(second.quiet().await, "each event once");

    let mut projection = Projection::new(ThreadId(id));
    let mut whole = Vec::new();
    records
        .iter()
        .for_each(|record| projection.record(record, &mut whole));
    assert_eq!(seen, whole);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_is_refused_without_the_token_host_or_a_valid_last_id() {
    let fixture = Fixture::new(false).await;
    let port = fixture.port();
    let (id, mut disk) = journal(&fixture).await;
    let start = &conversation()[0];
    disk.commit(std::slice::from_ref(start)).unwrap();
    let mut shown = Vec::new();
    Projection::new(ThreadId(id.clone())).record(start, &mut shown);
    let route = format!("/api/threads/{id}/events");
    let host = format!("127.0.0.1:{port}");

    let wrong_token = Stream::open(port, &route, None, "wrong", &host).await;
    assert_eq!(wrong_token.status, 401);
    let wrong_host = Stream::open(port, &route, None, TOKEN, "june.example:80").await;
    assert_eq!(wrong_host.status, 403);
    assert_eq!(Stream::get(port, &route, Some("ten")).await.status, 400);
    let past = (2u64 << 32).to_string();
    assert_eq!(Stream::get(port, &route, Some(&past)).await.status, 409);
    let other = format_id(IdKind::Thread, 1_765_000_000_000, 43);
    let missing = format!("/api/threads/{other}/events");
    assert_eq!(Stream::get(port, &missing, None).await.status, 404);
    let end = shown.last().unwrap().seq.0.to_string();
    let mut at_end = Stream::get(port, &route, Some(&end)).await;
    assert_eq!(at_end.status, 200);
    assert!(at_end.quiet().await, "nothing after the last id");
}
