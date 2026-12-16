//! `june chat`'s console against a daemon with a scripted model upstream.

use std::io::Write;
use std::time::Duration;

use june_agent::{Entry, Outcome as RunOutcome};
use june_core::{IdKind, format_id};
use june_daemon::console::{self, Console};
use june_harness::task::{Open, Outcome, Record};
use june_llm::StopReason;
use june_runtime::Follow;
use tokio::sync::mpsc;

use super::tasks::stalled_provider;
use super::*;

fn console(fixture: &ProviderFixture) -> Console {
    Console {
        http: HttpClient::new(),
        port: fixture.port(),
        token: TOKEN.to_owned(),
        thread: format_id(IdKind::Thread, 1_765_000_000_000, 7),
        route: "ollama".to_owned(),
        model: "m".to_owned(),
    }
}

/// Lines for the console, with their sender kept open or dropped.
async fn lines(texts: &[&str]) -> (mpsc::Sender<String>, mpsc::Receiver<String>) {
    let (send, lines) = mpsc::channel(texts.len().max(1));
    for text in texts {
        send.send((*text).to_owned()).await.unwrap();
    }
    (send, lines)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chat_shows_each_reply_and_carries_the_earlier_turns() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_string()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply("Hello, Ada."), reply("Ada.")]).await;
    let fixture = ProviderFixture::new(url).await;
    let chat = console(&fixture);

    let none = chat.vault(None).await.unwrap_err();
    assert!(none.contains("--vault"), "{none}");
    let opened = chat.vault(Some(&fixture.vault.to_string_lossy())).await;
    assert_eq!(opened.unwrap(), fixture.vault);
    assert_eq!(chat.vault(None).await.unwrap(), fixture.vault);
    assert_eq!(
        console::seed(&fixture.vault).await.unwrap(),
        ["core", "chat"]
    );
    assert!(console::seed(&fixture.vault).await.unwrap().is_empty());

    let (send, mut said) = lines(&["I am Ada.", "  ", "Who am I?"]).await;
    drop(send);
    let (_stop, mut stops) = mpsc::channel(1);
    let mut out = Vec::new();
    chat.talk(&mut said, &mut stops, &mut out).await.unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "you> · thinking\njune> Hello, Ada.\nyou> you> · thinking\njune> Ada.\nyou> \n"
    );

    let requests = upstream.await.unwrap();
    let roles: Vec<&str> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|message| message["role"].as_str())
        .filter(|role| *role != "system")
        .collect();
    assert_eq!(roles, ["user", "assistant", "user"]);
    let verified = json(&post(fixture.port(), "/api/receipts/verify", "{}").await);
    assert_eq!(
        (verified["ok"].as_bool(), verified["count"].as_u64()),
        (Some(true), Some(2))
    );
}

/// What the console writes, sent on as it is written.
struct Shown(mpsc::UnboundedSender<Vec<u8>>);

impl Write for Shown {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let _ = self.0.send(bytes.to_vec());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Reads what the console shows until it ends with `end`.
async fn until(shown: &mut mpsc::UnboundedReceiver<Vec<u8>>, text: &mut String, end: &str) {
    while !text.ends_with(end) {
        let bytes = tokio::time::timeout(Duration::from_secs(10), shown.recv())
            .await
            .unwrap_or_else(|_| panic!("no {end:?} after {text:?}"))
            .unwrap();
        text.push_str(&String::from_utf8(bytes).unwrap());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_mid_reply_aborts_the_task_and_a_stop_at_the_prompt_ends_the_chat() {
    let fixture = ProviderFixture::new(stalled_provider().await).await;
    let chat = console(&fixture);
    chat.vault(Some(&fixture.vault.to_string_lossy()))
        .await
        .unwrap();
    console::seed(&fixture.vault).await.unwrap();
    let thread = chat.thread.clone();

    // The input stays open, so only a stop can end the chat.
    let (_send, mut said) = lines(&["Hi"]).await;
    let (stop, mut stops) = mpsc::channel(1);
    let (show, mut shown) = mpsc::unbounded_channel();
    let talking =
        tokio::spawn(async move { chat.talk(&mut said, &mut stops, &mut Shown(show)).await });
    let mut text = String::new();
    until(&mut shown, &mut text, "june> Nothing").await;
    stop.send(()).await.unwrap();
    until(&mut shown, &mut text, "· stopped\nyou> ").await;
    stop.send(()).await.unwrap();
    talking.await.unwrap().unwrap();
    while let Ok(bytes) = shown.try_recv() {
        text.push_str(&String::from_utf8(bytes).unwrap());
    }
    assert_eq!(text, "you> · thinking\njune> Nothing\n· stopped\nyou> \n");

    let journal = fixture
        .vault
        .join("journals")
        .join(format!("{thread}.jsonl"));
    let records = Follow::open(&journal).unwrap().read().unwrap();
    let stops: Vec<StopReason> = records
        .iter()
        .filter_map(|record| match record {
            Record::Run(Entry::Assistant { stop, .. }) => Some(*stop),
            _ => None,
        })
        .collect();
    assert_eq!(stops, [StopReason::Aborted]);
    assert_eq!(
        records.last(),
        Some(&Record::End(Outcome::Open(Open::Run(RunOutcome::Aborted))))
    );
}
