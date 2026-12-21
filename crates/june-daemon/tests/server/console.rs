//! `june chat`'s console against a daemon with a scripted model upstream.

use std::io::Write;
use std::time::Duration;

use june_agent::{Entry, Outcome as RunOutcome};
use june_core::{IdKind, Role, Thread, format_id};
use june_daemon::console::{self, Console};
use june_daemon::transcript;
use june_harness::task::{Open, Outcome, Record};
use june_llm::StopReason;
use june_runtime::Follow;
use tokio::sync::mpsc;

use super::tasks::stalled_provider;
use super::*;

pub(super) fn console(fixture: &ProviderFixture) -> Console {
    Console {
        http: HttpClient::new(),
        port: fixture.port(),
        token: TOKEN.to_owned(),
        thread: format_id(IdKind::Thread, 1_765_000_000_000, 7),
        route: "ollama".to_owned(),
        model: "m".to_owned(),
        disable_thinking: false,
        after: None,
    }
}

/// Lines for the console, with their sender kept open or dropped.
pub(super) async fn lines(texts: &[&str]) -> (mpsc::Sender<String>, mpsc::Receiver<String>) {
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

    // The thread Markdown is the readable record of both turns.
    let thread = thread_of(&fixture.vault, &chat.thread, 4).await;
    let turns: Vec<(Role, &str)> = thread
        .turns
        .iter()
        .map(|t| (t.role, t.text.as_str()))
        .collect();
    assert_eq!(
        turns,
        [
            (Role::User, "I am Ada."),
            (Role::Assistant, "Hello, Ada."),
            (Role::User, "Who am I?"),
            (Role::Assistant, "Ada."),
        ]
    );
    let meta = |key: &str| -> Vec<Option<String>> {
        let field = |t: &june_core::Turn| t.meta.as_ref()?.get(key)?.as_str().map(str::to_owned);
        thread.turns.iter().map(field).collect()
    };
    let records = journal(&fixture.vault, &chat.thread);
    let items: Vec<Option<String>> = transcript::said(&chat.thread, &records)
        .into_iter()
        .map(|said| Some(said.item))
        .collect();
    assert_eq!(meta("item"), items);
    let sent = send_hashes(&fixture.vault);
    assert_eq!(
        meta("receiptHash"),
        [None, Some(sent[0].clone()), None, Some(sent[1].clone())]
    );

    // `.june/` is rebuildable: without it the record and the chain stand.
    std::fs::remove_dir_all(fixture.vault.join(".june")).unwrap();
    assert_eq!(thread_of(&fixture.vault, &chat.thread, 4).await, thread);
    let verified = json(&post(fixture.port(), "/api/receipts/verify", "{}").await);
    assert_eq!(verified["ok"].as_bool(), Some(true), "{verified}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resumed_chat_carries_the_last_conversation_and_shows_only_new_turns() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_string()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply("Hello, Ada."), reply("Ada.")]).await;
    let fixture = ProviderFixture::new(url).await;
    let first = console(&fixture);
    first
        .vault(Some(&fixture.vault.to_string_lossy()))
        .await
        .unwrap();
    console::seed(&fixture.vault).await.unwrap();
    assert_eq!(
        console::last_conversation(&fixture.vault).await.unwrap(),
        None
    );
    let (_stop, mut stops) = mpsc::channel(1);
    let (send, mut said) = lines(&["I am Ada."]).await;
    drop(send);
    first
        .talk(&mut said, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    thread_of(&fixture.vault, &first.thread, 2).await;

    // An older conversation and a stray file are passed over.
    let journals = fixture.vault.join("journals");
    let older = journals.join(format!(
        "{}.jsonl",
        format_id(IdKind::Thread, 1_700_000_000_000, 3)
    ));
    let hour_ago = std::time::SystemTime::now() - Duration::from_secs(3600);
    std::fs::File::create(&older)
        .unwrap()
        .set_modified(hour_ago)
        .unwrap();
    std::fs::write(journals.join("notes.jsonl"), "").unwrap();

    let mut resumed = console(&fixture);
    resumed.thread = console::last_conversation(&fixture.vault)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(resumed.thread, first.thread);
    resumed.after = console::last_seq(&fixture.vault, &resumed.thread)
        .await
        .unwrap();
    let (send, mut said) = lines(&["Who am I?"]).await;
    drop(send);
    let mut out = Vec::new();
    resumed.talk(&mut said, &mut stops, &mut out).await.unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "you> · thinking\njune> Ada.\nyou> \n"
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
    assert_eq!(
        thread_of(&fixture.vault, &first.thread, 4)
            .await
            .turns
            .len(),
        4
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_can_continue_a_markdown_branch_and_save_its_own_turns() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_owned()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![
        reply("Hello, Ada."),
        reply("Ada."),
        reply("Hello again."),
    ])
    .await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    console::seed(&fixture.vault).await.unwrap();
    let mut chat = console(&fixture);
    let (_stop, mut stops) = mpsc::channel(1);

    let (send, mut input) = lines(&["I am Ada."]).await;
    drop(send);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    let parent = thread_of(&fixture.vault, &chat.thread, 2).await;
    let branch = post(
        port,
        &format!("/api/threads/{}/branch", parent.id),
        &serde_json::json!({"turn": parent.turns[1].id}).to_string(),
    )
    .await;
    assert_eq!(branch.status, 201);
    chat.thread = json(&branch)["id"].as_str().unwrap().to_owned();

    let (send, mut input) = lines(&["Who am I?"]).await;
    drop(send);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();

    thread_of(&fixture.vault, &chat.thread, 4).await;
    chat.after = console::last_seq(&fixture.vault, &chat.thread)
        .await
        .unwrap();
    let (send, mut input) = lines(&["Hello again."]).await;
    drop(send);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();

    let requests = upstream.await.unwrap();
    let turns: Vec<_> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(turns, ["I am Ada.", "Hello, Ada.", "Who am I?"]);

    let resumed: Vec<_> = requests[2]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(
        resumed,
        [
            "I am Ada.",
            "Hello, Ada.",
            "Who am I?",
            "Ada.",
            "Hello again."
        ]
    );

    let branch = thread_of(&fixture.vault, &chat.thread, 6).await;
    assert_eq!(branch.turns[2].text, "Who am I?");
    assert_eq!(branch.turns[3].text, "Ada.");
    assert_eq!(thread_of(&fixture.vault, &parent.id, 2).await, parent);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_can_continue_a_legacy_markdown_thread() {
    let (url, upstream) = fake_provider_scripted(vec![ScriptedTurn {
        chunks: vec!["Ada.".into()],
        complete: true,
    }])
    .await;
    let fixture = ProviderFixture::new(url).await;
    fixture.open_vault().await;
    console::seed(&fixture.vault).await.unwrap();
    let mut chat = console(&fixture);
    chat.thread = fixture.new_thread().await;
    let (path, mut markdown, _) =
        june_daemon::vault::find_thread_file(&fixture.vault, &chat.thread)
            .await
            .unwrap();
    markdown.push_str(
        r#"<!-- june:turn {"id":"m1","role":"user"} -->
## User

I am Ada.

<!-- june:turn {"id":"m2","role":"assistant"} -->
## Assistant

Hello, Ada.

"#,
    );
    std::fs::write(fixture.vault.join(path), markdown).unwrap();
    assert!(!fixture.vault.join("journals").exists());

    let (send, mut input) = lines(&["Who am I?"]).await;
    drop(send);
    let (_stop, mut stops) = mpsc::channel(1);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();

    let requests = upstream.await.unwrap();
    let turns: Vec<_> = requests[0]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(turns, ["I am Ada.", "Hello, Ada.", "Who am I?"]);
    assert_eq!(
        thread_of(&fixture.vault, &chat.thread, 4).await.turns[3].text,
        "Ada."
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrected_turns_reach_the_preview_and_next_request_without_rewriting_the_journal() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_owned()],
        complete: true,
    };
    let (url, upstream) = fake_provider_scripted(vec![reply("Monday."), reply("Friday.")]).await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    console::seed(&fixture.vault).await.unwrap();
    let mut chat = console(&fixture);
    let (_stop, mut stops) = mpsc::channel(1);
    let (send, mut input) = lines(&["Meet on Monday."]).await;
    drop(send);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    let mut thread = thread_of(&fixture.vault, &chat.thread, 2).await;
    let original = journal(&fixture.vault, &chat.thread);
    thread.turns[0].text = "Meet on Friday at noon.".into();
    thread.turns[1].text = "Friday at noon 📅".into();
    let path = fixture.vault.join(june_core::thread_path(&thread));
    std::fs::write(path, june_core::serialize_thread(&thread)).unwrap();

    let draft = "When?";
    let preview = post(
        port,
        &format!("/api/threads/{}/label", chat.thread),
        &serde_json::json!({"route":"ollama","model":"m","text":draft}).to_string(),
    )
    .await;
    assert_eq!(preview.status, 200);
    chat.after = console::last_seq(&fixture.vault, &chat.thread)
        .await
        .unwrap();
    let (send, mut input) = lines(&[draft]).await;
    drop(send);
    chat.talk(&mut input, &mut stops, &mut Vec::new())
        .await
        .unwrap();
    let requests = upstream.await.unwrap();
    let sent: Vec<_> = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .cloned()
        .collect();
    let expected = june_core::build_send_plan(&thread, draft);
    assert_eq!(
        serde_json::json!(sent),
        serde_json::json!(expected.messages)
    );
    assert_eq!(json(&preview)["parts"], serde_json::json!(expected.parts));
    assert_eq!(json(&preview)["totalChars"], expected.total_chars);
    let saved = thread_of(&fixture.vault, &chat.thread, 4).await;
    assert_eq!(&saved.turns[..2], &thread.turns);
    assert!(journal(&fixture.vault, &chat.thread).starts_with(&original));
}

/// Conversation `id`'s thread once it holds `turns` turns; the task writes
/// it after its last event.
#[tokio::test]
async fn a_removed_turn_stays_removed_and_a_lost_save_is_recovered() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_owned()],
        complete: true,
    };
    let replies = Vec::from(["One.", "Two.", "Three.", "Four."].map(reply));
    let (url, upstream) = fake_provider_scripted(replies).await;
    let fixture = ProviderFixture::new(url).await;
    fixture.open_vault().await;
    console::seed(&fixture.vault).await.unwrap();
    let mut chat = console(&fixture);
    let (_stop, mut stops) = mpsc::channel(1);
    let mut talk = async |chat: &mut Console, said: &[&str]| {
        let (send, mut input) = lines(said).await;
        drop(send);
        chat.talk(&mut input, &mut stops, &mut Vec::new())
            .await
            .unwrap();
        chat.after = console::last_seq(&fixture.vault, &chat.thread)
            .await
            .unwrap();
    };
    let texts = |thread: &Thread| -> Vec<String> {
        thread.turns.iter().map(|turn| turn.text.clone()).collect()
    };

    talk(&mut chat, &["First.", "Second."]).await;
    let mut thread = thread_of(&fixture.vault, &chat.thread, 4).await;
    thread.turns.drain(..2);
    let path = fixture.vault.join(june_core::thread_path(&thread));
    let removed = june_core::serialize_thread(&thread);
    std::fs::write(&path, &removed).unwrap();
    talk(&mut chat, &["Third."]).await;
    let saved = thread_of(&fixture.vault, &chat.thread, 4).await;
    assert_eq!(texts(&saved), ["Second.", "Two.", "Third.", "Three."]);

    // The daemon stopped after journaling the third exchange but before
    // saving it to the thread.
    std::fs::write(&path, &removed).unwrap();
    talk(&mut chat, &["Fourth."]).await;
    let saved = thread_of(&fixture.vault, &chat.thread, 6).await;
    let expected = ["Second.", "Two.", "Third.", "Three.", "Fourth.", "Four."];
    assert_eq!(texts(&saved), expected);

    let requests = upstream.await.unwrap();
    let sent = |n: usize| -> Vec<String> {
        let messages = requests[n]["messages"].as_array().unwrap().iter();
        let conversation = messages.filter(|message| message["role"] != "system");
        conversation
            .map(|message| message["content"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(sent(2), ["Second.", "Two.", "Third."]);
    assert_eq!(sent(3), expected[..5]);
}

async fn thread_of(vault: &std::path::Path, id: &str, turns: usize) -> Thread {
    let what = format!("the thread of {id} never held {turns} turns");
    wait_until(&what, Duration::from_secs(5), || async move {
        let (_, _, thread) = june_daemon::vault::find_thread_file(vault, id).await?;
        (thread.turns.len() >= turns).then_some(thread)
    })
    .await
}

fn journal(vault: &std::path::Path, id: &str) -> Vec<Record> {
    let path = vault.join("journals").join(format!("{id}.jsonl"));
    Follow::open(&path).unwrap().read().unwrap()
}

/// The hashes of the vault's `send` receipts, in order.
fn send_hashes(vault: &std::path::Path) -> Vec<String> {
    let mut files: Vec<_> = std::fs::read_dir(vault.join("receipts"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    files.sort();
    files
        .iter()
        .flat_map(|file| {
            std::fs::read_to_string(file)
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .map(|line| serde_json::from_str::<Value>(&line).unwrap())
        .filter(|receipt| receipt["kind"] == "send")
        .map(|receipt| receipt["hash"].as_str().unwrap().to_owned())
        .collect()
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
