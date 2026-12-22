//! A conversation that moves between remote routes and keys: each task sends
//! only the exchanges made under its own route and key, across a restart.

use june_daemon::console::{self, Console};
use june_daemon::key;
use tokio::sync::mpsc;

use super::*;

const ALPHA: (&str, &str) = ("anthropic", "claude-sonnet-5-6");
const BRAVO: (&str, &str) = ("openai", "gpt-6.3-astra");

/// Saves the test key for `route` under a new id: a new account.
fn save_key(rig: &Rig, route: &str) {
    key::save(&*rig.secrets, route, &Secret::parse(KEY).unwrap()).unwrap();
}

fn body((route, model): (&str, &str), text: &str) -> String {
    json!({"route": route, "model": model, "text": text}).to_string()
}

/// Sends `text` and returns how many exchanges the label says it withheld.
async fn say(rig: &Rig, thread: &str, to: (&str, &str), text: &str) -> u64 {
    let path = format!("/api/threads/{thread}/turns");
    let (status, reply) = rig.call("POST", &path, Some(&body(to, text))).await;
    assert_eq!(status, 200, "{reply}");
    let frames = frames(&reply);
    assert!(
        frames.iter().any(|frame| frame["type"] == "saved"),
        "{reply}"
    );
    let label = frames
        .iter()
        .find(|frame| frame["type"] == "label")
        .unwrap();
    label["label"]["withheld"].as_u64().unwrap()
}

/// The texts of the last request's conversation, joined. The OpenAI wire
/// format carries the system prompt as a message too.
fn last_sent(faux: &Faux) -> String {
    let requests = faux.requests();
    let messages = requests.last().unwrap().body["messages"].clone();
    let texts = messages
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] != "system")
        .map(|message| match &message["content"] {
            Value::String(text) => text.clone(),
            parts => parts
                .as_array()
                .unwrap()
                .iter()
                .map(|part| part["text"].as_str().unwrap_or_default().to_owned())
                .collect(),
        });
    texts.collect::<Vec<_>>().join(" | ")
}

#[tokio::test]
async fn each_route_and_key_sends_only_its_own_exchanges_across_a_restart() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, false).await;
    save_key(&rig, ALPHA.0);
    save_key(&rig, BRAVO.0);
    let thread = rig.new_thread().await;

    assert_eq!(say(&rig, &thread, ALPHA, "alpha one").await, 0);
    assert_eq!(last_sent(&faux), "alpha one");
    assert_eq!(say(&rig, &thread, BRAVO, "bravo two").await, 1);
    assert_eq!(last_sent(&faux), "bravo two");

    let rig = rig.restart().await;
    let path = format!("/api/threads/{thread}/label");
    let (status, preview) = rig
        .call("POST", &path, Some(&body(ALPHA, "alpha three")))
        .await;
    assert_eq!(status, 200, "{preview}");
    assert_eq!(
        serde_json::from_str::<Value>(&preview).unwrap()["withheld"],
        1
    );
    assert_eq!(say(&rig, &thread, ALPHA, "alpha three").await, 1);
    assert_eq!(
        last_sent(&faux),
        "alpha one | Hello from the faux | alpha three"
    );

    // The same key entered again is a new account, which shares nothing.
    save_key(&rig, ALPHA.0);
    assert_eq!(say(&rig, &thread, ALPHA, "alpha four").await, 3);
    assert_eq!(last_sent(&faux), "alpha four");
    assert_eq!(rig.thread_turns(&thread).await.len(), 8);

    // The console reads the same count from the start of its task.
    let vault = rig.root.0.join("vault");
    let mut console = Console {
        http: HttpClient::new(),
        port: rig.server.port,
        token: TOKEN.to_owned(),
        thread: thread.clone(),
        route: ALPHA.0.to_owned(),
        model: ALPHA.1.to_owned(),
        disable_thinking: false,
        after: None,
    };
    console.after = console::last_seq(&vault, &thread).await.unwrap();
    let (send, mut lines) = mpsc::channel(1);
    send.send("alpha five".to_owned()).await.unwrap();
    drop(send);
    let (_stop, mut stops) = mpsc::channel(1);
    let mut out = Vec::new();
    console
        .talk(&mut lines, &mut stops, &mut out)
        .await
        .unwrap();
    let out = String::from_utf8(out).unwrap();
    let note = "· 3 earlier exchanges used another route or key, so June leaves them out";
    assert!(out.contains(note), "{out}");
    assert_eq!(
        last_sent(&faux),
        "alpha four | Hello from the faux | alpha five"
    );
}
