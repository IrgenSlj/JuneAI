//! June's own tools through the whole daemon: offered to the model, run on
//! the vault, and still there after a restart.

use june_daemon::console::seed;
use serde_json::json;
use std::path::Path;
use tokio::sync::mpsc;

use super::catalog::{offered, scripted};
use super::console::{console, lines};
use super::provider::ProviderFixture;
use super::*;

/// The core June wrote into a new vault until 2026-12-22.
const EARLIER: &str = r#"{
  "schema": 1,
  "kind": "core",
  "tools": {"allow": []},
  "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local", "remote"]},
  "budget": {"turns": 8, "tokens": 100000, "usd_micros": 1000000, "wall_s": 300}
}
"#;

fn says(text: &str) -> (Value, &'static str) {
    (json!({ "content": text }), "stop")
}

fn calls(name: &str, arguments: Value) -> (Value, &'static str) {
    let function = json!({"name": name, "arguments": arguments.to_string()});
    let call = json!({"index": 0, "id": "c1", "type": "function", "function": function});
    (json!({ "tool_calls": [call] }), "tool_calls")
}

/// What the model is asked when the person says `line` to a June that serves
/// the vault at `root`, or its own.
async fn say(root: Option<&Path>, line: &str, script: Vec<(Value, &'static str)>) -> Said {
    let (url, upstream) = scripted(script, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let root = root.unwrap_or(&june.vault).to_owned();
    let mut chat = console(&june);
    chat.thread = june_core::format_id(
        june_core::IdKind::Thread,
        1_765_000_000_000,
        line.len() as u128,
    );
    chat.vault(Some(&root.to_string_lossy())).await.unwrap();
    let (send, mut said) = lines(&[line]).await;
    drop(send);
    let (_stop, mut stops) = mpsc::channel(1);
    let mut out = Vec::new();
    let talk = chat.talk(&mut said, &mut stops, &mut out);
    talk.await.unwrap();
    let asked = upstream.await.unwrap();
    Said { june, root, asked }
}

struct Said {
    june: ProviderFixture,
    root: PathBuf,
    asked: Vec<Value>,
}

/// The last tool result that `request` carries.
fn result(request: &Value) -> &str {
    let messages = request["messages"].as_array().unwrap();
    let result = messages.iter().rfind(|message| message["role"] == "tool");
    result.unwrap()["content"].as_str().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_habit_is_counted_through_a_restart_and_the_persons_own_correction() {
    let walk = json!({"habit": "walk", "amount": 30, "unit": "minutes"});
    let script = vec![calls("save_habit", walk), says("Saved.")];
    let first = say(None, "I walked 30 minutes.", script).await;
    assert_eq!(offered(&first.asked[0]), ["read_habits", "save_habit"]);
    assert!(result(&first.asked[1]).starts_with("Saved in the habits file"));
    first.june.server.close().await;

    let file = std::fs::read_dir(first.root.join("habits")).unwrap();
    let file = file.map(|entry| entry.unwrap().path()).next().unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::write(&file, text.replace("30 minutes", "45 minutes")).unwrap();

    let script = vec![
        calls(
            "read_habits",
            json!({"habit": "walk", "from": "2020-01-01"}),
        ),
        says("45 minutes."),
    ];
    let second = say(Some(&first.root), "How much did I walk?", script).await;
    let read = result(&second.asked[1]);
    assert!(
        read.contains("walk: entries 1, days 1, total 45 minutes"),
        "{read}"
    );
    second.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_core_june_wrote_gets_the_new_tools_and_an_edited_one_stays() {
    let vault = TempDir::new();
    seed(&vault.path).await.unwrap();
    let core = vault.path.join("skills/core/node.json");
    let edited = EARLIER.replace("\"turns\": 8", "\"turns\": 6");
    for (written, tools) in [(EARLIER, 2), (&edited[..], 0)] {
        std::fs::write(&core, written).unwrap();
        let said = say(Some(&vault.path), "Hello", vec![says("Hello.")]).await;
        assert_eq!(offered(&said.asked[0]).len(), tools);
        let now = std::fs::read_to_string(&core).unwrap();
        assert_eq!(now == written, tools == 0);
        said.june.server.close().await;
    }
}
