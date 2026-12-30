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

pub(super) fn says(text: &str) -> (Value, &'static str) {
    (json!({ "content": text }), "stop")
}

pub(super) fn calls(name: &str, arguments: Value) -> (Value, &'static str) {
    let function = json!({"name": name, "arguments": arguments.to_string()});
    let call = json!({"index": 0, "id": "c1", "type": "function", "function": function});
    (json!({ "tool_calls": [call] }), "tool_calls")
}

/// What the model is asked when the person says each line of `text` to a June
/// that serves the vault at `root`, or its own.
async fn say(root: Option<&Path>, text: &str, script: Vec<(Value, &'static str)>) -> Said {
    let (url, upstream) = scripted(script, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let root = root.unwrap_or(&june.vault).to_owned();
    let mut chat = console(&june);
    chat.thread = june_core::format_id(
        june_core::IdKind::Thread,
        1_765_000_000_000,
        text.len() as u128,
    );
    chat.vault(Some(&root.to_string_lossy())).await.unwrap();
    let (send, mut said) = lines(&Vec::from_iter(text.lines())).await;
    drop(send);
    let (_stop, mut stops) = mpsc::channel(1);
    let mut out = Vec::new();
    let talk = chat.talk(&mut said, &mut stops, &mut out);
    talk.await.unwrap();
    let asked = upstream.await.unwrap();
    let shown = String::from_utf8(out).unwrap();
    Said {
        june,
        root,
        asked,
        shown,
    }
}

struct Said {
    june: ProviderFixture,
    root: PathBuf,
    asked: Vec<Value>,
    /// What the terminal shows.
    shown: String,
}

/// The last tool result that `request` carries.
fn result(request: &Value) -> &str {
    let messages = request["messages"].as_array().unwrap();
    let result = messages.iter().rfind(|message| message["role"] == "tool");
    result.unwrap()["content"].as_str().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_habit_is_counted_through_a_restart_and_the_persons_own_correction() {
    let walk = json!({"habit": "walk", "amount": 30, "unit": "minutes", "day": "2026-12-20"});
    let script = vec![calls("save_habit", walk), says("Saved.")];
    let first = say(None, "I walked 30 minutes.", script).await;
    let tools = [
        "about_june",
        "find_notes",
        "list_reminders",
        "read_habits",
        "save_habit",
        "save_note",
        "set_reminder",
        "take_out",
    ];
    assert_eq!(offered(&first.asked[0]), tools);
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
async fn a_note_is_a_file_and_is_found_by_its_word_after_a_restart() {
    let note = json!({"title": "Boiler code", "text": "The boiler code is E4."});
    let script = vec![calls("save_note", note), says("Saved.")];
    let first = say(None, "Note that the boiler code is E4.", script).await;
    let saved = result(&first.asked[1]);
    let file = saved.strip_prefix("Saved in the vault as ").unwrap();
    let file = first.root.join(file.split(": ").next().unwrap());
    let text = std::fs::read_to_string(&file).unwrap();
    assert_eq!(text, "# Boiler code\n\nThe boiler code is E4.\n");
    first.june.server.close().await;

    let find = json!({"words": "boiler"});
    let script = vec![calls("find_notes", find), says("E4.")];
    let second = say(Some(&first.root), "Tell me the boiler code.", script).await;
    let found = result(&second.asked[1]);
    assert!(found.contains("The boiler code is E4."), "{found}");
    second.june.server.close().await;

    // June's code has looked before the model reads a question.
    let script = vec![says("E4.")];
    let third = say(Some(&first.root), "What was the boiler code?", script).await;
    let found = result(&third.asked[0]);
    assert!(found.contains("The boiler code is E4."), "{found}");
    third.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_core_june_wrote_gets_the_new_tools_and_an_edited_one_stays() {
    let vault = TempDir::new();
    seed(&vault.path).await.unwrap();
    let core = vault.path.join("skills/core/node.json");
    let habits = EARLIER
        .replace(
            "[]},\n  \"cav",
            "[\"read_habits\", \"save_habit\"]},\n  \"cav",
        )
        .replace("[\"read\"]", "[\"read\", \"write\"]");
    let notes = habits.replace(
        "\"read_habits\", \"save_habit\"",
        "\"find_notes\", \"read_habits\", \"save_habit\", \"save_note\"",
    );
    let reminders = notes
        .replace("\"read_habits\"", "\"list_reminders\", \"read_habits\"")
        .replace("\"save_note\"", "\"save_note\", \"set_reminder\"");
    let about = reminders.replace("\"find_notes\"", "\"about_june\", \"find_notes\"");
    let out = about.replace("\"set_reminder\"", "\"set_reminder\", \"take_out\"");
    let edited = EARLIER.replace("\"turns\": 8", "\"turns\": 6");
    for (written, tools) in [
        (EARLIER, 8),
        (&habits[..], 8),
        (&notes[..], 8),
        (&reminders[..], 8),
        (&about[..], 8),
        (&out[..], 8),
        (&edited[..], 0),
    ] {
        std::fs::write(&core, written).unwrap();
        let said = say(Some(&vault.path), "Hello", vec![says("Hello.")]).await;
        assert_eq!(offered(&said.asked[0]).len(), tools);
        let now = std::fs::read_to_string(&core).unwrap();
        assert_eq!(now == written, tools == 0);
        said.june.server.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_core_june_wrote_gets_the_new_words_and_an_edited_one_stays() {
    let vault = TempDir::new();
    seed(&vault.path).await.unwrap();
    let core = vault.path.join("skills/core/SKILL.md");
    let now = std::fs::read_to_string(&core).unwrap();
    let before = now.replace("Do not make up facts.", "Say what you do not know.");
    assert_ne!(before, now);
    let edited = before.replace("plain words", "rhymes");
    for (written, after) in [(&before, &now), (&edited, &edited)] {
        std::fs::write(&core, written).unwrap();
        let said = say(Some(&vault.path), "Hello", vec![says("Hello.")]).await;
        assert_eq!(&std::fs::read_to_string(&core).unwrap(), after);
        said.june.server.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_save_that_did_not_happen_is_told_and_asked_for_once_more() {
    let swim = json!({"habit": "swim", "day": "2026-12-20"});
    let script = vec![
        says("I've saved your swim!"),
        calls("save_habit", swim),
        says("I've saved your swim. Well done!"),
        says("Good night."),
    ];
    let said = say(None, "I swam on Sunday.\nI am tired.", script).await;
    let again = said.asked[1]["messages"].to_string();
    assert!(again.contains("I swam") && !again.contains("saved your swim"));
    assert!(said.root.join("habits/2026.md").exists());
    assert!(again.contains("I swam on Sunday."));
    let told = "I've saved your swim!\n\n(Nothing was saved with this answer.)";
    june_threads(&said.root, told).await;
    // The next request does not teach the model to say so without a call.
    let next = said.asked[3]["messages"].to_string();
    assert!(
        next.contains("save_habit") && next.contains("Done."),
        "{next}"
    );
    assert!(!next.contains("saved your swim"), "{next}");
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_is_asked_for_once_more_without_tools_and_never_shown() {
    let script = vec![
        says("I do not have a tool for that. However, I can take a note."),
        says("About eight minutes."),
        says("I cannot send messages."),
        says("I cannot send it. I can write it for you."),
    ];
    let talk = "How long do I boil an egg?\nText Marta that dinner is at eight.";
    let said = say(None, talk, script).await;
    assert!(!said.asked[0]["tools"].as_array().unwrap().is_empty());
    let again = &said.asked[1];
    assert!(again.get("tools").is_none(), "{again}");
    let words = again["messages"].to_string();
    assert!(words.contains("You have no tools here."), "{words}");
    assert!(words.contains("You are June") && words.contains("boil an egg"));
    assert!(!words.contains("However, I can take a note"), "{words}");
    // A true refusal is told once, in June's words for a talk without tools.
    let next = said.asked[2]["messages"].to_string();
    assert!(next.contains("About eight minutes.") && !next.contains("take a note"));
    let last = "I cannot send it. I can write it for you.";
    let threads = june_threads(&said.root, last).await;
    for (words, stands) in [
        ("About eight minutes.", true),
        (last, true),
        ("I do not have a tool", false),
        ("I cannot send messages.", false),
    ] {
        assert_eq!(threads.contains(words), stands, "{words}: {threads}");
        assert_eq!(said.shown.contains(words), stands, "{}", said.shown);
    }
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_empty_answer_is_asked_for_once_more_unless_a_tool_changed_something() {
    let note = json!({"title": "Boiler code", "text": "The boiler code is E4."});
    let script = vec![
        says(""),
        says("Basil and a fern."),
        calls("save_note", note),
        says(""),
    ];
    let talk = "Which plants do I have?\nNote that the boiler code is E4.";
    let said = say(None, talk, script).await;
    assert_eq!(said.asked.len(), 4);
    assert!(said.asked[1].get("tools").is_none());
    assert!(said.shown.contains("Basil and a fern."), "{}", said.shown);
    said.june.server.close().await;

    // Empty again: June says so.
    let said = say(None, "And flowers?", vec![says(""), says(" ")]).await;
    assert!(
        said.shown.contains("The model gave an empty answer twice"),
        "{}",
        said.shown
    );
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_that_stands_is_shown() {
    // June asks once more for one message, here because of the untrue reply.
    let script = vec![
        says("I've saved your swim!"),
        says("I cannot save that. Tell me the day."),
    ];
    let said = say(None, "I swam.", script).await;
    assert_eq!(said.asked.len(), 2);
    let stands = "I cannot save that. Tell me the day.";
    june_threads(&said.root, stands).await;
    assert!(said.shown.contains(stands), "{}", said.shown);
    said.june.server.close().await;
}

/// Every conversation file in the vault at `root`, as one text, once it holds
/// `last`: a task writes its thread after the event that ends it.
async fn june_threads(root: &Path, last: &str) -> String {
    let limit = Duration::from_secs(10);
    wait_until("the thread's last reply", limit, async || {
        Some(read_threads(root)).filter(|text| text.contains(last))
    })
    .await
}

fn read_threads(root: &Path) -> String {
    let mut text = String::new();
    let mut folders = vec![root.join("threads")];
    while let Some(folder) = folders.pop() {
        // A new vault has no threads yet, and June replaces a file by
        // renaming a new one over it: what is not there is read next time.
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else {
                text.push_str(&std::fs::read_to_string(path).unwrap_or_default());
            }
        }
    }
    text
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_tells_of_itself_from_the_running_task() {
    // June's code has looked before the model reads the question.
    let first = say(None, "Which model are you?", vec![says("qwen.")]).await;
    let told = result(&first.asked[0]);
    let model = first.asked[0]["model"].as_str().unwrap();
    assert!(told.contains(&format!("my words is {model}.")), "{told}");
    for part in [
        "my instructions (",
        "the list of my tools (",
        "your message (",
    ] {
        assert!(told.contains(part), "{told}");
    }
    assert!(!told.contains("before in this conversation"), "{told}");
    // Only the replies of one long answer are summed up.
    assert!(!told.contains("sum up"), "{told}");
    first.june.server.close().await;

    // The reason is the one that June's code gave in the answer before.
    let note = json!({"title": "Sister", "text": "My sister has a new job."});
    let script = vec![calls("save_note", note), says("Shall I?"), says("Sorry.")];
    let talk = "My sister has a new job.\nWhy didn't you save that?";
    let second = say(None, talk, script).await;
    let refused = result(&second.asked[1]).to_owned();
    let told = result(&second.asked[2]);
    assert!(told.contains("this reason:\n- "), "{told}");
    assert!(told.contains(&refused), "{told}");
    second.june.server.close().await;

    // A model may also ask by itself.
    let ask = json!({"subject": "abilities"});
    let script = vec![calls("about_june", ask), says("Much.")];
    let third = say(None, "Tell me about you.", script).await;
    let told = result(&third.asked[1]);
    assert!(told.contains("I can save a note"), "{told}");
    assert!(told.contains("nothing else yet"), "{told}");
    third.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_list_of_what_the_model_reads_is_the_request_that_was_sent() {
    // The second question makes June's own code look before the model reads it.
    let texts = ["Good morning!", "Which model are you?"];
    let script = texts.iter().map(|_| says("Hello.")).collect();
    let (url, upstream) = scripted(script, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    june.open_vault().await;
    let id = june.new_thread().await;
    let mut labels = Vec::new();
    for text in texts {
        let turn = june.turn(&id, "m", text).await;
        labels.push(parse_sse_frames(&turn.body)[0]["label"]["reads"].clone());
    }
    let whats = |label: &Value| -> Vec<String> {
        let parts = label.as_array().unwrap().iter();
        parts
            .map(|part| part["what"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(whats(&labels[0]).len(), 4, "{}", labels[0]);
    let second = whats(&labels[1]);
    assert_eq!(second.len(), 6, "{second:?}");
    assert_eq!(second[3], "what was said before in this conversation");
    assert_eq!(second[5], "what I looked up for it");

    let asked = upstream.await.unwrap();
    for (label, request) in labels.iter().zip(&asked) {
        let text = |value: &Value| value.as_str().map_or(0, str::len);
        let messages = request["messages"].as_array().unwrap().iter();
        let mut bytes: usize = messages
            .map(|message| {
                let calls = message["tool_calls"].as_array();
                let calls = calls.into_iter().flatten().map(|call| {
                    let function = &call["function"];
                    text(&call["id"]) + text(&function["name"]) + text(&function["arguments"])
                });
                text(&message["content"]) + calls.sum::<usize>()
            })
            .sum();
        for tool in request["tools"].as_array().unwrap() {
            let tool = &tool["function"];
            bytes += text(&tool["name"]) + text(&tool["description"]);
            bytes += tool["parameters"].to_string().len();
        }
        let parts = label.as_array().unwrap();
        let listed: u64 = parts
            .iter()
            .map(|part| part["tokens"].as_u64().unwrap())
            .sum();
        let sent = bytes as u64 / 3;
        // Each part is rounded up; a result also counts its call's id and name.
        assert!(
            (sent..sent + 30).contains(&listed),
            "{listed} listed, {sent} sent: {label}"
        );
        for part in parts {
            for key in ["by", "why", "whenShort"] {
                assert!(!part[key].as_str().unwrap().is_empty(), "{part}");
            }
        }
    }
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_june_saved_can_be_taken_back_once_and_nothing_else() {
    let walk = json!({"habit": "walk", "amount": 30, "unit": "minutes", "day": "2026-12-20"});
    let script = vec![calls("save_habit", walk), says("Saved.")];
    let said = say(None, "I walked 30 minutes.", script).await;
    let file = said.root.join("habits/2026.md");
    let before = std::fs::read_to_string(&file).unwrap();
    let line = before.lines().last().unwrap();
    let port = said.june.port();
    let undo = json!({"file": "habits/2026.md", "line": line}).to_string();
    let answer = post(port, "/api/undo", &undo).await;
    assert_eq!(json(&answer), json!({"undone": true}));
    let after = std::fs::read_to_string(&file).unwrap();
    assert_eq!(after, before.replace(&format!("{line}\n"), ""));
    let again = post(port, "/api/undo", &undo).await;
    assert_eq!(json(&again), json!({"undone": false}));
    let core = json!({"file": "core.md", "line": "x"}).to_string();
    assert_eq!(post(port, "/api/undo", &core).await.status, 400);
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_walk_changed_by_word_is_one_line_and_undo_brings_the_old_one_back() {
    let walk = json!({"habit": "walk", "amount": 30, "unit": "minutes", "day": "2026-12-20"});
    let first = say(
        None,
        "I walked 30 minutes.",
        vec![calls("save_habit", walk), says("Saved.")],
    )
    .await;
    let file = first.root.join("habits/2026.md");
    let before = std::fs::read_to_string(&file).unwrap();
    first.june.server.close().await;

    // Named, since June does not know today on Windows and would ask.
    let to = json!({"habit": "walk", "amount": 45, "day": "2026-12-20"});
    let script = vec![calls("save_habit", to), says("Changed.")];
    let words = "Change my walk of 2026-12-20 to 45 minutes";
    let said = say(Some(&first.root), words, script).await;
    let told = result(&said.asked[1]);
    assert!(told.starts_with("Changed in the habits file"), "{told}");
    let after = std::fs::read_to_string(&file).unwrap();
    assert_eq!(after, before.replace("30 minutes", "45 minutes"));
    let undo = json!({
        "file": "habits/2026.md",
        "line": "- 2026-12-20 walk: 45 minutes",
        "was": {"file": "habits/2026.md", "line": "- 2026-12-20 walk: 30 minutes"},
    });
    let (port, undo) = (said.june.port(), undo.to_string());
    let answer = post(port, "/api/undo", &undo).await;
    assert_eq!(json(&answer), json!({"undone": true}));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), before);
    let again = post(port, "/api/undo", &undo).await;
    assert_eq!(json(&again), json!({"undone": false}));
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_corrected_number_is_put_right_before_the_model_reads_the_message() {
    let walk = json!({"habit": "walk", "amount": 5, "unit": "km", "day": "2026-12-20"});
    let words = "I walked 5 km.\nActually the walk was 6 km, not 5.";
    let script = vec![
        calls("save_habit", walk),
        says("Saved."),
        says("6 km it is."),
    ];
    let said = say(None, words, script).await;
    assert_eq!(said.asked.len(), 3, "one request for the correction");
    let told = result(&said.asked[2]);
    assert!(told.starts_with("Changed in the habits file"), "{told}");
    let file = std::fs::read_to_string(said.root.join("habits/2026.md")).unwrap();
    assert!(file.ends_with("- 2026-12-20 walk: 6 km\n"), "{file}");
    assert!(said.shown.contains("6 km it is."), "{}", said.shown);
    said.june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_skill_dropped_into_the_vault_works_in_the_next_message() {
    let vault = TempDir::new();
    let first = say(Some(&vault.path), "Make some tea.", vec![says("Hot.")]).await;
    assert!(!offered(&first.asked[0]).contains(&"read_skill"));
    // The same June, before the folder is there and after.
    let port = first.june.server.port;
    let reads = |route: &str, model: &str| {
        let asked = json!({"route": route, "model": model, "text": "hi", "target": "chat"});
        async move {
            let label = post(port, "/api/label", &asked.to_string()).await;
            assert_eq!(label.status, 200, "{}", label.body);
            label.body
        }
    };
    let away = ("anthropic", "claude-sonnet-5-6");
    let listed = "the list of your skills";
    assert!(!reads(away.0, away.1).await.contains(listed));
    let folder = vault.path.join("skills/tea");
    std::fs::create_dir_all(&folder).unwrap();
    let text = "---\nname: tea\ndescription: How they like it.\n---\n\nSteep it for 7 minutes.\n";
    std::fs::write(folder.join("SKILL.md"), text).unwrap();
    // A model elsewhere gets the list; one here does not.
    assert!(reads(away.0, away.1).await.contains(listed));
    assert!(!reads("ollama", "m").await.contains(listed));
    first.june.server.close().await;

    // June's code opens the one that the message asks for.
    let talk = "Make some tea.\nHow long do I boil an egg?";
    let script = vec![says("Seven."), says("Eight.")];
    let said = say(Some(&vault.path), talk, script).await;
    assert!(offered(&said.asked[0]).contains(&"read_skill"));
    assert!(result(&said.asked[0]).ends_with("Steep it for 7 minutes."));
    assert!(said.shown.contains("read_skill"), "{}", said.shown);
    assert!(!offered(&said.asked[1]).contains(&"read_skill"));
    said.june.server.close().await;
}
