//! June says what it lacks in the conversation, and answers the message it
//! could not answer once the person has repaired it.

use std::net::TcpListener;

use eframe::egui::{Event, Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_daemon::opening::Opener;
use june_desk::talk::{Choice, Models, Phase};
use june_screen::State;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{CANNOT_RUN, Host, TempDir, free_port, provider, provider_at, says};
use crate::talk::{is_idle, messages};
use crate::window::find;

const KEPT: &str = "Your message waits here";

/// A window whose model has answered "Hi" and stops at the next message.
fn stopped(root: &TempDir, port: u16) -> (Host, Desk) {
    stopped_with(root, port, Vec::new())
}

/// The same where `openers` can start its model's program.
fn stopped_with(root: &TempDir, port: u16, openers: Vec<Opener>) -> (Host, Desk) {
    provider_at(port, &["qwen3:8b"], vec![says(&["Good evening."])]);
    let model = format!("http://127.0.0.1:{port}/v1");
    let host = Host::opening(root, Some(model), Catalog::default(), openers);
    let mut desk = Desk::new(root);
    desk.ready();
    ask(&mut desk, "Hi");
    desk.until(|seen| shows(seen, "Good evening."));
    while !is_idle(&desk.talk) {
        desk.frame(Vec::new());
    }
    ask(&mut desk, "Until when?");
    desk.until(|seen| shows(seen, "Ollama does not answer"));
    (host, desk)
}

fn ask(desk: &mut Desk, words: &str) {
    desk.write(words);
    desk.key(Key::Enter, Modifiers::NONE);
}

fn come_back(desk: &mut Desk) {
    desk.frame(vec![Event::WindowFocused(true)]);
}

#[test]
fn a_person_who_returns_again_and_again_has_june_look_once_at_a_time() {
    let (root, port) = (TempDir::new(), free_port());
    let (_host, mut desk) = stopped(&root, port);
    // It takes each request and answers none, so the first look goes on.
    let silent = TcpListener::bind(("127.0.0.1", port)).unwrap();
    silent.set_nonblocking(true).unwrap();
    for _ in 0..5 {
        come_back(&mut desk);
    }
    let mut held = Vec::new();
    desk.until(|_| {
        held.extend(silent.accept());
        !held.is_empty()
    });
    for _ in 0..40 {
        desk.frame(Vec::new());
        std::thread::sleep(std::time::Duration::from_millis(5));
        held.extend(silent.accept());
    }
    assert_eq!(held.len(), 1);
}

#[test]
fn june_asks_in_the_conversation_and_answers_by_itself_after_the_repair() {
    let (root, port) = (TempDir::new(), free_port());
    let (_host, mut desk) = stopped(&root, port);
    let seen = desk.frame(Vec::new());
    let words = find(&seen, "I cannot answer: Ollama does not answer me");
    assert!(words.words.contains(KEPT), "{words:?}");
    assert!(words.at.min.y > find(&seen, "Until when?").at.max.y);
    assert!(words.is_whole(), "{words:?}");
    find(&seen, "Choose a model");
    assert!(!shows(&seen, "Message June"));
    assert_eq!(desk.eye().state(), State::Error);
    let asked = ["> Hi", "Good evening.", "> Until when?"];
    assert_eq!(messages(&desk.talk), asked, "June's own turn is no message");

    // Nothing is repaired yet: June looks, and says nothing new meanwhile.
    come_back(&mut desk);
    for _ in 0..40 {
        let seen = desk.frame(Vec::new());
        assert!(shows(&seen, KEPT) && !shows(&seen, "Message June"));
        assert_eq!(desk.eye().state(), State::Error);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    provider_at(port, &["qwen3:8b"], vec![says(&["Until ten."])]);
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "Look again").at.center());
    let seen = desk.until(|seen| shows(seen, "Until ten."));
    assert!(!shows(&seen, "I cannot answer"));
    assert_ne!(desk.eye().state(), State::Error);
    let answered = [&asked[..], &["Until ten."]].concat();
    assert_eq!(messages(&desk.talk), answered, "asked once");
}

/// A program that leaves `mark` in `root` when it starts, and stays.
#[cfg(unix)]
fn marks(root: &TempDir) -> Vec<Opener> {
    let script = format!(
        "echo x >> '{}' && exec sleep 5",
        root.0.join("mark").display()
    );
    vec![Opener {
        needs: "/bin/sh".into(),
        program: "/bin/sh".into(),
        args: vec!["-c".to_owned(), script],
    }]
}

#[cfg(unix)] // The program is a shell script.
#[test]
fn one_press_opens_ollama_and_june_answers_the_message_it_kept() {
    let (root, port) = (TempDir::new(), free_port());
    let (_host, mut desk) = stopped_with(&root, port, marks(&root));
    let mark = root.0.join("mark");
    // Neither time nor a return to the window opens it.
    come_back(&mut desk);
    for _ in 0..40 {
        let seen = desk.frame(Vec::new());
        assert!(shows(&seen, "I cannot answer") && shows(&seen, KEPT));
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!mark.exists(), "only the person's press opens it");

    let seen = desk.frame(Vec::new());
    find(&seen, "Choose a model");
    desk.press(find(&seen, "Open Ollama").at.center());
    let seen = desk.until(|seen| shows(seen, "I am opening Ollama") && mark.exists());
    assert!(shows(&seen, KEPT) && !shows(&seen, "Open Ollama"));
    provider_at(port, &["qwen3:8b"], vec![says(&["Until ten."])]);
    desk.until(|seen| shows(seen, "Until ten."));
    let said = ["> Hi", "Good evening.", "> Until when?", "Until ten."];
    assert_eq!(messages(&desk.talk), said, "asked once");
    assert_eq!(std::fs::read_to_string(mark).unwrap(), "x\n", "opened once");
}

#[cfg(unix)]
#[test]
fn an_ollama_that_does_not_open_is_said_and_can_be_tried_again() {
    let (root, port) = (TempDir::new(), free_port());
    let mut openers = marks(&root);
    openers[0].args = vec!["-c".to_owned(), "exit 3".to_owned()];
    let (_host, mut desk) = stopped_with(&root, port, openers);
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "Open Ollama").at.center());
    let seen = desk.until(|seen| shows(seen, "I could not open Ollama"));
    assert!(shows(&seen, KEPT) && shows(&seen, "Open Ollama"));
}

#[test]
fn a_model_that_cannot_run_is_said_and_another_can_answer() {
    let root = TempDir::new();
    let replies = vec![(Vec::new(), CANNOT_RUN), says(&["Good evening."])];
    let model = provider(&["qwen3:8b", "small"], replies);
    let _host = Host::new(&root, Some(model), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    ask(&mut desk, "Hi");
    let seen = desk.until(|seen| shows(seen, "I think with qwen3:8b, and this computer could not"));
    assert!(shows(&seen, KEPT));
    desk.press(find(&seen, "Choose a model").at.center());
    let seen = desk.until(|seen| shows(seen, "small"));
    desk.press(find(&seen, "small").at.center());
    // The words were for the other model, so the person sends them again.
    desk.until(|seen| shows(seen, "Send") && !shows(seen, "qwen3:8b"));
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Good evening."));
}

/// On the first day no message waits yet: the button stands with the models.
#[cfg(unix)]
#[test]
fn a_closed_ollama_opens_from_the_list_of_models_too() {
    let (root, port) = (TempDir::new(), free_port());
    let model = format!("http://127.0.0.1:{port}/v1");
    let _host = Host::opening(&root, Some(model), Catalog::default(), marks(&root));
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Open Ollama"));
    assert!(!shows(&seen, "Get Ollama"), "it is here already");
    desk.press(find(&seen, "Open Ollama").at.center());
    let mark = root.0.join("mark");
    desk.until(|seen| shows(seen, "Opening Ollama") && mark.exists());
    provider_at(port, &["qwen3:8b"], vec![]);
    desk.until(|seen| shows(seen, "qwen3:8b"));
    assert_eq!(*desk.talk.phase(), Phase::NeedsModel, "the person chooses");
}

#[test]
fn another_model_gets_the_kept_message_only_from_the_person() {
    let (root, port) = (TempDir::new(), free_port());
    let (_host, mut desk) = stopped(&root, port);
    // The model is gone for good; another one runs there now.
    provider_at(port, &["a-model"], vec![says(&["Until ten."])]);
    come_back(&mut desk);
    let seen = desk.until(|seen| shows(seen, "it is not in Ollama any more"));
    desk.press(find(&seen, "Choose a model").at.center());
    let seen = desk.until(|seen| shows(seen, "a-model"));
    desk.press(find(&seen, "a-model").at.center());
    let seen = desk.frame(Vec::new());
    assert!(matches!(desk.talk.phase(), Phase::Ready(_)));
    assert!(!desk.talk.is_sending() && !shows(&seen, KEPT));
    assert_eq!(desk.talk.draft, "Until when?", "back in the field");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Until ten."));
    let said = ["> Hi", "Good evening.", "> Until when?", "Until ten."];
    assert_eq!(messages(&desk.talk), said);
}

#[test]
fn a_new_conversation_does_not_lose_the_kept_message() {
    let (root, port) = (TempDir::new(), free_port());
    let (_host, mut desk) = stopped(&root, port);
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "New conversation").at.center());
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "I cannot answer") && !shows(&seen, KEPT));
    assert_eq!(desk.talk.draft, "Until when?");
}

#[test]
fn a_missing_key_is_asked_for_at_its_provider() {
    let root = TempDir::new();
    let nobody = "http://127.0.0.1:9/v1".to_owned();
    let _host = Host::new(&root, Some(nobody), Catalog::default());
    let asked = Choice {
        route: "openai".to_owned(),
        model: "gpt-6.3-astra".to_owned(),
    };
    let mut desk = Desk::asking(&root, Some(asked));
    let seen = desk.until(|seen| shows(seen, "I have no key for OpenAI"));
    desk.press(find(&seen, "Add your key").at.center());
    desk.until(|seen| shows(seen, "Save key"));
    let change = desk
        .talk
        .models()
        .and_then(|models: &Models| models.change.as_ref());
    assert_eq!(change.unwrap().0, "openai");
}

#[cfg(unix)]
#[test]
fn a_folder_others_can_read_is_closed_at_one_press_and_not_before() {
    use std::fs::{Permissions, metadata, set_permissions};
    use std::os::unix::fs::PermissionsExt;
    // Every folder above this one lets other accounts pass.
    let name = format!("june-desk-open-{}", std::process::id());
    let root = TempDir(std::path::Path::new("/tmp").join(name));
    let vault = root.0.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    for folder in [&root.0, &vault] {
        set_permissions(folder, Permissions::from_mode(0o755)).unwrap();
    }
    let mode = || metadata(&vault).unwrap().permissions().mode() & 0o777;
    let model = provider(&["qwen3:8b"], vec![says(&["Good evening."])]);
    let _host = Host::new(&root, Some(model), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    assert!(shows(&seen, "Other accounts on this computer can read"));
    assert_eq!(mode(), 0o755, "only the person's press closes it");
    desk.press(find(&seen, "Close it to them").at.center());
    desk.until(|seen| !shows(seen, "Other accounts"));
    assert_eq!(mode(), 0o700);
}

#[cfg(unix)] // Elsewhere June does not know which year's file to look at.
#[test]
fn june_says_once_what_it_cannot_do_and_answers_all_the_same() {
    let root = TempDir::new();
    // A folder where this year's file belongs, so June cannot save a habit.
    let days = june_daemon::clock::local_ms()
        .unwrap()
        .div_euclid(86_400_000);
    let year = format!("vault/habits/{:04}.md", june_core::civil_date(days).0);
    std::fs::create_dir_all(root.0.join(year)).unwrap();
    let model = provider(&["qwen3:8b"], vec![says(&["Good evening."])]);
    let _host = Host::new(&root, Some(model), Catalog::shipped());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    assert!(shows(&seen, "I cannot save your habits") && shows(&seen, "Message June"));
    assert_ne!(desk.eye().state(), State::Error);
    ask(&mut desk, "Hi");
    let seen = desk.until(|seen| shows(seen, "Good evening."));
    assert!(!shows(&seen, "I cannot save your habits"));
}

#[test]
fn the_window_shows_what_june_saved_in_junes_own_words() {
    let root = TempDir::new();
    let walk = json!({"habit": "walk", "amount": 30, "unit": "minutes", "day": "2026-12-21"});
    let function = json!({"name": "save_habit", "arguments": walk.to_string()});
    let call = json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
        "function": function}]});
    let replies = vec![(vec![call], "tool_calls"), says(&["Well done."])];
    let model = provider(&["qwen3:8b"], replies);
    let _host = Host::new(&root, Some(model), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    ask(&mut desk, "I walked 30 minutes yesterday.");
    let seen = desk.until(|seen| shows(seen, "Well done."));
    assert!(
        shows(&seen, "saved 2026-12-21 walk: 30 minutes"),
        "{seen:?}"
    );
    let file = std::fs::read_to_string(root.0.join("vault/habits/2026.md")).unwrap();
    assert!(
        file.ends_with("\n- 2026-12-21 walk: 30 minutes\n"),
        "{file}"
    );
}

#[test]
fn the_window_says_so_when_june_only_claims_a_save() {
    let root = TempDir::new();
    let model = provider(
        &["qwen3:8b"],
        vec![
            says(&["I've saved your swim!"]),
            says(&["Shall I save it?"]),
        ],
    );
    let _host = Host::new(&root, Some(model), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    ask(&mut desk, "I swam.");
    let seen = desk.until(|seen| shows(seen, "Shall I save it?"));
    assert!(
        shows(&seen, "Nothing was saved with this answer."),
        "{seen:?}"
    );
}
