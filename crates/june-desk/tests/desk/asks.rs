//! June says what it lacks in the conversation, and answers the message it
//! could not answer once the person has repaired it.

use std::net::TcpListener;

use eframe::egui::{Event, Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_desk::talk::{Choice, Models, Phase};
use june_screen::State;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, provider_at, says};
use crate::talk::{is_idle, messages};
use crate::window::find;

const KEPT: &str = "Your message waits here";

fn free_port() -> u16 {
    let free = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    free.local_addr().unwrap().port()
}

/// A window whose model has answered "Hi" and stops at the next message.
fn stopped(root: &TempDir, port: u16) -> (Host, Desk) {
    provider_at(port, &["qwen3:8b"], vec![says(&["Good evening."])]);
    let model = format!("http://127.0.0.1:{port}/v1");
    let host = Host::new(root, Some(model), Catalog::default());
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
