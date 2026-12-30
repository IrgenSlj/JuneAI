//! A change that waits, changed by the person in the window before they
//! approve it.

use eframe::egui::{Key, Modifiers};
use serde_json::{Value, json};

use crate::carry::press;
use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, Reply, Sent, TempDir, scripted};
use crate::window::Seen;

fn sends(arguments: &Value) -> Reply {
    let function = json!({"name": "mail.send", "arguments": arguments.to_string()});
    let call = json!({"index": 0, "id": "c1", "type": "function", "function": function});
    (vec![json!({ "tool_calls": [call] })], "tool_calls")
}

/// A window with a mail that waits.
fn waiting(root: &TempDir, sent: &Sent) -> (Host, Desk) {
    root.library("mail.send", "ask");
    let core = root.0.join("vault/skills/core/node.json");
    let text = std::fs::read_to_string(&core).unwrap();
    std::fs::write(&core, text.replace(r#"["read"]"#, r#"["read","send"]"#)).unwrap();
    let mail = json!({"to": "eva@example.com", "text": "See you at six", "copies": 1});
    let host = Host::new(
        root,
        Some(scripted(vec![sends(&mail)])),
        host::mail(sent.clone()),
    );
    let mut desk = Desk::new(root);
    desk.ready();
    desk.write("Tell Eva that I come at six.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| can_press(seen, "Change"));
    // The buttons take a press only once the card was there to be read.
    desk.rest();
    (host, desk)
}

fn can_press(seen: &[Seen], words: &str) -> bool {
    shows(seen, "HELD FOR YOU") && seen.iter().any(|seen| seen.words == words)
}

#[test]
fn the_words_changed_in_the_window_are_the_ones_sent() {
    let (root, sent) = (TempDir::new(), Sent::default());
    let (_host, mut desk) = waiting(&root, &sent);
    press(&mut desk, "Change");
    let seen = desk.until(|seen| can_press(seen, "Leave it as it was"));
    assert!(!seen.iter().any(|seen| seen.words == "Change"));
    // Each word and number stands in a field under its name.
    for words in ["copies", "text", "to", "eva@example.com", "See you at six"] {
        assert!(seen.iter().any(|seen| seen.words == words), "{words}");
    }
    let field = seen.iter().find(|seen| seen.words == "See you at six");
    desk.press(field.unwrap().at.center());
    desk.key(Key::End, Modifiers::NONE);
    desk.write(" thirty");
    let seen = desk.until(|seen| shows(seen, "See you at six thirty"));
    let card = seen.iter().find(|seen| seen.words == "Approve").unwrap();
    assert!(card.is_whole());
    press(&mut desk, "Approve");
    desk.until(|seen| shows(seen, "applied"));
    let mine = json!({"to": "eva@example.com", "text": "See you at six thirty", "copies": 1});
    assert_eq!(*sent.0.lock().unwrap(), [mine]);
    desk.until(|seen| !shows(seen, "HELD FOR YOU") && shows(seen, "you changed text"));
}

#[test]
fn a_change_left_as_it_was_or_wrong_sends_nothing_new() {
    let (root, sent) = (TempDir::new(), Sent::default());
    let (_host, mut desk) = waiting(&root, &sent);
    press(&mut desk, "Change");
    let seen = desk.until(|seen| can_press(seen, "Leave it as it was"));
    let copies = seen.iter().find(|seen| seen.words == "1").unwrap();
    desk.press(copies.at.center());
    desk.key(Key::End, Modifiers::NONE);
    desk.write("x");
    press(&mut desk, "Approve");
    // It says what is wrong, and the words stay to be mended.
    desk.until(|seen| shows(seen, "copies") && shows(seen, "integer"));
    assert!(sent.0.lock().unwrap().is_empty());
    press(&mut desk, "Leave it as it was");
    desk.until(|seen| can_press(seen, "Change"));
    press(&mut desk, "Approve");
    desk.until(|seen| shows(seen, "applied"));
    let theirs = json!({"to": "eva@example.com", "text": "See you at six", "copies": 1});
    assert_eq!(*sent.0.lock().unwrap(), [theirs]);
}
