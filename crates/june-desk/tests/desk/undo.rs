//! One press takes back what June saved, and nothing else in the file.

use eframe::egui::{Key, Modifiers};
use june_daemon::catalog::Catalog;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, Reply, TempDir, says, scripted};
use crate::talk::is_idle;
use crate::window::find;

fn saves(minutes: u32) -> Reply {
    let walk = json!({"habit": "walk", "amount": minutes, "unit": "minutes", "day": "2026-01-05"});
    let function = json!({"name": "save_habit", "arguments": walk.to_string()});
    let call = json!({"index": 0, "id": "c1", "type": "function", "function": function});
    (vec![json!({ "tool_calls": [call] })], "tool_calls")
}

fn say(desk: &mut Desk, words: &str, until: &'static str) {
    desk.write(words);
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, until));
    while !is_idle(&desk.talk) {
        desk.frame(Vec::new());
    }
}

#[test]
fn one_press_takes_back_the_line_beside_it_and_no_other() {
    let root = TempDir::new();
    let script = vec![saves(30), says(&["One."]), saves(45), says(&["Two."])];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "I walked 30 minutes.", "One.");
    say(&mut desk, "I walked 45 minutes.", "Two.");
    let file = root.0.join("vault/habits/2026.md");
    let both = std::fs::read_to_string(&file).unwrap();
    assert!(both.ends_with("- 2026-01-05 walk: 30 minutes\n- 2026-01-05 walk: 45 minutes\n"));

    let seen = desk.frame(Vec::new());
    let undos = || seen.iter().filter(|seen| seen.words == "Undo");
    assert_eq!(undos().count(), 2);
    let said = seen.iter().filter(|seen| seen.words.ends_with("· done"));
    for (undo, said) in undos().zip(said) {
        assert!(said.at.max.x < undo.at.min.x && said.at.min.y == undo.at.min.y);
    }
    let first = undos()
        .map(|undo| undo.at)
        .min_by(|a, b| a.min.y.total_cmp(&b.min.y));
    desk.press(first.unwrap().center());
    let seen = desk.until(|seen| shows(seen, "taken back"));
    let left = std::fs::read_to_string(&file).unwrap();
    assert_eq!(left, both.replace("- 2026-01-05 walk: 30 minutes\n", ""));

    // The person has corrected the other one, so June leaves it.
    let mine = left.replace("45 minutes", "50 minutes");
    std::fs::write(&file, &mine).unwrap();
    desk.press(find(&seen, "Undo").at.center());
    let seen = desk.until(|seen| shows(seen, "changed since"));
    assert!(shows(&seen, "I changed nothing") && !shows(&seen, "Undo"));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), mine);
}
