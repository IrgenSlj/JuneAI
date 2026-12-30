//! June in one file, all in the window: made in one June, looked into and
//! opened in another, and taken back.

use june_daemon::carry::{Part, make};
use june_daemon::catalog::Catalog;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, provider};
use crate::setup::mark;
use crate::window::{Seen, find};

/// A June with a model, and her window over it.
fn june(root: &TempDir) -> (Host, Desk) {
    let model = provider(&["qwen3:8b"], vec![]);
    let host = Host::new(root, Some(model), Catalog::default());
    let mut desk = Desk::new(root);
    desk.talk.downloads = root.0.join("downloads");
    std::fs::create_dir_all(&desk.talk.downloads).unwrap();
    (host, desk)
}

fn put(root: &TempDir, path: &str, text: &str) {
    let file = root.0.join("vault").join(path);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(file, text).unwrap();
}

fn tea(root: &TempDir, place: &str) {
    let text = "---\nname: tea\ndescription: Making tea.\n---\n\nThree minutes.\n";
    put(root, &format!("{place}/tea/SKILL.md"), text);
    let node = r#"{"schema": 1, "kind": "task", "parents": ["core"]}"#;
    put(root, &format!("{place}/tea/node.json"), node);
}

/// Presses the button `word` once it shows, scrolling to it as a person
/// would, and gives what is seen next.
pub fn press(desk: &mut Desk, word: &str) -> Vec<Seen> {
    let is_it = |seen: &Seen| seen.words == word;
    let mut seen = desk.until(|seen| seen.iter().any(is_it));
    for _ in 0..20 {
        let button = seen.iter().find(|seen| is_it(seen)).unwrap();
        if button.is_whole() {
            desk.press(button.at.center());
            return desk.frame(Vec::new());
        }
        desk.scroll(-60.0);
        seen = desk.frame(Vec::new());
    }
    panic!("{word:?} cannot be reached: {seen:#?}");
}

fn open_drawer(desk: &mut Desk) {
    let seen = desk.ready();
    desk.press(find(&seen, "Settings").at.center());
    press(desk, "Skills and the June file");
    desk.until(|seen| shows(seen, "Make the file"));
}

#[test]
fn june_moves_to_another_computer_without_a_terminal() {
    let (one, two) = (TempDir::new(), TempDir::new());
    tea(&one, "skills");
    let (_one, mut from) = june(&one);
    open_drawer(&mut from);
    from.until(|seen| shows(seen, "Skills: tea."));
    press(&mut from, "Make the file");
    from.until(|seen| shows(seen, "Made ") && shows(seen, "June.june"));
    let file = one.0.join("downloads/June.june");
    let made = std::fs::read(&file).unwrap();
    // A second one is written beside it, never over it.
    press(&mut from, "Make the file");
    from.until(|seen| shows(seen, "June 2.june"));
    assert_eq!(std::fs::read(&file).unwrap(), made);

    // In the other window it is dropped, and nothing happens before a press.
    let (_two, mut to) = june(&two);
    to.ready();
    let seen = to.frame_dropping(Vec::new(), &[one.0.join("notes.txt")]);
    drop(seen);
    to.until(|seen| shows(seen, "June opens .june files"));
    to.frame_dropping(Vec::new(), std::slice::from_ref(&file));
    to.until(|seen| shows(seen, "In June.june"));
    let off = two.0.join("vault/skills-off/tea");
    assert!(!off.exists());
    press(&mut to, "Read tea");
    to.until(|seen| shows(seen, "Three minutes."));
    press(&mut to, "Open it");
    to.until(|seen| shows(seen, "Arrived, switched off: tea."));
    assert!(off.join("SKILL.md").is_file());

    // One press takes it back.
    press(&mut to, "Undo");
    let seen = to.until(|seen| shows(seen, "Taken back."));
    assert!(!off.exists() && !seen.iter().any(|seen| seen.words == "Undo"));
}

#[test]
fn a_skill_is_switched_on_where_its_text_shows() {
    let root = TempDir::new();
    tea(&root, "skills-off");
    let (_host, mut desk) = june(&root);
    open_drawer(&mut desk);
    let seen = desk.until(|seen| shows(seen, "tea · off"));
    assert!(!shows(&seen, "Switch on"), "it was not read yet");
    press(&mut desk, "Read it");
    let seen = desk.until(|seen| shows(seen, "Three minutes."));
    assert!(shows(&seen, "Switch on"));
    press(&mut desk, "Switch on");
    desk.until(|seen| shows(seen, "tea · on"));
    assert!(root.0.join("vault/skills/tea/SKILL.md").is_file());
    press(&mut desk, "Switch off");
    desk.until(|seen| shows(seen, "tea · off"));
    assert!(root.0.join("vault/skills-off/tea/SKILL.md").is_file());
}

#[test]
fn a_file_is_found_in_the_downloads_and_a_damaged_one_changes_nothing() {
    let root = TempDir::new();
    let (_host, mut desk) = june(&root);
    open_drawer(&mut desk);
    press(&mut desk, "Look in downloads");
    desk.until(|seen| shows(seen, "There is no .june file"));
    std::fs::write(desk.talk.downloads.join("torn.june"), "PK").unwrap();
    std::fs::write(desk.talk.downloads.join("other.txt"), "x").unwrap();
    desk.talk.close_drawer();
    open_drawer(&mut desk);
    press(&mut desk, "Look in downloads");
    let seen = desk.until(|seen| shows(seen, "torn.june"));
    assert!(!shows(&seen, "other.txt"));
    press(&mut desk, "torn.june");
    desk.until(|seen| shows(seen, "Nothing was changed"));
}

#[test]
fn the_model_in_a_file_answers_at_once_and_an_undo_brings_the_other_back() {
    let root = TempDir::new();
    let model = provider(&["qwen3:8b", "a-model"], vec![]);
    let _host = Host::new(&root, Some(model), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    let last = json!({ "lastChoice": { "route": "ollama", "model": "a-model" } });
    let made = make(&root.0.join("vault"), &last, &root.0, &Part::PLAIN).unwrap();
    let file = root.0.join("theirs.JUNE");
    std::fs::write(&file, made.shut(None).unwrap()).unwrap();

    desk.frame_dropping(Vec::new(), std::slice::from_ref(&file));
    desk.until(|seen| shows(seen, "the model a-model through ollama"));
    press(&mut desk, "Open it");
    let seen = desk.until(|seen| mark(seen).ends_with("a-model"));
    assert!(shows(&seen, "The settings are in."));
    press(&mut desk, "Undo");
    desk.until(|seen| mark(seen).ends_with("qwen3:8b"));
}
