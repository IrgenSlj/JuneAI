//! What a routine ended with, on a desk that is open: it comes once June may
//! speak, is read in place of the conversation, and leads back to it.

use eframe::egui::{Event, Key, Modifiers};
use june_core::{IdKind, format_id};
use june_daemon::catalog::Catalog;
use june_daemon::clock;
use june_desk::link::http;
use june_desk::talk::Talk;
use june_screen::page;
use serde_json::{Value, json};

use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, Note, TempDir, calls, says, scripted};
use crate::talk::{held, is_idle, is_ready, messages, say, talk, until};
use crate::window::find;

/// The titles of the news on the desk.
fn titles(talk: &Talk) -> Vec<&str> {
    talk.news().map(|news| &news.title[..]).collect()
}

/// What the daemon lists: how many, and how many of them June has told.
fn listed(host: &Host) -> (usize, usize) {
    let news = http::call(&host.endpoint, "/api/news", None).unwrap();
    let news = news.as_array().unwrap();
    let told = |item: &&Value| item["told"] == true;
    (news.len(), news.iter().filter(told).count())
}

fn open(talk: &mut Talk, title: &str) {
    let mut news = talk.news();
    let thread = news
        .find(|news| news.title == title)
        .unwrap()
        .thread
        .clone();
    drop(news);
    talk.open_news(&thread);
}

#[test]
fn news_comes_to_an_open_desk_is_read_there_and_leads_back() {
    let root = TempDir::new();
    root.library("calendar.list", "outbox");
    root.brief("calendar.list");
    let replies = ["Good evening.", "Stand-up at nine.", "Two notes."];
    let model = scripted(replies.map(|words| says(&[words])).into());
    let host = Host::new(&root, Some(model), host::routines(host::calendar(), 9));
    let mut talk = talk(&root);
    until(&mut talk, is_ready);
    say(&mut talk, "Hello");
    until(&mut talk, is_idle);
    let hello = ["> Hello", "Good evening."];

    host.catalog.changed("calendar", clock::now_ms());
    until(&mut talk, |talk| titles(talk) == ["Morning brief"]);
    host.catalog.changed("mail", clock::now_ms());
    until(&mut talk, |talk| {
        titles(talk) == ["Evening notes", "Morning brief"]
    });
    assert_eq!(
        messages(&talk),
        hello,
        "nothing moves until the person asks"
    );
    assert!(!talk.has_left());

    // Each is seen once it is read, and the way back passes both.
    open(&mut talk, "Morning brief");
    assert_eq!(titles(&talk), ["Evening notes"]);
    until(&mut talk, |talk| messages(talk) == ["Stand-up at nine."]);
    until(&mut talk, |_| listed(&host) == (1, 1));
    open(&mut talk, "Evening notes");
    until(&mut talk, |talk| messages(talk) == ["Two notes."]);
    until(&mut talk, |_| listed(&host) == (0, 0));
    talk.go_back();
    until(&mut talk, |talk| messages(talk) == ["Stand-up at nine."]);
    talk.go_back();
    until(&mut talk, |talk| messages(talk) == hello);
    assert!(!talk.has_left() && titles(&talk).is_empty());
}

#[test]
fn news_june_may_not_tell_yet_shows_on_no_desk() {
    let root = TempDir::new();
    root.library("calendar.list", "outbox");
    root.brief("calendar.list");
    let replies = ["Good evening.", "Stand-up at nine."];
    let model = scripted(replies.map(|words| says(&[words])).into());
    let host = Host::new(&root, Some(model), host::routines(host::calendar(), 0));
    let mut first = talk(&root);
    until(&mut first, is_ready);
    say(&mut first, "Hello");
    until(&mut first, is_idle);
    host.catalog.changed("calendar", clock::now_ms());
    until(&mut first, |_| listed(&host) == (1, 0));

    // The next window goes on with the person's own conversation, though
    // the routine's is newer.
    let mut second = talk(&root);
    until(&mut second, |talk| is_ready(talk) && is_idle(talk));
    assert_eq!(messages(&second), ["> Hello", "Good evening."]);
    assert!(titles(&first).is_empty() && titles(&second).is_empty());
}

#[test]
fn news_that_waits_for_the_person_stays_until_they_decide() {
    let root = TempDir::new();
    root.library("notes.add", "outbox");
    root.brief("notes.add");
    let model = scripted(vec![
        says(&["Good evening."]),
        calls("notes.add"),
        says(&["Milk is on the list."]),
    ]);
    let note = Note::default();
    let catalog = host::routines(host::notes(note.clone()), 9);
    let host = Host::new(&root, Some(model), catalog);
    let mut talk = talk(&root);
    until(&mut talk, is_ready);
    say(&mut talk, "Hello");
    until(&mut talk, is_idle);
    host.catalog.changed("mail", clock::now_ms());
    until(&mut talk, |talk| titles(talk) == ["Evening notes"]);

    open(&mut talk, "Evening notes");
    until(&mut talk, |talk| held(talk).is_some());
    assert!(talk.can_begin(), "the news brings them back to it");
    talk.go_back();
    until(&mut talk, |talk| messages(talk).len() == 2);
    assert_eq!(titles(&talk), ["Evening notes"]);
    assert_eq!(listed(&host), (1, 1));

    open(&mut talk, "Evening notes");
    until(&mut talk, |talk| held(talk).is_some());
    let change = held(&talk).unwrap();
    talk.decide(&change, true);
    assert!(!talk.can_turn(), "the answer is on its way");
    until(&mut talk, |_| listed(&host) == (0, 0));
    assert_eq!(note.revision(), 1);
}

#[test]
fn a_routine_that_failed_says_so_and_is_seen() {
    let root = TempDir::new();
    root.library("calendar.list", "outbox");
    root.brief("calendar.list");
    let node = root.0.join("vault/skills/brief/node.json");
    std::fs::write(
        node,
        r#"{"schema": 1, "kind": "task", "parents": ["core"]}"#,
    )
    .unwrap();
    let catalog = host::routines(host::calendar(), 9);
    let host = Host::new(&root, Some(scripted(Vec::new())), catalog);
    let mut talk = talk(&root);
    until(&mut talk, is_ready);
    host.catalog.changed("mail", clock::now_ms());
    until(&mut talk, |talk| titles(talk) == ["Evening notes"]);
    open(&mut talk, "Evening notes");
    until(&mut talk, |_| listed(&host) == (0, 0));
    let why = page::doing(talk.conversation()).unwrap();
    assert_eq!(why, "There was nothing to ask the model");
}

#[test]
fn a_skipped_routine_says_why_and_runs_or_is_left_with_a_press() {
    let root = TempDir::new();
    root.library("calendar.list", "outbox");
    root.brief("calendar.list");
    let model = scripted(vec![says(&["Two notes."])]);
    let folder = root.0.join("vault/news");
    std::fs::create_dir_all(&folder).unwrap();
    for (at, routine, title) in [
        (1, "calendar", "Morning brief"),
        (2, "mail", "Evening notes"),
    ] {
        let id = format_id(IdKind::Thread, clock::now_ms() + at, 7);
        let why = "the computer was too hot";
        let skipped = json!({ "skipped": routine, "title": title, "why": why, "told": true });
        std::fs::write(folder.join(id), skipped.to_string()).unwrap();
    }
    let host = Host::new(&root, Some(model), host::routines(host::calendar(), 9));
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "I skipped “Evening notes”"));
    let words = find(&seen, "the computer was too hot.").at;
    let (run, leave) = (find(&seen, "Run now").at, find(&seen, "Leave it").at);
    assert!(words.max.x < leave.min.x && leave.max.x < run.min.x);
    find(&seen, "and 1 more");

    desk.press(run.center());
    let seen = desk.until(|seen| shows(seen, "Two notes.") && shows(seen, "Morning brief"));
    assert!(!shows(&seen, "Evening notes") && !shows(&seen, "more"));
    desk.press(find(&seen, "Leave it").at.center());
    desk.until(|seen| !shows(seen, "Morning brief"));
    desk.until(|_| listed(&host) == (0, 0));
}

#[test]
fn a_fact_june_heard_shows_in_their_words_and_is_kept_or_forgotten_with_a_press() {
    let root = TempDir::new();
    let vault = root.0.join("vault");
    let id = format_id(IdKind::Thread, clock::now_ms(), 7);
    let item = |words: &str, file: &str, waits: bool| {
        let line = format!("- A fact. “{words}” (2026-12-24, {id})");
        json!({ "fact": "A fact.", "words": words, "file": file, "line": line, "waits": waits })
    };
    let sister = item("My sister Eva is a vet", "me/people.md", true);
    let chess = item("I play chess", "me/interests.md", false);
    for folder in ["heard", "me"] {
        std::fs::create_dir_all(vault.join(folder)).unwrap();
    }
    let filed = format!("{}\n", chess["line"].as_str().unwrap());
    std::fs::write(vault.join("me/interests.md"), filed).unwrap();
    std::fs::write(
        vault.join("heard").join(&id),
        json!([sister, chess]).to_string(),
    )
    .unwrap();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "May I remember “My sister Eva is a vet”?"));
    assert!(find(&seen, "Forget").at.max.x < find(&seen, "Keep").at.min.x);
    find(&seen, "and 1 more");
    desk.press(find(&seen, "Keep").at.center());
    let seen = desk.until(|seen| shows(seen, "I noted “I play chess”."));
    find(&seen, "Good");
    desk.press(find(&seen, "Forget").at.center());
    let held = |file: &str| std::fs::read_to_string(vault.join(file)).unwrap_or_default();
    desk.until(|seen| !shows(seen, "chess") && !held("me/interests.md").contains("chess"));
    desk.until(|_| held("me/people.md").contains("My sister Eva is a vet"));
}

#[test]
fn a_fact_june_got_wrong_is_fixed_on_its_card() {
    let root = TempDir::new();
    let vault = root.0.join("vault");
    let id = format_id(IdKind::Thread, clock::now_ms(), 7);
    let line = format!("- Their sister is a vet. “My sister is a vet” (2026-12-24, {id})");
    let fact = json!({ "fact": "Their sister is a vet.", "words": "My sister is a vet",
        "file": "me/people.md", "line": line, "waits": true });
    std::fs::create_dir_all(vault.join("heard")).unwrap();
    std::fs::write(vault.join("heard").join(&id), json!([fact]).to_string()).unwrap();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let card = "May I remember “My sister is a vet”?";
    let seen = desk.until(|seen| shows(seen, card));
    desk.press(find(&seen, "Fix").at.center());
    // The field holds what June noted, and Back changes nothing.
    let seen = desk.until(|seen| shows(seen, "Their sister is a vet."));
    assert!(!shows(&seen, "Keep") && !shows(&seen, card));
    desk.press(find(&seen, "Back").at.center());
    let seen = desk.until(|seen| shows(seen, card));
    desk.press(find(&seen, "Fix").at.center());
    desk.until(|seen| shows(seen, "Their sister is a vet."));
    desk.names(&["What June noted", "Message June"]);
    desk.key(Key::End, Modifiers::NONE);
    desk.write(" Her name is Eva.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| !shows(seen, "sister"));
    let held = || std::fs::read_to_string(vault.join("me/people.md")).unwrap_or_default();
    let new = "Their sister is a vet. Her name is Eva.";
    desk.until(|_| held().contains(&format!("- {new} “{new}” (2026-12-24, {id})")));
    // The message field has the keys again, and nothing was written there.
    desk.write("Hi");
    assert_eq!(desk.talk.draft, "Hi");
}

/// A vault in which June asks `open`.
fn asking(root: &TempDir, open: Value) -> std::path::PathBuf {
    let vault = root.0.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let asked = json!({ "version": 1, "day": 1, "open": open });
    std::fs::write(vault.join("asked.json"), asked.to_string()).unwrap();
    vault.join("asked.json")
}

#[test]
fn june_says_hello_and_an_answer_is_a_message_they_write_on() {
    let root = TempDir::new();
    let held = asking(&root, json!({ "hello": true }));
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Hello, I am June. What shall I call you"));
    find(&seen, "Not now");
    desk.press(find(&seen, "Answer").at.center());
    desk.until(|seen| shows(seen, "My name is") && !shows(seen, "Hello, I am June."));
    desk.frame(vec![Event::Text("Ada".to_owned())]);
    assert_eq!(
        desk.talk.draft, "My name is Ada",
        "the caret stands after it"
    );
    desk.until(|_| std::fs::read_to_string(&held).unwrap().contains("null"));
}

#[test]
fn a_question_can_be_left_and_never_writes_over_their_words() {
    let root = TempDir::new();
    let title = "You said “I play chess”. When do you do that most?";
    let held = asking(
        &root,
        json!({ "question": title, "begin": "I play chess mostly ", "from": "x" }),
    );
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.until(|seen| shows(seen, title));
    desk.talk.draft = "Which day is it?".to_owned();
    let seen = desk.frame(vec![]);
    desk.press(find(&seen, "Answer").at.center());
    assert_eq!(desk.talk.draft, "Which day is it?");
    let seen = desk.until(|seen| shows(seen, title));
    desk.press(find(&seen, "Not now").at.center());
    desk.until(|seen| !shows(seen, title));
    desk.until(|_| !std::fs::read_to_string(&held).unwrap().contains("chess"));
}
