//! A live conversation against a real daemon with a scripted model: what the
//! person does in the window, and what the window then shows.

use std::time::{Duration, Instant};

use june_daemon::catalog::Catalog;
use june_desk::link::daemon::{Daemon, serve};
use june_desk::link::http;
use june_desk::talk::{Choice, Phase, Talk};
use june_desk::turn::Act;
use june_protocol::{Cue, ItemStatus, OutboxId};
use june_screen::page::{Shows, blocks, is_running};
use june_screen::{Eye, State};
use serde_json::json;

use crate::link::host::{self, Host, Note, TempDir, calls, provider, says, scripted};

const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.jsonl");
const LIMIT: Duration = Duration::from_secs(10);

pub fn talk(root: &TempDir) -> Talk {
    let june = serve(&root.0.join("no such program"), &root.config());
    Talk::new(Daemon::new(root.config(), june), None, || ())
}

/// Takes news until `done`; fails with what the desk knows if it never is.
pub fn until(talk: &mut Talk, done: impl Fn(&Talk) -> bool) {
    let mut eye = Eye::new(1, false);
    let began = Instant::now();
    while !done(talk) {
        assert!(
            began.elapsed() < LIMIT,
            "{talk:?} {:?}",
            blocks(talk.conversation())
        );
        std::thread::sleep(Duration::from_millis(5));
        talk.step(&mut eye, true);
    }
}

pub fn is_ready(talk: &Talk) -> bool {
    matches!(talk.phase(), Phase::Ready(_))
}

pub fn is_idle(talk: &Talk) -> bool {
    !talk.is_sending() && talk.conversation().cue() == Some(&Cue::Idle)
}

pub fn say(talk: &mut Talk, words: &str) {
    talk.draft = words.to_owned();
    assert!(talk.can_send(), "{talk:?}");
    talk.send();
}

/// The conversation's messages, the person's with "> " before them.
pub fn messages(talk: &Talk) -> Vec<String> {
    let said = |shows: &Shows<'_>| match shows {
        Shows::You(text) => Some(format!("> {text}")),
        Shows::June { text, .. } => Some((*text).to_owned()),
        _ => None,
    };
    let blocks = blocks(talk.conversation());
    blocks
        .iter()
        .filter_map(|block| said(&block.shows))
        .collect()
}

pub fn held(talk: &Talk) -> Option<OutboxId> {
    let blocks = blocks(talk.conversation());
    blocks.iter().find_map(|block| match block.shows {
        Shows::Held { outbox, .. } => Some(outbox.clone()),
        _ => None,
    })
}

#[test]
fn a_message_is_answered_and_the_next_window_goes_on_with_it() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let replies = vec![
        calls("calendar.list"),
        says(&["Stand-up ", "at nine."]),
        says(&["Until ten."]),
    ];
    let _host = Host::new(&root, Some(scripted(replies)), host::calendar());
    let mut first = talk(&root);
    until(&mut first, is_ready);
    let Phase::Ready(model) = first.phase() else {
        unreachable!()
    };
    assert_eq!(model.choice.model, "qwen3:8b", "preferred to the first");
    assert!(!model.leaves_device && !model.provider.is_empty());
    assert!(!first.can_send(), "nothing is written");

    say(&mut first, " What is on today?\n");
    assert!(first.draft.is_empty(), "the words have left the field");
    let sent = first.sent().expect("and show as sent");
    assert_eq!((&sent.text[..], sent.waits), ("What is on today?", false));
    until(&mut first, is_idle);
    assert_eq!(first.sent(), None);
    let today = ["> What is on today?", "Stand-up at nine."];
    assert_eq!(messages(&first), today);
    drop(first);

    let mut second = talk(&root);
    until(&mut second, |talk| is_ready(talk) && is_idle(talk));
    assert_eq!(messages(&second), today);
    say(&mut second, "Until when?");
    until(&mut second, |talk| {
        messages(talk).len() == 4 && is_idle(talk)
    });
    assert_eq!(messages(&second)[2..], ["> Until when?", "Until ten."]);
}

#[test]
fn a_stop_ends_the_reply_where_it_is() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let long = scripted(vec![says(&["word "; 200]), says(&["Good."])]);
    let _host = Host::new(&root, Some(long), host::calendar());
    let mut talk = talk(&root);
    until(&mut talk, is_ready);
    say(&mut talk, "Count for me.");
    until(&mut talk, |talk| messages(talk).len() == 2);
    talk.stop();
    until(&mut talk, |talk| !is_running(talk.conversation()));
    let cut = |shows: &Shows<'_>| {
        matches!(shows, Shows::June { text, status: ItemStatus::Interrupted }
            if text.split(' ').count() < 200)
    };
    let shown = blocks(talk.conversation());
    assert!(shown.iter().any(|block| cut(&block.shows)), "{shown:?}");
    // The next message waits for the stopped task to let go.
    say(&mut talk, "Another thing.");
    until(&mut talk, |talk| messages(talk).len() == 4 && is_idle(talk));
}

/// A window where June counts, in `words` words of 30 ms each.
fn counting(root: &TempDir, words: usize) -> (Host, Talk) {
    root.skills("calendar.list");
    let model = scripted(vec![says(&["word "].repeat(words)), says(&["Good."])]);
    let host = Host::new(root, Some(model), host::calendar());
    let mut talk = talk(root);
    until(&mut talk, is_ready);
    say(&mut talk, "Count for me.");
    until(&mut talk, |talk| messages(talk).len() == 2);
    (host, talk)
}

/// How many tasks the conversation's journal holds, and how many ended well.
fn tasks(root: &TempDir) -> (usize, usize) {
    let journals = std::fs::read_dir(root.0.join("vault/journals")).unwrap();
    let journal = journals.map(|entry| entry.unwrap().path()).next().unwrap();
    let text = std::fs::read_to_string(journal).unwrap();
    let count = |words: &str| text.matches(words).count();
    (
        count(r#""type":"started""#),
        count(r#""outcome":{"type":"complete""#),
    )
}

#[test]
fn words_said_while_june_works_join_the_task_that_runs() {
    let root = TempDir::new();
    let (_host, mut talk) = counting(&root, 20);
    say(&mut talk, "Only to ten.");
    assert!(talk.sent().is_some_and(|sent| sent.waits));
    talk.draft = "And after".to_owned();
    assert!(!talk.can_send(), "one at a time");
    until(&mut talk, |talk| messages(talk).len() == 4 && is_idle(talk));
    let said = messages(&talk);
    assert_eq!(said[2..], ["> Only to ten.", "Good."]);
    assert_eq!((talk.sent(), &talk.draft[..]), (None, "And after"));
    assert_eq!(tasks(&root), (1, 1));
}

#[test]
fn a_request_made_while_the_receipts_show_joins_them() {
    let root = TempDir::new();
    let (_host, mut talk) = counting(&root, 20);
    say(&mut talk, "Only to ten.");
    talk.open_receipts();
    let sum = |talk: &Talk| match &talk.receipts()?.read {
        Some(Ok(record)) => Some(record.sum.clone()),
        _ => None,
    };
    until(&mut talk, |talk| sum(talk).is_some());
    let one = "The one request stayed on this computer";
    assert_eq!(sum(&talk).as_deref(), Some(one));
    let both = "All 2 requests stayed on this computer";
    until(&mut talk, |talk| sum(talk).as_deref() == Some(both));
}

#[test]
fn a_stop_gives_back_the_words_june_has_not_read() {
    let root = TempDir::new();
    let (_host, mut talk) = counting(&root, 200);
    say(&mut talk, "Only to ten.");
    talk.draft = "And after".to_owned();
    std::thread::sleep(Duration::from_millis(100));
    talk.stop();
    until(&mut talk, |talk| talk.sent().is_none());
    assert_eq!(talk.draft, "Only to ten.\nAnd after");
    let note = talk.note().unwrap();
    assert!(note.contains("before it read"), "{note}");
    until(&mut talk, |talk| !is_running(talk.conversation()));
    assert_eq!(messages(&talk).len(), 2);
}

#[test]
fn words_sent_as_the_task_ends_begin_the_next_one() {
    let root = TempDir::new();
    let (_host, mut talk) = counting(&root, 8);
    // June is done, and the window has not heard of it yet.
    let began = Instant::now();
    while tasks(&root).1 == 0 {
        assert!(began.elapsed() < LIMIT, "{talk:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(is_running(talk.conversation()));
    say(&mut talk, "Thanks.");
    until(&mut talk, |talk| messages(talk).len() == 4 && is_idle(talk));
    assert_eq!(messages(&talk)[2..], ["> Thanks.", "Good."]);
    assert_eq!(tasks(&root), (2, 2));
}

#[test]
fn a_held_change_waits_for_the_word_and_says_what_came_of_it() {
    for (approved, revision, words) in [
        (true, 1, "applied"),
        (false, 0, "declined: nothing was changed"),
    ] {
        let root = TempDir::new();
        root.skills("notes.add");
        let note = Note::default();
        let model = scripted(vec![calls("notes.add")]);
        let _host = Host::new(&root, Some(model), host::notes(note.clone()));
        let mut talk = talk(&root);
        until(&mut talk, is_ready);
        say(&mut talk, "Add milk.");
        until(&mut talk, |talk| held(talk).is_some());
        let outbox = held(&talk).unwrap();
        assert_eq!(note.revision(), 0);

        talk.decide(&outbox, approved);
        // A second press before the answer does nothing.
        talk.decide(&outbox, !approved);
        assert!(talk.deciding().contains(&outbox));
        until(&mut talk, |talk| talk.deciding().is_empty());
        assert_eq!(talk.note().as_deref(), Some(words));
        until(&mut talk, |talk| held(talk).is_none());
        assert_eq!(note.revision(), revision);
        std::thread::sleep(Duration::from_millis(50));
        talk.step(&mut Eye::new(1, false), true);
        assert_eq!(talk.note().as_deref(), Some(words), "one answer was sent");
    }
}

#[test]
fn a_refused_message_is_kept_with_the_reason_and_sent_after_the_repair() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Hello."])]);
    let host = Host::new(&root, Some(model), host::calendar());
    let june = serve(&root.0.join("no such program"), &root.config());
    let asked = Choice {
        route: "anthropic".to_owned(),
        model: "no-such-model".to_owned(),
    };
    let mut talk = Talk::new(Daemon::new(root.config(), june), Some(asked), || ());
    until(&mut talk, |talk| matches!(talk.phase(), Phase::Waits(..)));
    let Phase::Waits(model, why) = talk.phase() else {
        unreachable!()
    };
    assert!(model.leaves_device && why.contains("no key"), "{why}");

    // A core that breaks after June has looked refuses the message; another
    // skill would stop only itself.
    let core = root.0.join("vault/skills/core/node.json");
    let whole = std::fs::read(&core).unwrap();
    let mut talk = self::talk(&root);
    until(&mut talk, is_ready);
    std::fs::write(&core, "{").unwrap();
    say(&mut talk, "Hello.");
    until(&mut talk, |talk| matches!(talk.phase(), Phase::Stuck(_)));
    let words = talk.turn().unwrap().words;
    assert!(words.contains("I cannot read my skills"), "{words}");
    assert!(!talk.is_sending() && talk.draft.is_empty());
    assert_eq!(talk.kept(), Some("Hello."));
    assert!(messages(&talk).is_empty());

    // It goes by itself, into the conversation it made before.
    std::fs::write(&core, whole).unwrap();
    talk.draft.push_str("And one more thing");
    talk.act(Act::LookAgain);
    talk.act(Act::LookAgain);
    until(&mut talk, |talk| messages(talk).len() == 2 && is_idle(talk));
    assert_eq!(messages(&talk), ["> Hello.", "Hello."]);
    assert_eq!(talk.draft, "And one more thing", "written meanwhile");
    assert_eq!((talk.kept(), talk.note()), (None, None));
    let threads = http::call(&host.endpoint, "/api/threads", None).unwrap();
    assert_eq!(threads.as_array().map(Vec::len), Some(1));
}

#[test]
fn a_message_sent_before_the_link_found_nothing_is_shown() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Hello."])]);
    let host = Host::new(&root, Some(model), host::calendar());
    let made = http::call(&host.endpoint, "/api/threads", Some(&json!({}))).unwrap();
    let journal = root.journal(made["id"].as_str().unwrap());

    let mut talk = talk(&root);
    // The window hears of the conversation and its model at once, so the
    // message leaves while the link still looks for a journal.
    std::thread::sleep(Duration::from_millis(200));
    until(&mut talk, is_ready);
    say(&mut talk, "Hello.");
    let began = Instant::now();
    while !std::fs::read_to_string(&journal).is_ok_and(|text| text.contains("complete")) {
        assert!(began.elapsed() < LIMIT, "{talk:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    until(&mut talk, |talk| messages(talk).len() == 2 && is_idle(talk));
}

#[test]
fn a_check_that_passed_before_the_window_opened_is_not_shown_as_news() {
    let root = TempDir::new();
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let made = http::call(&host.endpoint, "/api/threads", Some(&json!({}))).unwrap();
    let journal = root.journal(made["id"].as_str().unwrap());
    let passed = V1.find(r#""passed":true"#).unwrap();
    let end = passed + V1[passed..].find('\n').unwrap();
    std::fs::write(journal, &V1[..=end]).unwrap();

    let mut talk = talk(&root);
    let mut eye = Eye::new(1, false);
    let began = Instant::now();
    let mut after = 0;
    while after < 20 {
        assert!(began.elapsed() < LIMIT, "{talk:?}");
        std::thread::sleep(Duration::from_millis(5));
        talk.step(&mut eye, true);
        assert_ne!(eye.state(), State::Confident);
        after += usize::from(!talk.conversation().items().is_empty());
    }
}

#[test]
fn a_first_start_asks_for_the_folder_before_it_makes_one() {
    let root = TempDir::new();
    let _host = Host::closed(&root, Some(scripted(vec![])), Catalog::default());
    let mut talk = talk(&root);
    until(&mut talk, |talk| {
        matches!(talk.phase(), Phase::NeedsFolder(_))
    });
    let Phase::NeedsFolder(folder) = talk.phase().clone() else {
        unreachable!()
    };
    assert!(folder.starts_with(root.0.to_str().unwrap()));
    assert!(!std::path::Path::new(&folder).exists());
    talk.use_folder(&folder);
    until(&mut talk, is_ready);
    assert!(std::path::Path::new(&folder).is_dir());
}

#[test]
fn a_missing_model_is_asked_for_and_a_daemon_that_does_not_start_is_said() {
    let root = TempDir::new();
    let mut alone = talk(&root);
    until(&mut alone, |talk| matches!(talk.phase(), Phase::Stuck(_)));
    let Phase::Stuck(why) = alone.phase() else {
        unreachable!()
    };
    assert!(why.starts_with("could not start June"), "{why}");

    // Port 9 answers nobody.
    let nobody = "http://127.0.0.1:9/v1".to_owned();
    let host = Host::new(&root, Some(nobody), Catalog::default());
    alone.open();
    let needs = |talk: &Talk| *talk.phase() == Phase::NeedsModel;
    until(&mut alone, needs);
    let threads = http::call(&host.endpoint, "/api/threads", None).unwrap();
    assert_eq!(threads, json!([]), "looking makes no conversation");

    let root = TempDir::new();
    let _host = Host::new(&root, Some(provider(&[], vec![])), Catalog::default());
    until(&mut talk(&root), needs);
}
