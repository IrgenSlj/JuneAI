//! The look behind the cover, over a real daemon: the steps in order, a
//! refusal with its rule, and what left the computer.

use eframe::egui::{Key, Modifiers, Pos2, Rect};
use june_core::ReceiptDraft;
use june_daemon::receipts;
use june_desk::talk::Drawer;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, TempDir, calls, says, scripted};
use crate::window::{Seen, find};

/// The tile at three sizes of the window, the last one narrower than a
/// step's name beside its words.
const SIZES: [(f32, f32); 3] = [(1430.0, 880.0), (890.0, 580.0), (360.0, 560.0)];

fn say(desk: &mut Desk, words: &str, reply: &str) {
    desk.write(words);
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, reply) && shows(seen, "New conv"));
}

fn take_off(desk: &mut Desk) -> Vec<Seen> {
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "Receipts").at.center());
    let seen = desk.until(|seen| shows(seen, "Look behind the cover"));
    desk.press(find(&seen, "Look behind the cover").at.center());
    desk.until(|seen| shows(seen, "OUTSIDE") && !shows(seen, "Reading"))
}

#[test]
fn the_plate_shows_the_steps_the_choice_and_what_left() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let replies = vec![
        calls("calendar.list"),
        says(&["Lunch at one."]),
        calls("notes.delete"),
        says(&["I cannot delete it."]),
    ];
    let _host = Host::new(&root, Some(scripted(replies)), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "What is on?", "Lunch at one.");
    say(&mut desk, "Delete the note.", "I cannot delete it.");

    let seen = take_off(&mut desk);
    assert!(shows(&seen, "Message 2 of 2") && shows(&seen, "Delete the note."));
    let rule = "only a tool that June offers can run";
    let order = [
        "RUN",
        "Rules loaded",
        "Model asked",
        "Tool called",
        "Refused",
        "Answer",
        "CHOICE",
        "Offered",
        "Picked",
        "OUTSIDE",
        "All 4 requests stayed on this computer",
    ];
    let tops = order.map(|words| find(&seen, words).at.min.y);
    assert!(tops.is_sorted(), "{tops:?}");
    assert!(shows(&seen, &format!("notes.delete · {rule}")), "the step");
    assert!(shows(&seen, &format!("notes.delete: {rule}")), "the choice");
    let offered = seen
        .iter()
        .filter(|seen| seen.words.contains("calendar.list"));
    assert_eq!(offered.count(), 1, "offered, and not picked this time");

    // The request before it, and back.
    assert!(!shows(&seen, "Later"));
    desk.press(find(&seen, "Earlier").at.center());
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "Message 1 of 2") && shows(&seen, "What is on?"));
    let nothing = seen.iter().any(|seen| seen.words == "nothing");
    assert!(nothing && !shows(&seen, rule) && !shows(&seen, "Earlier"));
    desk.press(find(&seen, "Later").at.center());
    assert!(shows(&desk.frame(Vec::new()), "Message 2 of 2"));

    for (width, height) in SIZES {
        desk.tile = Rect::from_min_max(Pos2::new(6.0, 5.0), Pos2::new(width, height));
        let seen = desk.frame(Vec::new());
        for words in order {
            let at = find(&seen, words).at;
            assert!(
                at.min.x >= 6.0 && at.max.x <= width,
                "{words} at {width}: {at:?}"
            );
        }
        assert!(shows(&seen, "Close cover"));
    }

    desk.key(Key::Escape, Modifiers::NONE);
    let seen = desk.frame(Vec::new());
    assert!(desk.talk.drawer().is_none() && shows(&seen, "I cannot delete it."));
}

#[test]
fn a_request_that_left_shows_where_it_went_and_its_receipt() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Hello."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "Hi", "Hello.");
    let thread = desk.talk.conversation().items()[0].thread.0.clone();
    let meta =
        json!({"host": "api.example.org", "leavesDevice": true, "model": "m1", "bytes": 5_300});
    let draft = ReceiptDraft {
        kind: "send".to_owned(),
        actor: "june".to_owned(),
        targets: vec![thread],
        payload: json!({}),
        meta: meta.as_object().cloned(),
    };
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let vault = root.0.join("vault");
    let receipt = runtime.block_on(receipts::append(&vault, draft)).unwrap();

    let seen = take_off(&mut desk);
    find(
        &seen,
        "1 of 2 requests left this computer, to api.example.org",
    );
    let row = format!("api.example.org · m1 · receipt {}", receipt.seq);
    let (to, size) = (find(&seen, &row), find(&seen, "5.3 kB"));
    assert!(to.at.max.x < size.at.min.x && to.is_whole());
    let stayed = |seen: &Seen| seen.words.starts_with("this computer");
    assert!(!seen.iter().any(stayed), "it is in the receipts");
}

#[test]
fn the_steps_come_in_while_june_works() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let replies = vec![says(&["Hello."]), says(&["word "; 60])];
    let _host = Host::new(&root, Some(scripted(replies)), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "Hi", "Hello.");
    desk.write("Count for me.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "word word"));
    take_off(&mut desk);
    assert!(matches!(desk.talk.drawer(), Some(Drawer::Cover(_))));
    let grown = |seen: &[Seen]| {
        let words = |seen: &&Seen| seen.words.starts_with("word word");
        seen.iter().find(words).map_or(0, |seen| seen.words.len())
    };
    let first = grown(&desk.frame(Vec::new()));
    let seen = desk.until(|seen| grown(seen) > first);
    assert!(shows(&seen, "Message 2 of 2") && shows(&seen, "Answer"));
}
