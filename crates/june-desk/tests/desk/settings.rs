//! The settings: every choice of the person's in one place, a press away.

use eframe::egui::{Key, Modifiers};
use june_core::{IdKind, format_id};
use june_daemon::catalog::Catalog;
use serde_json::Value;

use crate::carry::press;
use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, TempDir, calls, provider, says, scripted};
use crate::setup::INTRO;
use crate::window::{Seen, find};

const STEPS: &str = "How much of June's work shows";

fn open(desk: &mut Desk) -> Vec<Seen> {
    let seen = desk.until(|seen| shows(seen, "Settings"));
    desk.press(find(&seen, "Settings").at.center());
    desk.until(|seen| shows(seen, INTRO))
}

fn saved(root: &TempDir) -> String {
    let config = std::fs::read_to_string(root.config().join("config.json")).unwrap();
    let config: Value = serde_json::from_str(&config).unwrap();
    config["transparency"].as_str().unwrap_or("").to_owned()
}

#[test]
fn one_button_leads_to_every_choice_and_back() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    let seen = open(&mut desk);
    let of = |words: &str| find(&seen, words).at.min.y;
    assert!(
        of(STEPS) < of("Skills and the June file") && of("Skills and the June file") < of(INTRO)
    );
    assert!(!seen.iter().any(|seen| seen.words == "Settings"));

    // From the skills it leads back to the settings, not out of them.
    press(&mut desk, "Skills and the June file");
    desk.until(|seen| shows(seen, "Make the file"));
    let seen = open(&mut desk);
    desk.press(find(&seen, "Close settings").at.center());
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, INTRO) && shows(&seen, "Message June"));
}

#[test]
fn each_tab_leads_to_its_part_of_the_one_list() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    open(&mut desk);
    let mut tops = Vec::new();
    for (tab, part) in [
        ("Models", INTRO),
        ("Answers", STEPS),
        ("Skills and tools", "Your skills, and June in one file"),
        ("Look", "Colours"),
        ("About you", "Getting to know you"),
    ] {
        let seen = desk.frame(Vec::new());
        let tab = seen.iter().find(|seen| seen.words == tab).unwrap();
        assert!(tab.is_whole(), "the tabs stay in sight");
        desk.press(tab.at.center());
        let seen = desk.frame(Vec::new());
        let part = seen.iter().find(|seen| seen.words.starts_with(part));
        let part = part.unwrap();
        assert!(part.is_whole(), "{}", part.words);
        tops.push(part.at.min.y);
    }
    assert!(
        tops.iter().all(|top| (top - tops[0]).abs() < 1.0),
        "{tops:?}"
    );
    // It is one list still: the wheel leads back to the first part.
    let seen = desk.frame(Vec::new());
    let part = find(&seen, "Getting to know you").at.center();
    desk.scroll_at(part, 5000.0);
    let seen = desk.frame(Vec::new());
    assert!(find(&seen, STEPS).is_whole());
}

#[test]
fn how_much_shows_changes_at_a_press_and_is_kept() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![calls("calendar.list"), says(&["One thing today."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("What is on?");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "One thing today.") && shows(seen, "New conv"));
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "calendar.list"), "{seen:#?}");

    open(&mut desk);
    press(&mut desk, "Little");
    desk.key(Key::Escape, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "One thing today.") && !shows(seen, "calendar.list"));
    assert!(shows(&seen, "What is on?"));
    while saved(&root) != "quiet" {
        desk.frame(Vec::new());
    }

    // The next window opens the same way.
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "One thing today.") && shows(seen, "New conv"));
    assert!(!shows(&seen, "calendar.list"));
    open(&mut desk);
    press(&mut desk, "All");
    desk.key(Key::Escape, Modifiers::NONE);
    desk.until(|seen| shows(seen, "calendar.list"));
}

#[test]
fn without_a_model_the_models_come_first() {
    let root = TempDir::new();
    let nothing = provider(&[], vec![]);
    let _host = Host::new(&root, Some(nothing), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, INTRO) && shows(seen, "Anthropic"));
    assert!(find(&seen, INTRO).at.min.y < find(&seen, "Anthropic").at.min.y);
    assert!(find(&seen, INTRO).at.min.y < find(&seen, STEPS).at.min.y);
}

#[test]
fn getting_to_know_the_person_is_on_until_a_press_and_stays_off() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    let seen = open(&mut desk);
    assert!(shows(&seen, "June notes what you tell of yourself"));
    press(&mut desk, "Stop getting to know me");
    desk.until(|seen| shows(seen, "June notes nothing about you"));

    let mut desk = Desk::new(&root);
    desk.ready();
    open(&mut desk);
    press(&mut desk, "Get to know me");
    desk.until(|seen| shows(seen, "Stop getting to know me"));
}

#[test]
fn the_computers_calendar_shows_from_one_press_to_the_next() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    open(&mut desk);
    press(&mut desk, "Show my calendar");
    desk.until(|seen| shows(seen, "Stop showing my calendar"));

    let mut desk = Desk::new(&root);
    desk.ready();
    open(&mut desk);
    press(&mut desk, "Stop showing my calendar");
    desk.until(|seen| shows(seen, "Show my calendar"));
}

/// A program that visits June for as long as the stream is held.
fn visit(host: &Host) -> std::io::BufReader<std::net::TcpStream> {
    use std::io::{BufRead, Write};
    let at = &host.endpoint;
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", at.port)).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let who = r#"{"who":"Big model"}"#;
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 7);
    write!(
        stream,
        "POST /api/threads/{id}/visit HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nx-june-token: {}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\r\n{who}",
        at.port,
        at.token,
        who.len()
    )
    .unwrap();
    let mut stream = std::io::BufReader::new(stream);
    let mut told = String::new();
    stream.read_line(&mut told).unwrap();
    assert!(told.contains("200"), "{told}");
    stream
}

#[test]
fn a_program_that_visits_shows_a_sign_until_the_person_closes_the_door() {
    let root = TempDir::new();
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    let seen = open(&mut desk);
    assert!(shows(&seen, "No other program gets in."));
    press(&mut desk, "Open the door");
    desk.until(|seen| shows(seen, "Another AI program on this computer may use"));
    press(&mut desk, "Close settings");
    let seen = desk.until(|seen| !shows(seen, "Other programs"));
    assert!(!shows(&seen, "is visiting"));

    let mut stream = visit(&host);
    let sign = "“Big model” is visiting, and may do what June may.";
    desk.until(|seen| shows(seen, sign));
    press(&mut desk, "Close the door");
    desk.until(|seen| !shows(seen, sign));
    // June let go of the program too: its stream ends with an empty chunk.
    let mut lines = std::io::BufRead::lines(&mut stream).map(Result::unwrap);
    assert!(lines.any(|line| line == "0"));
}

#[test]
fn a_wish_said_in_the_talk_stands_in_the_settings_and_one_press_ends_it() {
    let root = TempDir::new();
    let script = vec![says(&["Shorter it is."])];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("Answer shorter from now on.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Shorter it is.") && shows(seen, "New conv"));
    let length = || {
        let config = std::fs::read_to_string(root.config().join("config.json")).unwrap();
        let config: Value = serde_json::from_str(&config).unwrap();
        config["answers"].as_str().map(str::to_owned)
    };
    assert_eq!(length().as_deref(), Some("short"));
    press(&mut desk, "Undo");
    desk.until(|seen| shows(seen, "taken back"));
    assert_eq!(length(), None);

    open(&mut desk);
    press(&mut desk, "Long");
    while length().is_none() {
        desk.frame(Vec::new());
    }
    assert_eq!(length().as_deref(), Some("long"));
}

#[test]
fn the_colours_and_the_movement_are_a_press_each_and_are_saved() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    open(&mut desk);
    let held = |name: &str| {
        let config = std::fs::read_to_string(root.config().join("config.json")).unwrap();
        let config: Value = serde_json::from_str(&config).unwrap();
        config[name].clone()
    };
    for (words, colours) in [
        ("White", "white"),
        ("Charcoal", "charcoal"),
        ("Ceramic", "ceramic"),
        ("Smoked amber", "amber"),
        ("Observatory", "observatory"),
        ("By the hour", "hours"),
        ("As the computer", "computer"),
    ] {
        press(&mut desk, words);
        desk.until(|_| held("colours") == colours);
        while desk.talk.colours().name() != colours {
            desk.frame(Vec::new());
        }
    }
    for (words, still) in [("Still", true), ("Moving", false)] {
        press(&mut desk, words);
        desk.until(|_| held("still") == still);
        while desk.talk.is_still() != still {
            desk.frame(Vec::new());
        }
    }
}
