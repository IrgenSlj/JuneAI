//! The bar: four cells that tell the day, and the page each of them leads to.

use std::sync::Arc;
use std::time::Duration;

use eframe::egui::{Key, Modifiers, Pos2, Rect, Vec2};
use june_daemon::calendar::{Appointment, Appointments};
use june_daemon::catalog::Catalog;
use june_daemon::clock::{self, Clock};
use june_daemon::computer::{Computer, Facts};
use june_desk::link::http;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, Note, TempDir, calls, scripted};
use crate::window::{Seen, find};

const EMPTY: [&str; 4] = [
    "Nothing planned",
    "Nothing yet today",
    "Nobody at work",
    "Nothing waits",
];

/// A desk with the bar under its tile, once the day has been read.
fn desk(root: &TempDir) -> (Desk, Vec<Seen>) {
    let mut desk = Desk::new(root);
    let cell = |n: u16| {
        let at = Pos2::new(72.0 + 225.0 * f32::from(n), 666.0);
        Rect::from_min_size(at, Vec2::new(216.0, 54.0))
    };
    desk.cells = (0..4).map(cell).collect();
    desk.ready();
    let seen = desk.until(|seen| shows(seen, EMPTY[3]));
    (desk, seen)
}

fn press(desk: &mut Desk, cell: usize) -> Vec<Seen> {
    desk.press(desk.cells[cell].center());
    // The first frame learns where the parts begin.
    desk.frame(Vec::new());
    desk.frame(Vec::new())
}

#[test]
fn each_cell_leads_to_its_part_and_a_second_press_back() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let (mut desk, seen) = desk(&root);
    assert!(EMPTY.iter().all(|words| shows(&seen, words)));

    let mut tops = Vec::new();
    for (cell, says) in [
        "No reminder",
        "Nothing noted",
        "Nobody is at work",
        "Nothing waits. A",
    ]
    .into_iter()
    .enumerate()
    {
        let seen = press(&mut desk, cell);
        tops.push(find(&seen, says).at.min.y);
    }
    assert!(
        tops.iter().all(|top| (top - tops[0]).abs() < 1.0),
        "{tops:?}"
    );
    let seen = press(&mut desk, 3);
    assert!(!shows(&seen, "Nothing waits. A"), "it closes the page");
}

#[test]
fn a_passed_reminder_is_ticked_on_the_page() {
    if clock::local_ms().is_none() {
        return; // On Windows June does not know the day yet.
    }
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let folder = root.0.join("vault/reminders");
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("2026.md");
    std::fs::write(&file, "- [ ] 2026-01-05 09:00 water the fern\n").unwrap();
    let (mut desk, seen) = desk(&root);
    assert!(shows(&seen, "1 to tick"));
    let seen = press(&mut desk, 0);
    let line = find(&seen, "09:00 water the fern").at;
    // The news may stand above the field with a button of its own.
    let beside = |seen: &&Seen| seen.words == "Done" && seen.at.min.y < line.max.y;
    desk.press(seen.iter().find(beside).unwrap().at.center());
    desk.until(|seen| shows(seen, "Nothing planned"));
    assert!(std::fs::read_to_string(file).unwrap().starts_with("- [x]"));
}

/// A computer whose calendar takes a moment to tell of a fair.
struct Slow;

impl Computer for Slow {
    fn look(&self) -> Facts {
        Facts::default()
    }

    fn appointments(&self) -> Appointments {
        std::thread::sleep(Duration::from_millis(300));
        let now = clock::System.now_ms() / 60_000;
        let day = 24 * 60;
        Ok(vec![Appointment {
            from: now - 3 * day,
            to: now + 3 * day,
            all_day: true,
            text: "fair".to_owned(),
        }])
    }
}

#[test]
fn the_bar_shows_at_once_and_the_calendar_follows_by_itself() {
    if clock::local_ms().is_none() {
        return; // On Windows June does not know the day yet.
    }
    let root = TempDir::new();
    let host = Host::on(&root, Arc::new(Slow));
    let on = json!({ "calendar": true });
    http::put(&host.endpoint, "/api/settings", &on).unwrap();
    let (mut desk, seen) = desk(&root);
    assert!(shows(&seen, EMPTY[0]), "the bar waits for the calendar");
    desk.until(|seen| shows(seen, "Today fair"));
    let seen = press(&mut desk, 0);
    assert!(shows(&seen, "All day: fair (calendar)"));
}

#[test]
fn a_change_that_waits_shows_in_the_bar_until_it_is_decided() {
    let root = TempDir::new();
    root.skills("notes.add");
    let model = scripted(vec![calls("notes.add")]);
    let _host = Host::new(&root, Some(model), host::notes(Note::default()));
    let (mut desk, _) = desk(&root);
    desk.write("Add milk.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "1 change to decide"));

    let seen = press(&mut desk, 3);
    assert!(!shows(&seen, "HELD FOR YOU"));
    desk.press(find(&seen, "Open").at.center());
    let seen = desk.until(|seen| shows(seen, "HELD FOR YOU"));
    // It takes no answer before the person can have read it.
    for _ in 0..90 {
        desk.frame(Vec::new());
    }
    desk.press(find(&seen, "Approve").at.center());
    desk.until(|seen| shows(seen, "applied") && shows(seen, EMPTY[3]));
}
