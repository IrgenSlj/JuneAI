//! At the first reminder June says that it must run in the background for it,
//! and one press switches that on, another off again. One of an older build is
//! replaced by a press. A script stands in for `june background`, so nothing
//! here reaches launchd.

use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::process::{Child, Stdio};

use eframe::egui::{Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_desk::link::daemon::find as find_daemon;
use june_protocol::Endpoint;
use serde_json::json;

use crate::composer::{Desk, TILE, shows};
use crate::link::host::{self, Host, Reply, TempDir, says, scripted};
use crate::talk::is_idle;
use crate::window::{Seen, find};

const START: &str = "Run in the background";
const STOP: &str = "Stop running in the background";
const AGAIN: &str = "Start it again";

/// Puts a `june` in `root` that is on while the file `on` is there, of an
/// older build while `older` is, and writes down each change it is asked for.
/// It refuses while `broken` is there, waits while `slow` is, and with
/// `halfway` it fails once the change is made. To switch off, or to replace an
/// older one, ends the daemon that `pid` names, as launchd does. To serve runs
/// the test [`child_daemon`].
fn stand_in(root: &TempDir) {
    let folder = root.0.display();
    let (runs, older) = (Endpoint::IN_BACKGROUND, Endpoint::OLDER_IN_BACKGROUND);
    let serves = host::script("background::child_daemon", root);
    let script = format!(
        r#"#!/bin/sh
cd '{folder}'
[ "$1" = serve ] && {{ {serves}; }}
[ "$1" = background ] || exit 9
[ -f broken ] && {{ echo 'launchd did not take June on' >&2; exit 1; }}
while [ -f slow ]; do sleep 0.02; done
case "$2" in
on) echo "$*" >> asked; touch on
    [ -f older ] && {{ rm older; kill "$(cat pid)"; }} ;;
off) echo "$*" >> asked; rm on; [ -f pid ] && kill "$(cat pid)" ;;
*) if [ -f older ]; then echo '{older}'; elif [ -f on ]; then echo '{runs}'; else echo 'It does not.'; fi ;;
esac
[ "$2" != --config-dir ] && [ -f halfway ] && {{ echo 'half done' >&2; exit 1; }}
exit 0
"#
    );
    std::fs::write(root.june(), script).unwrap();
    std::fs::set_permissions(root.june(), PermissionsExt::from_mode(0o700)).unwrap();
}

/// The body of the daemon that the window starts for itself.
#[test]
fn child_daemon() {
    host::serve_as_child();
}

fn reminds(text: &str) -> Reply {
    let asked = json!({ "text": text, "at": "in 3000 minutes" });
    let function = json!({"name": "set_reminder", "arguments": asked.to_string()});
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

fn asked(root: &TempDir) -> Vec<String> {
    let asked = std::fs::read_to_string(root.0.join("asked")).unwrap_or_default();
    asked.lines().map(str::to_owned).collect()
}

/// Opens the settings from the mark in `seen`, until the switch can be
/// pressed: June looks first how it stands.
fn to_the_switch(desk: &mut Desk, seen: &[Seen]) -> Vec<Seen> {
    desk.press(find(seen, "June · AI").at.center());
    desk.until(|seen| shows(seen, STOP));
    while desk.talk.is_asking_of_background() {
        desk.frame(Vec::new());
    }
    desk.frame(Vec::new())
}

#[test]
fn june_asks_at_the_first_reminder_and_one_press_switches_it_on_and_off() {
    let root = TempDir::new();
    stand_in(&root);
    let script = vec![
        reminds("tea"),
        says(&["One."]),
        reminds("bins"),
        says(&["Two."]),
    ];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "Remind me in 3000 minutes of tea.", "One.");
    let seen = desk.until(|seen| shows(seen, START));
    assert!(shows(&seen, "only while I run") && shows(&seen, "cannot send a notification yet"));
    assert!(asked(&root).is_empty(), "nothing before the press");

    // One that fails says why, and can be pressed again.
    std::fs::write(root.0.join("broken"), "").unwrap();
    desk.press(find(&seen, START).at.center());
    let seen = desk.until(|seen| shows(seen, "launchd did not take June on") && shows(seen, START));
    std::fs::remove_file(root.0.join("broken")).unwrap();
    desk.press(find(&seen, START).at.center());
    let seen = desk.until(|seen| shows(seen, "I run in the background now"));
    assert!(!shows(&seen, START));
    let folder = root.config().display().to_string();
    let on = format!("background on --config-dir {folder}");
    assert_eq!(asked(&root), std::slice::from_ref(&on));

    // June has asked once.
    say(&mut desk, "Remind me in 3000 minutes of the bins.", "Two.");
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, "in the background"), "{seen:#?}");

    let seen = to_the_switch(&mut desk, &seen);
    desk.press(find(&seen, STOP).at.center());
    let seen = desk.until(|seen| shows(seen, START));
    let off = format!("background off --config-dir {folder}");
    assert_eq!(asked(&root), [on, off]);
    assert!(shows(&seen, "June stops when you close this window"));
}

#[test]
fn a_june_that_runs_in_the_background_or_cannot_does_not_ask() {
    for can in [true, false] {
        let root = TempDir::new();
        if can {
            stand_in(&root);
            std::fs::write(root.0.join("on"), "").unwrap();
        }
        let script = vec![reminds("tea"), says(&["One."])];
        let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
        let mut desk = Desk::new(&root);
        desk.ready();
        say(&mut desk, "Remind me in 3000 minutes of tea.", "One.");
        while desk.talk.is_asking_of_background() {
            desk.frame(Vec::new());
        }
        let seen = desk.frame(Vec::new());
        assert!(!shows(&seen, "in the background"), "{seen:#?}");
    }
}

#[test]
fn a_switch_that_fails_halfway_shows_how_june_stands_now() {
    let root = TempDir::new();
    stand_in(&root);
    for file in ["on", "halfway"] {
        std::fs::write(root.0.join(file), "").unwrap();
    }
    // However many models there are, the switch stays in reach.
    let mut models = vec!["qwen3:8b"];
    models.extend(["a", "b", "c", "d", "e", "f", "g", "h", "i"]);
    let model = host::provider(&models, Vec::new());
    let _host = Host::new(&root, Some(model), Catalog::shipped());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    let seen = to_the_switch(&mut desk, &seen);
    desk.press(find(&seen, STOP).at.center());
    let seen = desk.until(|seen| shows(seen, START));
    assert!(shows(&seen, "half done"));
}

#[test]
fn the_switch_stays_in_reach_when_the_models_are_read_before_it() {
    let root = TempDir::new();
    stand_in(&root);
    std::fs::write(root.0.join("on"), "").unwrap();
    let slow = root.0.join("slow");
    std::fs::write(&slow, "").unwrap();
    let models = ["qwen3:8b", "a", "b", "c", "d", "e", "f", "g", "h", "last"];
    let model = host::provider(&models, Vec::new());
    let _host = Host::new(&root, Some(model), Catalog::shipped());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    desk.press(find(&seen, "June · AI").at.center());
    desk.until(|seen| shows(seen, "last"));
    std::fs::remove_file(&slow).unwrap();
    let seen = desk.until(|seen| shows(seen, STOP));
    let switch = find(&seen, STOP);
    assert!(TILE.contains_rect(switch.at), "{switch:?}");
    desk.press(switch.at.center());
    desk.until(|seen| shows(seen, START));
}

#[test]
fn who_types_on_while_june_is_switched_on_still_hears_of_it() {
    let root = TempDir::new();
    stand_in(&root);
    let script = vec![reminds("tea"), says(&["One."]), says(&["Two."])];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    say(&mut desk, "Remind me in 3000 minutes of tea.", "One.");
    let seen = desk.until(|seen| shows(seen, START));
    let slow = root.0.join("slow");
    std::fs::write(&slow, "").unwrap();
    desk.press(find(&seen, START).at.center());
    say(&mut desk, "Thank you.", "Two.");
    std::fs::remove_file(&slow).unwrap();
    desk.until(|seen| shows(seen, "I run in the background now"));
}

/// A June in the background that serves `root` before a window opens.
fn behind(root: &TempDir) -> Child {
    stand_in(root);
    std::fs::write(root.0.join("on"), "").unwrap();
    let mut behind = host::child("background::child_daemon", &root.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    std::fs::write(root.0.join("pid"), behind.id().to_string()).unwrap();
    // It has its folder only once it says so.
    let mut lines = BufReader::new(behind.stdout.take().unwrap()).lines();
    assert!(lines.any(|line| line.unwrap().starts_with(Endpoint::READY)));
    behind
}

/// An update leaves the June in the background the old one, and the window
/// talks to it.
#[test]
fn a_june_of_an_older_build_says_so_and_one_press_replaces_it() {
    let root = TempDir::new();
    let mut behind = behind(&root);
    std::fs::write(root.0.join("older"), "").unwrap();
    let mut desk = Desk::new(&root);
    desk.ready();
    let seen = desk.until(|seen| shows(seen, AGAIN));
    assert!(shows(&seen, "from before the last update"), "{seen:#?}");
    assert!(asked(&root).is_empty(), "nothing before the press");

    let first = find_daemon(&root.config()).unwrap();
    desk.press(find(&seen, AGAIN).at.center());
    let seen = desk.until(|seen| shows(seen, "in the background is the new one"));
    assert!(!shows(&seen, AGAIN));
    let on = format!("background on --config-dir {}", root.config().display());
    assert_eq!(asked(&root), [on]);
    assert!(!behind.wait().unwrap().success(), "ended from outside");
    let new = |found: Endpoint| found.token != first.token;
    desk.until(|_| find_daemon(&root.config()).is_some_and(new));

    let seen = desk.until(|seen| shows(seen, "June · AI"));
    let seen = to_the_switch(&mut desk, &seen);
    assert!(!shows(&seen, AGAIN));
}

/// Who goes on without the press finds it beside the switch.
#[test]
fn the_list_of_models_shows_an_older_june_too() {
    let root = TempDir::new();
    stand_in(&root);
    std::fs::write(root.0.join("older"), "").unwrap();
    let script = vec![says(&["One."])];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.until(|seen| shows(seen, AGAIN));
    say(&mut desk, "Hello.", "One.");
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, AGAIN), "said once: {seen:#?}");
    let seen = to_the_switch(&mut desk, &seen);
    assert!(shows(&seen, "from before the last update") && shows(&seen, AGAIN));
}

/// The June in the background is the one this window talks to, and ends as
/// it is switched off. The window starts its own and goes on.
#[test]
fn switching_off_the_june_that_serves_the_window_leaves_it_one_of_its_own() {
    let root = TempDir::new();
    let mut behind = behind(&root);
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    let seen = to_the_switch(&mut desk, &seen);
    let first = find_daemon(&root.config()).unwrap();
    desk.press(find(&seen, STOP).at.center());
    desk.until(|seen| shows(seen, START));
    assert!(!behind.wait().unwrap().success(), "ended from outside");
    let own = |found: Endpoint| found.token != first.token;
    desk.until(|_| find_daemon(&root.config()).is_some_and(own));
    desk.until(|seen| shows(seen, "June · AI"));
}
