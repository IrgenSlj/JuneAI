//! At the first reminder June says that it must run in the background for it,
//! and one press switches that on, another off again. A script stands in for
//! `june background`, so nothing here reaches launchd.

use std::os::unix::fs::PermissionsExt;

use eframe::egui::{Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_protocol::Endpoint;
use serde_json::json;

use crate::composer::{Desk, shows};
use crate::link::host::{Host, Reply, TempDir, says, scripted};
use crate::talk::is_idle;
use crate::window::find;

const START: &str = "Run in the background";
const STOP: &str = "Stop running in the background";

/// Puts a `june` in `root` that is on while the file `on` is there, and
/// writes down each change it is asked for. It refuses while `broken` is
/// there.
fn stand_in(root: &TempDir) {
    let folder = root.0.display();
    let runs = Endpoint::IN_BACKGROUND;
    let script = format!(
        "#!/bin/sh\ncd '{folder}'\n[ \"$1\" = background ] || exit 9\n\
         [ -f broken ] && {{ echo 'launchd did not take June on' >&2; exit 1; }}\n\
         case \"$2\" in\n\
         on) echo \"$*\" >> asked; touch on ;;\n\
         off) echo \"$*\" >> asked; rm on ;;\n\
         *) if [ -f on ]; then echo '{runs}'; else echo 'It does not.'; fi ;;\nesac\n"
    );
    std::fs::write(root.june(), script).unwrap();
    std::fs::set_permissions(root.june(), PermissionsExt::from_mode(0o700)).unwrap();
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
    let seen = desk.until(|seen| shows(seen, "launchd did not take June on"));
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

    desk.press(find(&seen, "June · AI").at.center());
    let seen = desk.until(|seen| shows(seen, STOP));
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
