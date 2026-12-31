//! A tool of the person's own: named, read, added, used and removed, all in
//! the window.

use eframe::egui::{Event, Key, Modifiers};
use june_daemon::catalog::Catalog;

use crate::carry;
use crate::composer::{Desk, shows};
use crate::link::host::{Host, TempDir, calls, says, scripted};
use crate::window::{Seen, find};

const SAMPLE: &str = include_str!("../../../../docs/examples/plants.pl");
const WEATHER: &str = include_str!("../../../../docs/examples/weather.pl");
const LINE: &str = "The line that starts it";
const FOLDER: &str = "A folder it may work in";

/// Presses `words` once the list has come to rest.
fn press(desk: &mut Desk, words: &str) -> Vec<Seen> {
    desk.until(|seen| seen.iter().any(|seen| seen.words == words));
    desk.rest();
    carry::press(desk, words)
}

/// Types `words` in the field under the name that begins with `name`.
fn fill(desk: &mut Desk, name: &'static str, words: &str) {
    desk.reach(|seen| {
        let named = seen.iter().find(|seen| seen.words.starts_with(name));
        named.unwrap_or_else(|| panic!("{name}: {seen:#?}"))
    });
    desk.rest();
    let seen = desk.frame(Vec::new());
    let at = find(&seen, name).at;
    desk.press(at.left_bottom() + eframe::egui::Vec2::new(30.0, 15.0));
    desk.frame(vec![Event::Paste(words.to_owned())]);
}

fn settings(desk: &mut Desk) {
    press(desk, "Settings");
    desk.until(|seen| shows(seen, "Tools of your own"));
}

#[test]
fn a_tool_of_the_persons_own_is_read_added_used_and_removed_in_the_window() {
    let root = TempDir::new();
    let garden = root.0.join("home/plants");
    std::fs::create_dir_all(garden.join("data")).unwrap();
    std::fs::write(garden.join("plants.pl"), SAMPLE).unwrap();
    std::fs::write(garden.join("data/plants.txt"), "Basil\nFern\n").unwrap();
    let script = vec![calls("plants_list_plants"), says(&["Basil and a fern."])];
    let _host = Host::new(&root, Some(scripted(script)), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    settings(&mut desk);

    // What cannot start is said, and what was typed stays.
    press(&mut desk, "Add a tool");
    fill(&mut desk, LINE, "npx plants");
    press(&mut desk, "Look at it");
    desk.until(|seen| shows(seen, "install that program first"));
    press(&mut desk, "Cancel");
    let seen = desk.frame(Vec::new());
    assert!(
        !shows(&seen, LINE) && !shows(&seen, "install that program"),
        "{seen:#?}"
    );

    press(&mut desk, "Add a tool");
    fill(&mut desk, LINE, "perl ~/plants/plants.pl ~/plants/data");
    fill(&mut desk, FOLDER, "~/plants/data");
    press(&mut desk, "Look at it");
    let seen = desk.until(|seen| shows(seen, "BEFORE YOU ADD PLANTS"));
    for words in [
        "list_plants: only looks something up",
        "water_plant: asks you each time",
        "Notes that a plant was watered today.",
        "It has no network",
    ] {
        assert!(shows(&seen, words), "{words}: {seen:#?}");
    }
    assert!(!root.config().join("tools.json").exists());
    // It comes into sight by itself, from its top.
    desk.rest();
    let seen = desk.frame(Vec::new());
    assert!(find(&seen, "BEFORE YOU ADD PLANTS").is_whole());
    press(&mut desk, "Add it");
    let seen = desk.until(|seen| shows(seen, "Remove plants"));
    assert!(shows(&seen, "list_plants, water_plant (asks you first)"));
    assert!(!shows(&seen, "BEFORE YOU ADD"));

    press(&mut desk, "Close settings");
    desk.write("Which plants do I have?");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Basil and a fern.") && shows(seen, "New conv"));

    settings(&mut desk);
    press(&mut desk, "Remove plants");
    desk.until(|seen| !shows(seen, "Remove plants"));
    let kept = std::fs::read_to_string(root.config().join("tools.json")).unwrap();
    assert_eq!(kept.trim(), "[]");
}

#[test]
fn a_tool_that_asks_the_internet_says_where_and_a_yes_is_taken_back_in_the_window() {
    let root = TempDir::new();
    let folder = root.0.join("home/weather");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("weather.pl"), WEATHER).unwrap();
    let _host = Host::new(&root, Some(scripted(Vec::new())), Catalog::shipped());
    let mut desk = Desk::new(&root);
    desk.ready();
    settings(&mut desk);
    press(&mut desk, "Add a tool");
    fill(&mut desk, LINE, "perl ~/weather/weather.pl");
    press(&mut desk, "Look at it");
    desk.until(|seen| shows(seen, "June asks api.open-meteo.com and geocoding-api"));
    press(&mut desk, "Add it");
    let seen = desk.until(|seen| shows(seen, "Remove weather"));
    assert!(shows(&seen, "June asks you before the first time"));
    assert!(!shows(&seen, "Ask me again"));

    // As after a yes in a conversation.
    let kept = root.config().join("tools.json");
    let mut list: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&kept).unwrap()).unwrap();
    list[0]["allowed"] = serde_json::json!(["api.open-meteo.com"]);
    std::fs::write(&kept, list.to_string()).unwrap();
    press(&mut desk, "Close settings");
    settings(&mut desk);
    desk.until(|seen| shows(seen, "You said yes to api.open-meteo.com."));
    press(&mut desk, "Ask me again before weather goes online");
    desk.until(|seen| shows(seen, "June asks you before the first time"));
    let kept = std::fs::read_to_string(kept).unwrap();
    assert!(!kept.contains("allowed"), "{kept}");
}
