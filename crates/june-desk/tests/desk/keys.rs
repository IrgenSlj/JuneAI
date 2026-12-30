//! A provider's key, typed in the window and kept by the program `june`.

use eframe::egui::{Event, Key, Modifiers, OutputCommand};
use june_daemon::catalog::Catalog;
use june_daemon::key;
use june_daemon::secrets::Secret;
use june_desk::talk::Phase;

use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, TempDir, scripted};
use crate::setup::{INTRO, mark};
use crate::window::{Seen, find};

const KEY: &str = "sk-synthetic-typed";

#[test]
fn child_june() {
    host::key_as_child();
}

/// What the host keeps for `route`.
fn kept(host: &Host, route: &str) -> Option<String> {
    let kept = key::read(host.secrets.as_ref(), route).unwrap();
    kept.map(|(key, _)| key.expose().to_owned())
}

/// The nearest button with `words` below the provider `name`.
fn under<'a>(seen: &'a [Seen], name: &str, words: &str) -> &'a Seen {
    let top = find(seen, name).at.min.y;
    seen.iter()
        .find(|seen| seen.words == words && seen.at.min.y > top)
        .unwrap_or_else(|| panic!("{words} under {name}: {seen:#?}"))
}

/// The desk with its drawer open.
fn open(root: &TempDir) -> Desk {
    let mut desk = Desk::new(root);
    let seen = desk.ready();
    desk.press(find(&seen, "June · AI").at.center());
    desk.until(|seen| shows(seen, "Anthropic"));
    desk
}

#[test]
fn a_typed_key_is_kept_checked_and_never_shown() {
    let root = TempDir::new();
    host::install("keys::child_june", &root);
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = open(&root);
    desk.reach(|seen| under(seen, "OpenAI", "Add your key"));
    // The settings glide to the field.
    desk.rest();
    let seen = desk.frame(Vec::new());
    find(&seen, "sends it to localhost:9 alone");

    // The field has the keys, and nothing the window draws or gives out has
    // what is typed there.
    desk.frame(vec![Event::Paste(format!("  {KEY}\n"))]);
    let seen = desk.frame(vec![
        Event::Key {
            key: Key::A,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        },
        Event::Copy,
    ]);
    assert!(!shows(&seen, "synthetic"));
    assert!(shows(&seen, "••••"), "it shows that something is there");
    let gave = desk.gave();
    assert!(
        !gave.iter().any(
            |gave| matches!(gave, OutputCommand::CopyText(text) if text.contains("synthetic"))
        ),
        "{gave:?}"
    );
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "Remove key"));
    find(&seen, "Saved the OpenAI key in the folder.");
    assert_eq!(kept(&host, "openai").as_deref(), Some(KEY));
    assert!(!shows(&seen, "••••"));

    desk.reach(|seen| find(seen, "gpt-6.3-astra"));
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "at OpenAI · gpt-6.3-astra"));
}

#[test]
fn a_cleared_key_does_not_come_back() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = open(&root);
    desk.reach(|seen| under(seen, "OpenAI", "Add your key"));
    desk.frame(vec![Event::Paste(KEY.into())]);
    desk.rest();
    desk.key(Key::A, Modifiers::COMMAND);
    desk.key(Key::Backspace, Modifiers::NONE);
    desk.key(Key::Z, Modifiers::COMMAND);
    let seen = desk.frame(Vec::new());
    find(&seen, "Save key");
    desk.names(&["Message June", "Key for OpenAI"]);
    assert!(!shows(&seen, "•"));

    // Nothing typed is nothing to save.
    desk.key(Key::Enter, Modifiers::NONE);
    find(&desk.frame(Vec::new()), "Save key");
}

#[test]
fn what_came_of_a_key_is_told_when_the_drawer_has_closed() {
    let root = TempDir::new();
    host::install("keys::child_june", &root);
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = open(&root);
    desk.reach(|seen| under(seen, "OpenAI", "Add your key"));
    desk.frame(vec![Event::Paste("two words".into())]);
    desk.key(Key::Enter, Modifiers::NONE);
    desk.talk.close_drawer();
    desk.until(|seen| shows(seen, "without spaces"));
}

#[test]
fn a_key_that_fails_says_why_beside_its_provider() {
    let root = TempDir::new();
    host::install("keys::child_june", &root);
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = open(&root);

    // The program refuses it: nothing is kept.
    desk.reach(|seen| under(seen, "OpenAI", "Add your key"));
    desk.frame(vec![Event::Paste("two words".into())]);
    desk.reach(|seen| find(seen, "Save key"));
    let seen = desk.until(|seen| shows(seen, "without spaces"));
    assert_eq!(kept(&host, "openai"), None);
    let why = find(&seen, "without spaces").at;
    assert!(why.min.y > find(&seen, "OpenAI").at.min.y);
    assert!(why.max.y < find(&seen, "Anthropic").at.min.y);

    // It is kept, and the first request with it fails.
    desk.scroll(-2000.0);
    desk.reach(|seen| under(seen, "Mistral", "Add your key"));
    desk.frame(vec![Event::Paste(KEY.into())]);
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "June will not send the Mistral key"));
    find(&seen, "Saved the Mistral key");
    assert_eq!(kept(&host, "mistral").as_deref(), Some(KEY));
}

#[test]
fn a_key_goes_after_a_second_word_and_its_model_no_longer_answers() {
    let root = TempDir::new();
    host::install("keys::child_june", &root);
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let secret = Secret::parse(KEY).unwrap();
    key::save(host.secrets.as_ref(), "openai", &secret).unwrap();
    let mut desk = open(&root);
    desk.reach(|seen| find(seen, "gpt-6.3-astra"));
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "June · AI").at.center());

    desk.until(|seen| shows(seen, "Remove key"));
    desk.reach(|seen| find(seen, "Remove key"));
    desk.reach(|seen| find(seen, "Keep it"));
    desk.frame(Vec::new());
    assert!(kept(&host, "openai").is_some());
    desk.reach(|seen| find(seen, "Remove key"));
    let seen = desk.frame(Vec::new());
    find(&seen, "June cannot bring it back");
    desk.reach(|seen| find(seen, "Remove it"));
    let seen = desk.until(|seen| shows(seen, "Removed the OpenAI key"));
    assert_eq!(kept(&host, "openai"), None);
    assert_eq!(*desk.talk.phase(), Phase::NeedsModel);
    find(&seen, "I need a model to answer you");

    // Nor does it come back when the window looks for a model once more.
    desk.talk.open();
    desk.until(|seen| shows(seen, "on this computer · "));
}

#[test]
fn a_choice_whose_key_is_gone_asks_for_a_model_as_the_window_opens() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let last = serde_json::json!({"lastChoice": {"route": "openai", "model": "gpt-6.3-astra"}});
    std::fs::write(root.config().join("config.json"), last.to_string()).unwrap();
    let mut desk = Desk::new(&root);
    desk.until(|seen| shows(seen, "Add your key"));
    assert_eq!(*desk.talk.phase(), Phase::NeedsModel);
    desk.reach(|seen| find(seen, "qwen3:8b"));
    desk.ready();
}

#[test]
fn the_way_to_a_key_is_the_providers_own_page() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = open(&root);
    desk.reach(|seen| under(seen, "OpenAI", "Get one"));
    let page = "https://platform.openai.com/api-keys";
    let gave = desk.gave();
    let opens =
        |gave: &OutputCommand| matches!(gave, OutputCommand::OpenUrl(open) if open.url == page);
    assert!(gave.iter().any(opens), "{gave:?}");
}

#[test]
fn a_provider_answers_only_with_a_key_and_the_mark_says_where_words_go() {
    let root = TempDir::new();
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    desk.press(find(&seen, "June · AI").at.center());
    let astra = "gpt-6.3-astra";
    desk.until(|seen| shows(seen, astra));
    desk.reach(|seen| find(seen, astra));
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, INTRO), "it cannot be chosen without a key");
    assert!(shows(&seen, "June needs your key for it."));

    let secret = Secret::parse("synthetic-key").unwrap();
    key::save(host.secrets.as_ref(), "openai", &secret).unwrap();
    desk.frame(vec![Event::WindowFocused(true)]);
    let needs = |seen: &[Seen]| {
        seen.iter()
            .filter(|seen| seen.words.contains("your key"))
            .count()
    };
    let before = needs(&seen);
    desk.until(|seen| needs(seen) < before);
    desk.reach(|seen| find(seen, astra));
    let seen = desk.frame(Vec::new());
    let words = "June · AI · outside this computer, at OpenAI · gpt-6.3-astra";
    assert_eq!(mark(&seen), words);
}

#[test]
fn the_field_for_a_key_is_in_sight_wherever_its_button_was() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    for name in ["OpenAI", "Mistral"] {
        let mut desk = open(&root);
        let add = |seen: &[Seen]| under(seen, name, "Add your key").at;
        // The button stands at the very foot of the view.
        let low = add(&desk.frame(Vec::new()));
        let foot = foot(&desk.frame(Vec::new()));
        desk.scroll(foot - low.max.y);
        let seen = desk.frame(Vec::new());
        desk.press(add(&seen).center());
        desk.rest();
        let seen = desk.frame(Vec::new());
        assert!(find(&seen, "Save key").is_whole(), "{name}: {seen:#?}");
    }
}

/// How far down the settings are in sight.
fn foot(seen: &[Seen]) -> f32 {
    find(seen, "Anthropic").clip.max.y - 2.0
}
