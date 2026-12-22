//! A new person's way to a first answer, all in the window: what can answer
//! them, and choosing it.

use std::net::TcpListener;

use eframe::egui::{Event, Key, Modifiers};
use june_daemon::catalog::Catalog;
use june_daemon::key;
use june_daemon::secrets::Secret;
use june_desk::talk::Phase;

use crate::composer::{Desk, shows};
use crate::link::host::{self, Host, TempDir, provider, provider_at, says, scripted};
use crate::window::{Seen, find};

const INTRO: &str = "Choose what answers you";

/// The model that answers now, as the mark says it.
fn mark(seen: &[Seen]) -> &str {
    &find(seen, "June · AI").words
}

#[test]
fn a_press_on_the_mark_shows_what_can_answer_and_another_takes_over() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Good evening."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    desk.press(find(&seen, "June · AI").at.center());
    let seen = desk.until(|seen| shows(seen, "a-model"));
    find(&seen, INTRO);
    let [ollama, anthropic] = ["Ollama (this Mac)", "Anthropic"].map(|name| find(&seen, name).at);
    assert!(ollama.max.y < anthropic.min.y, "this computer comes first");
    let price = find(&seen, "for a million tokens").at;
    assert!(ollama.max.y < price.min.y && price.max.y < anthropic.min.y);
    find(&seen, "$0.10 in · $0.50 out, more for long texts");
    find(&seen, "checked on 2026-12-21");
    for hidden in ["LM Studio", "OpenRouter", "Get Ollama"] {
        assert!(!shows(&seen, hidden), "{hidden}");
    }

    desk.press(find(&seen, "a-model").at.center());
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, INTRO));
    assert_eq!(mark(&seen), "June · AI · on this computer · a-model");
    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "Good evening.") && shows(seen, "New conv"));
    desk.press(find(&seen, "Receipts").at.center());
    desk.until(|seen| shows(seen, "this computer · a-model"));
    // One drawer at a time, and Escape closes it.
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "June · AI").at.center());
    let seen = desk.until(|seen| shows(seen, INTRO));
    assert!(!shows(&seen, "stayed on this computer"));
    desk.key(Key::Escape, Modifiers::NONE);
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "Good evening.") && !shows(&seen, INTRO));

    // The next window goes on with the one that answered last.
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| mark(seen).contains("computer"));
    assert_eq!(mark(&seen), "June · AI · on this computer · a-model");
}

#[test]
fn without_a_model_june_says_so_and_looks_again_when_the_person_returns() {
    let port = {
        let free = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        free.local_addr().unwrap().port()
    };
    let root = TempDir::new();
    let nobody = format!("http://127.0.0.1:{port}/v1");
    let _host = Host::new(&root, Some(nobody), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Get Ollama"));
    find(&seen, "I need a model to answer you");
    assert!(!shows(&seen, "Message June"));

    // The person gets it, and comes back to the window.
    provider_at(port, &["qwen3:8b"], vec![]);
    for _ in 0..20 {
        let seen = desk.frame(Vec::new());
        assert!(shows(&seen, "Get Ollama"), "June does not ask on its own");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    desk.frame(vec![Event::WindowFocused(true)]);
    let seen = desk.until(|seen| shows(seen, "qwen3:8b"));
    assert_eq!(*desk.talk.phase(), Phase::NeedsModel, "the person chooses");
    desk.press(find(&seen, "qwen3:8b").at.center());
    let seen = desk.ready();
    assert!(shows(&seen, "Message June") && !shows(&seen, INTRO));
}

/// June remembers a model of this computer that answers no more: it says so
/// with the repair, and goes on by itself once the model is back.
#[test]
fn a_remembered_model_that_is_off_is_said_and_june_goes_on_when_it_is_back() {
    let port = {
        let free = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        free.local_addr().unwrap().port()
    };
    let root = TempDir::new();
    std::fs::create_dir_all(root.config()).unwrap();
    let last = r#"{"lastChoice":{"route":"ollama","model":"qwen3:8b"}}"#;
    std::fs::write(root.config().join("config.json"), last).unwrap();
    let off = format!("http://127.0.0.1:{port}/v1");
    let _host = Host::new(&root, Some(off), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Ollama does not answer"));
    find(&seen, "Look again");
    assert!(!shows(&seen, "Message June") && !shows(&seen, INTRO));
    // Another may answer meanwhile.
    desk.press(find(&seen, "June · AI").at.center());
    desk.until(|seen| shows(seen, INTRO));
    desk.key(Key::Escape, Modifiers::NONE);

    provider_at(port, &["qwen3:8b"], vec![]);
    desk.frame(vec![Event::WindowFocused(true)]);
    let seen = desk.until(|seen| shows(seen, "Message June"));
    assert!(matches!(desk.talk.phase(), Phase::Ready(_)) && !shows(&seen, "does not answer"));

    // It ends while the window is open: its first message finds it gone.
    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Ollama does not answer"));
}

#[test]
fn a_skill_june_cannot_read_is_named_before_the_first_message() {
    let root = TempDir::new();
    let broken = root.0.join("vault/skills/broken");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("SKILL.md"), "---\nname: broken\n---\n").unwrap();
    let model = provider(&["qwen3:8b"], vec![]);
    let _host = Host::new(&root, Some(model), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.until(|seen| shows(seen, "`broken`"));
    std::fs::remove_dir_all(&broken).unwrap();
    desk.frame(vec![Event::WindowFocused(true)]);
    desk.ready();
}

#[test]
fn coming_back_again_and_again_asks_the_model_once_at_a_time() {
    // It takes every request and answers none, so each reading lasts until
    // June gives up on it.
    let silent = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let url = format!("http://{}/v1", silent.local_addr().unwrap());
    let root = TempDir::new();
    let _host = Host::new(&root, Some(url), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.until(|seen| shows(seen, "Looking for models"));
    for _ in 0..5 {
        desk.frame(vec![Event::WindowFocused(true)]);
    }
    desk.until(|seen| shows(seen, "Get Ollama"));
    silent.set_nonblocking(true).unwrap();
    let asked = std::iter::from_fn(|| silent.accept().ok()).count();
    assert_eq!(asked, 2, "one as the window opened, one for the drawer");
}

#[test]
fn a_list_that_could_not_be_read_says_so_and_is_read_when_the_person_returns() {
    let root = TempDir::new();
    let model = scripted(vec![]);
    let host = Host::new(&root, Some(model.clone()), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    drop(host);
    desk.press(find(&seen, "June · AI").at.center());
    let seen = desk.until(|seen| !shows(seen, "Looking for models"));
    find(&seen, "could not start June");
    let _host = Host::new(&root, Some(model), Catalog::default());
    desk.frame(vec![Event::WindowFocused(true)]);
    desk.until(|seen| shows(seen, "a-model"));
}

#[test]
fn the_choice_can_wait_while_the_person_reads_and_opens_again() {
    let root = TempDir::new();
    let nobody = "http://127.0.0.1:9/v1".to_owned();
    let _host = Host::new(&root, Some(nobody), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Get Ollama"));
    find(&seen, "Look again");
    desk.press(find(&seen, "Close models").at.center());
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, INTRO));
    desk.press(find(&seen, "Choose a model").at.center());
    desk.until(|seen| shows(seen, "Get Ollama"));
}

// Elsewhere June does not know the date, and says so where the list would be.
#[cfg(unix)]
#[test]
fn a_provider_answers_only_with_a_key_and_the_mark_says_where_words_go() {
    let root = TempDir::new();
    let host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    desk.press(find(&seen, "June · AI").at.center());
    let astra = "gpt-6.3-astra";
    let seen = desk.until(|seen| shows(seen, astra));
    assert!(find(&seen, astra).is_whole(), "it can be pressed");
    desk.press(find(&seen, astra).at.center());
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
    let seen = desk.until(|seen| needs(seen) < before);
    desk.press(find(&seen, astra).at.center());
    let seen = desk.frame(Vec::new());
    let words = "June · AI · outside this computer, at OpenAI · gpt-6.3-astra";
    assert_eq!(mark(&seen), words);
}

#[test]
fn a_model_at_work_stays_until_it_is_done() {
    let root = TempDir::new();
    root.skills("calendar.list");
    // Longer than the test takes: the host's end stops it.
    let model = scripted(vec![says(&["word "; 1000])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("Count for me.");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "word word"));
    desk.press(find(&seen, "June · AI").at.center());
    let seen = desk.until(|seen| shows(seen, "a-model"));
    desk.press(find(&seen, "a-model").at.center());
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, INTRO) && mark(&seen).ends_with("qwen3:8b"));
}
