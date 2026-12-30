//! The desk's link to a real daemon: a stream cut again and again gives the
//! same conversation as a whole one, a restarted daemon is found again, and
//! the desk starts a daemon only when none runs.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use june_core::{IdKind, format_id};
use june_daemon::catalog::Catalog;
use june_daemon::endpoint::Place;
use june_desk::link::daemon::{Daemon, find, serve};
use june_desk::link::{Kind, Link, News, Update, http};
use june_protocol::{Cue, Endpoint, Event, EventBody, ItemKind, ItemStatus};
use june_screen::Conversation;
use serde_json::json;

pub mod host;
use host::{Host, TempDir};

const V1: &str = include_str!("../../../../tests/fixtures/journal/v1.jsonl");
const V1_EVENTS: &str = include_str!("../../../../tests/fixtures/journal/v1.events.jsonl");
const LIMIT: Duration = Duration::from_secs(10);

fn thread(n: u128) -> String {
    format_id(IdKind::Thread, 1_765_000_000_000, n)
}

/// The recorded events, as events of `thread`.
fn recorded(thread: &str) -> Vec<Event> {
    let events = V1_EVENTS.lines().map(|line| {
        let mut event: Event = serde_json::from_str(line).unwrap();
        if let EventBody::Upsert { item } = &mut event.body {
            item.thread = thread.into();
        }
        event
    });
    events.collect()
}

fn whole(events: &[Event]) -> Conversation {
    let mut conversation = Conversation::default();
    assert!(events.iter().all(|event| conversation.apply(event)));
    conversation
}

/// What a followed conversation has told so far.
#[derive(Default)]
struct Seen {
    shown: Conversation,
    events: Vec<Event>,
    others: Vec<Update>,
}

impl Seen {
    /// Takes updates until `done`; fails with what came if it never is.
    fn until(&mut self, link: &Link, done: impl Fn(&Self) -> bool) {
        let began = Instant::now();
        while !done(self) {
            let left = LIMIT.saturating_sub(began.elapsed());
            match link.wait(left) {
                Some(Update::Event(event)) => {
                    assert!(self.shown.apply(&event), "each event once: {event:?}");
                    self.events.push(event);
                }
                Some(Update::Restarted) => {
                    *self = Self::default();
                    self.others.push(Update::Restarted);
                }
                Some(other) => self.others.push(other),
                None => panic!("{:?} after {:?}", self.others, self.events.last()),
            }
        }
    }
}

#[test]
fn a_stream_cut_after_every_third_event_shows_each_event_once() {
    let root = TempDir::new();
    let host = Host::new(&root, None, Catalog::default());
    let id = thread(1);
    std::fs::write(root.journal(&id), V1).unwrap();
    let events = recorded(&id);

    let (wire, connections) = host::cutting(&host.endpoint, 3);
    let link = Link::follow(&id, None, move || Ok(wire.clone()), || ());
    let mut seen = Seen::default();
    seen.until(&link, |seen| seen.events.len() == events.len());
    assert_eq!(seen.events, events);
    assert_eq!(seen.shown, whole(&events));
    let cuts = (events.len() - 1) / 3;
    assert!(connections.load(Ordering::SeqCst) > cuts);
}

#[test]
fn a_conversation_that_has_not_begun_ends_the_link() {
    let root = TempDir::new();
    let host = Host::new(&root, None, Catalog::default());
    let at = host.endpoint.clone();
    let link = Link::follow(&thread(3), None, move || Ok(at.clone()), || ());
    assert_eq!(link.wait(LIMIT), Some(Update::Unbegun));
}

#[test]
fn a_run_with_a_tool_reads_the_same_over_a_whole_and_a_cut_stream() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = host::model(&["Stand-up ", "is ", "at ", "nine."]);
    let host = Host::new(&root, Some(model), host::calendar());
    let at = host.endpoint.clone();
    let id = thread(2);
    let ask =
        json!({"route": "ollama", "model": "m", "target": "chat", "request": "What is on today?"});
    http::call(&at, &format!("/api/threads/{id}/tasks"), Some(&ask)).unwrap();

    let steady = Link::follow(&id, None, move || Ok(at.clone()), || ());
    let (wire, connections) = host::cutting(&host.endpoint, 2);
    let cut = Link::follow(&id, None, move || Ok(wire.clone()), || ());
    let idle = |seen: &Seen| seen.shown.cue() == Some(&Cue::Idle);
    let (mut one, mut two) = (Seen::default(), Seen::default());
    one.until(&steady, idle);
    two.until(&cut, idle);

    assert_eq!(one.shown.items(), two.shown.items());
    assert!(connections.load(Ordering::SeqCst) > 1);
    let grew = |event: &Event| matches!(event.body, EventBody::Append { .. });
    assert!(one.events.iter().any(grew), "the reply is seen to grow");
    let items = one.shown.items();
    assert!(items.iter().all(|item| item.status == ItemStatus::Done));
    assert!(items.iter().any(|item| matches!(&item.kind,
        ItemKind::ToolResult { details: Some(details), .. } if details["card"] == "events")));
    assert!(matches!(&items.last().unwrap().kind,
        ItemKind::AssistantText { text } if text == "Stand-up is at nine."));
}

#[test]
fn a_restarted_daemon_is_found_again_and_a_shorter_history_starts_over() {
    let root = TempDir::new();
    let id = thread(3);
    let lines: Vec<&str> = V1.split_inclusive('\n').collect();
    let journal = root.journal(&id);
    std::fs::write(&journal, lines[..12].concat()).unwrap();
    let events = recorded(&id);
    let within = |records: u64| {
        let last = |event: &&Event| event.seq.0 >> 32 < records;
        events.iter().filter(last).count()
    };

    let host = Host::new(&root, None, Catalog::default());
    let first = host.endpoint.clone();
    let config = root.config();
    let attach = move || find(&config).ok_or_else(|| "no June runs".to_owned());
    let link = Link::follow(&id, None, attach, || ());
    let mut seen = Seen::default();
    seen.until(&link, |seen| seen.events.len() == within(12));
    drop(host);
    let gone = Update::Lost("no June runs".to_owned());
    seen.until(&link, |seen| seen.others.contains(&gone));

    std::fs::write(&journal, V1).unwrap();
    let host = Host::new(&root, None, Catalog::default());
    assert_ne!(host.endpoint, first);
    seen.until(&link, |seen| seen.events.len() == events.len());
    assert_eq!(seen.events, events);
    drop(host);

    // As after a restored backup: the last event seen is not in it.
    std::fs::write(&journal, lines[..12].concat()).unwrap();
    let _host = Host::new(&root, None, Catalog::default());
    seen.until(&link, |seen| {
        seen.others.contains(&Update::Restarted) && seen.events.len() == within(12)
    });
    assert_eq!(seen.shown, whole(&events[..within(12)]));
}

#[test]
fn the_news_comes_whole_again_from_a_restarted_daemon() {
    let root = TempDir::new();
    let host = Host::new(&root, None, Catalog::default());
    let config = root.config();
    let attach = move || find(&config).ok_or_else(|| "no June runs".to_owned());
    let link = Link::news(attach, || ());
    let hello = News {
        thread: String::new(),
        title: String::new(),
        kind: Kind::Hello,
        fact: String::new(),
    };
    let whole = [Update::Attached, Update::News(vec![hello])];
    let next = || link.wait(LIMIT).unwrap();
    assert_eq!([next(), next()], whole);
    drop(host);
    assert!(matches!(next(), Update::Lost(_)));
    let _host = Host::new(&root, None, Catalog::default());
    let mut updates = std::iter::repeat_with(next);
    assert!(updates.by_ref().take(9).any(|update| update == whole[0]));
    assert_eq!(updates.next().unwrap(), whole[1]);
}

#[test]
fn child_daemon() {
    host::serve_as_child();
}

#[test]
fn the_desk_starts_a_daemon_only_when_none_runs() {
    let root = TempDir::new();
    let command = || host::child("link::child_daemon", &root.0);
    assert_eq!(find(&root.config()), None);

    let mut first = Daemon::new(root.config(), command());
    let served = first.attach().unwrap();
    assert!(http::call(&served, "/api/vault", None).unwrap()["path"].is_string());
    let mut second = Daemon::new(root.config(), command());
    assert_eq!(second.attach().unwrap(), served, "the one that runs");
    drop(second);
    assert_eq!(first.attach().unwrap(), served, "still hers");

    first.stop();
    assert_eq!(find(&root.config()), None);
    let again = first.attach().unwrap();
    assert_ne!(again.token, served.token);
    first.stop();

    let mut broken = command();
    broken.env(host::BROKEN, "another June is serving the vault");
    let why = Daemon::new(root.config(), broken).attach().unwrap_err();
    assert!(why.contains("another June is serving the vault"), "{why}");
    let missing = serve(&root.0.join("nothing"), &root.config());
    let why = Daemon::new(root.config(), missing).attach().unwrap_err();
    assert!(why.starts_with("could not start June"), "{why}");
}

/// A held place with no address is a daemon that starts or ends: a second one
/// would be refused, so the desk waits to see which it is.
#[test]
fn the_desk_waits_for_a_daemon_that_starts_or_ends() {
    let root = TempDir::new();
    let place = Place::take(&root.config()).unwrap();
    let endpoint = Endpoint {
        version: june_protocol::VERSION,
        port: 1,
        token: "synthetic".to_owned(),
        built: None,
    };
    std::thread::scope(|scope| {
        let missing = serve(&root.0.join("nothing"), &root.config());
        let desk = scope.spawn(|| Daemon::new(root.config(), missing).attach());
        std::thread::sleep(Duration::from_millis(200));
        place.publish(&endpoint).unwrap();
        assert_eq!(desk.join().unwrap().unwrap(), endpoint, "it started");
    });
    place.withdraw();
    std::thread::scope(|scope| {
        let desk = scope.spawn(|| {
            let june = host::child("link::child_daemon", &root.0);
            Daemon::new(root.config(), june).attach()
        });
        // Longer than a daemon tries for the place.
        std::thread::sleep(Duration::from_millis(1000));
        assert!(!desk.is_finished(), "it may still answer");
        drop(place);
        let own = desk.join().unwrap().unwrap();
        assert_ne!(own, endpoint, "it ended, and the desk started one");
    });
}

#[test]
fn a_daemon_of_another_protocol_is_refused_in_plain_words() {
    let root = TempDir::new();
    let host = Host::new(&root, None, Catalog::default());
    let newer = Endpoint {
        version: june_protocol::VERSION + 1,
        ..host.endpoint.clone()
    };
    let file = root.config().join(Endpoint::FILE);
    std::fs::write(file, serde_json::to_string(&newer).unwrap()).unwrap();
    let unused = serve(&root.0.join("nothing"), &root.config());
    let why = Daemon::new(root.config(), unused).attach().unwrap_err();
    assert!(why.contains("update the older one"), "{why}");
}
