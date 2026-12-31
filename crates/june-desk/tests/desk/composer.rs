//! The foot of the tile, drawn without a window over a real daemon: what the
//! person sees and types, and what comes of it.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{
    Context, Event, Key, Modifiers, MouseWheelSource, MouseWheelUnit, OutputCommand, Pos2, Rect,
    TouchPhase, Vec2,
};
use june_daemon::catalog::Catalog;
use june_daemon::clock;
use june_desk::bar::Bar;
use june_desk::composer::Composer;
use june_desk::fonts;
use june_desk::link::daemon::{Daemon, serve};
use june_desk::stage::Stage;
use june_desk::talk::{Choice, Phase, Talk};
use june_screen::Eye;
use june_screen::palette::Family;

use crate::link::host::{self, Host, Note, TempDir, calls, says, scripted};
use crate::window::{self, Seen, find};

pub const TILE: Rect = Rect {
    min: Pos2::new(6.0, 5.0),
    max: Pos2::new(1194.0, 661.0),
};
const NOTICE: &str = "June is an AI program, not a person";

/// The conversation's tile, over the daemon for `root`.
pub struct Desk {
    ctx: Context,
    stage: Stage,
    composer: Composer,
    /// Where the bar's cells are, for a desk that shows it.
    pub cells: Vec<Rect>,
    bar: Bar,
    pub talk: Talk,
    pub tile: Rect,
    eye: Eye,
    time: f64,
    rest: f64,
    gave: Vec<OutputCommand>,
}

impl Desk {
    pub fn new(root: &TempDir) -> Self {
        Self::asking(root, None)
    }

    /// The desk with the model asked for on its command line.
    pub fn asking(root: &TempDir, model: Option<Choice>) -> Self {
        let ctx = Context::default();
        ctx.enable_accesskit();
        fonts::install(&ctx);
        let june = serve(&root.june(), &root.config());
        Self {
            ctx,
            stage: Stage::new(Family::Ceramic),
            composer: Composer::new(Family::Ceramic),
            cells: Vec::new(),
            bar: Bar::new(Family::Ceramic),
            talk: Talk::new(Daemon::new(root.config(), june), model, || ()),
            tile: TILE,
            eye: Eye::new(1, false),
            time: 0.0,
            rest: 0.0,
            gave: Vec::new(),
        }
    }

    pub fn eye(&self) -> &Eye {
        &self.eye
    }

    /// One frame, as the window draws it.
    pub fn frame(&mut self, events: Vec<Event>) -> Vec<Seen> {
        self.frame_dropping(events, &[])
    }

    /// One frame in which `files` are dropped on the window.
    pub fn frame_dropping(&mut self, events: Vec<Event>, files: &[PathBuf]) -> Vec<Seen> {
        self.time += 1.0 / 60.0;
        self.talk.step(&mut self.eye, true);
        let (stage, composer, talk) = (&mut self.stage, &mut self.composer, &mut self.talk);
        let (tile, bar, cells) = (self.tile, &self.bar, &self.cells);
        let (seen, rest, gave) =
            window::frame_dropping(&self.ctx, self.time, events, files, |ui| {
                stage.tile(ui, tile);
                let foot = composer.show(ui, tile, talk);
                let above = tile.with_max_y(tile.max.y - foot);
                stage.live(ui, above, talk);
                if !cells.is_empty() {
                    bar.show(ui, cells, talk);
                }
            });
        self.rest = rest;
        self.gave.extend(gave);
        seen
    }

    /// Frames until `done` holds for what is seen.
    pub fn until(&mut self, mut done: impl FnMut(&[Seen]) -> bool) -> Vec<Seen> {
        let began = Instant::now();
        loop {
            let seen = self.frame(Vec::new());
            if done(&seen) {
                return seen;
            }
            // A busy computer takes over ten to start the program that keeps a key.
            assert!(began.elapsed() < Duration::from_secs(30), "{seen:#?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Frames until the model that answers is known.
    pub fn ready(&mut self) -> Vec<Seen> {
        let seen = self.until(|seen| shows(seen, "qwen3:8b"));
        assert!(matches!(self.talk.phase(), Phase::Ready(_)));
        seen
    }

    /// Whether a screen reader has these names, and no others, for the fields.
    pub fn names(&self, fields: &[&str]) {
        let mut fields = fields.to_vec();
        fields.sort_unstable();
        assert_eq!(window::fields(&self.ctx), fields);
    }

    pub fn write(&mut self, words: &str) {
        self.frame(vec![Event::Text(words.to_owned())]);
        // The button knows of the words one frame later.
        self.frame(Vec::new());
    }

    pub fn key(&mut self, key: Key, modifiers: Modifiers) {
        for pressed in [true, false] {
            self.frame(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            }]);
        }
    }

    pub fn press(&mut self, on: Pos2) {
        for events in window::press(on) {
            self.frame(events);
        }
    }
}

/// What only the key tests ask of the desk, and those need Unix.
#[cfg_attr(not(unix), allow(dead_code))]
impl Desk {
    /// What the window has asked of the system so far.
    pub fn gave(&self) -> &[OutputCommand] {
        &self.gave
    }

    /// Turns the wheel over the tile by `points`, and lets it come to rest.
    pub fn scroll(&mut self, points: f32) {
        self.scroll_at(TILE.center(), points);
    }

    /// The same with the pointer at `at`: a notice below a list takes part
    /// of the tile, and the wheel turns only what is under the pointer.
    pub fn scroll_at(&mut self, at: Pos2, points: f32) {
        let turn = Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: Vec2::new(0.0, points),
            phase: TouchPhase::Move,
            source: MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        };
        self.frame(vec![Event::PointerMoved(at), turn]);
        self.rest();
    }

    /// Presses what `find` finds, turning the wheel first if it is out of
    /// sight. What stands above it differs from system to system.
    pub fn reach(&mut self, find: impl Fn(&[Seen]) -> &Seen) {
        for _ in 0..5 {
            let seen = self.frame(Vec::new());
            let found = find(&seen);
            let middle = found.at.center();
            if found.is_whole() {
                return self.press(middle);
            }
            let pane = found.clip.center();
            self.scroll_at(pane, pane.y - middle.y);
        }
        panic!("it never came into sight");
    }

    /// A second in which nothing is touched.
    pub fn rest(&mut self) {
        for _ in 0..60 {
            self.frame(Vec::new());
        }
    }
}

pub fn shows(seen: &[Seen], words: &str) -> bool {
    seen.iter().any(|seen| seen.words.contains(words))
}

#[test]
fn a_message_is_typed_sent_with_enter_and_answered() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Good ", "evening."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    find(&seen, NOTICE);
    find(&seen, "Message June");
    assert_eq!(
        find(&seen, "June · AI").words,
        "June · AI · on this computer · qwen3:8b"
    );
    assert!(!desk.composer.is_typing());

    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::SHIFT);
    desk.write("June");
    assert_eq!(
        desk.talk.draft, "Hello\nJune",
        "Shift and Enter begin a line"
    );
    assert!(desk.composer.is_typing());
    let seen = desk.frame(Vec::new());
    assert!(!shows(&seen, "Message June"));
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "Good evening."));
    assert_eq!(find(&seen, "Hello").words, "Hello\nJune");
    find(&seen, "June · AI");
    find(&seen, "Message June");
    assert!(!shows(&seen, NOTICE), "only where a conversation begins");
    assert_eq!(desk.talk.draft, "");
    assert!(!desk.composer.is_typing());

    // The field still has the keys.
    desk.write("Bye");
    assert_eq!(desk.talk.draft, "Bye");
}

#[test]
fn the_button_sends_then_stops_and_a_new_conversation_starts_empty() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["word "; 200])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    assert!(!shows(&seen, "New conversation"));
    desk.press(find(&seen, "Send").at.center());
    assert!(!desk.talk.is_sending(), "nothing is written");
    desk.write("Count for me.");
    desk.press(find(&seen, "Send").at.center());
    let seen = desk.until(|seen| shows(seen, "word word"));
    assert!(!shows(&seen, "New conversation"));
    // A second press on the same place does not stop what the first began.
    let (stop, send) = (find(&seen, "Stop").at, find(&seen, "Send").at);
    assert!(stop.max.x < send.min.x);
    desk.press(stop.center());
    let seen = desk.until(|seen| shows(seen, "stopped here") && !shows(seen, "Stop"));
    desk.press(find(&seen, "New conversation").at.center());
    let seen = desk.frame(Vec::new());
    find(&seen, NOTICE);
    assert!(!shows(&seen, "Count for me."));
}

#[test]
fn words_for_the_running_task_wait_on_a_card_above_the_field() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["word "; 20]), says(&["Good."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("Count for me.");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "word word"));
    desk.write("Only to ten.");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.frame(Vec::new());
    let (card, field) = (find(&seen, "Only to ten."), find(&seen, "Message June"));
    let why = find(&seen, "June reads this after its current step");
    assert!(card.is_whole() && card.at.max.y < why.at.min.y);
    assert!(why.at.max.y < field.at.min.y);
    let seen = desk.until(|seen| shows(seen, "Good."));
    assert!(!shows(&seen, "June reads this"));
    let said = seen.iter().filter(|seen| seen.words == "Only to ten.");
    assert_eq!(said.count(), 1);
}

#[test]
fn a_held_change_is_approved_or_declined_on_its_card() {
    for (press, words, revision) in [("Approve", "applied", 1), ("Decline", "declined", 0)] {
        let root = TempDir::new();
        root.skills("notes.add");
        let note = Note::default();
        let model = scripted(vec![calls("notes.add")]);
        let _host = Host::new(&root, Some(model), host::notes(note.clone()));
        let mut desk = Desk::new(&root);
        desk.ready();
        desk.write("Add milk.");
        desk.key(Key::Enter, Modifiers::NONE);
        let seen = desk.until(|seen| shows(seen, "HELD FOR YOU"));
        // The card came under a pointer that meant something else.
        desk.press(find(&seen, press).at.center());
        assert!(desk.talk.deciding().is_empty());
        assert!(desk.rest <= 0.5, "the buttons wake in {} s", desk.rest);
        desk.time += 0.5;
        let seen = desk.frame(Vec::new());
        let (button, summary) = (find(&seen, press), find(&seen, "Add milk to the list."));
        assert!(button.is_whole() && button.at.min.y > summary.at.max.y);
        // It stays in reach: nothing else leaves it behind.
        assert!(!shows(&seen, "New conversation"));
        desk.press(button.at.center());
        let seen = desk.until(|seen| !shows(seen, "HELD FOR YOU") && shows(seen, words));
        assert!(!shows(&seen, press));
        assert_eq!(note.revision(), revision);
    }
}

#[test]
fn the_receipts_open_in_place_of_the_conversation() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let replies = vec![says(&["Good evening."]), says(&["word "; 20])];
    let _host = Host::new(&root, Some(scripted(replies)), host::calendar());
    let mut desk = Desk::new(&root);
    let seen = desk.ready();
    assert!(!shows(&seen, "Receipts"), "nothing was sent yet");
    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "Good evening.") && shows(seen, "New conv"));

    desk.press(find(&seen, "Receipts").at.center());
    let seen = desk.until(|seen| shows(seen, "stayed on this computer"));
    assert!(!shows(&seen, "Good evening."));
    let sum = find(&seen, "The one request stayed on this computer");
    let proof = find(&seen, "June's whole record holds together");
    let to = |seen: &&Seen| seen.words == "this computer · qwen3:8b";
    let line = seen.iter().find(to).unwrap();
    let (when, size) = (find(&seen, "just now"), find(&seen, " kB"));
    assert!(sum.at.max.y < proof.at.min.y && proof.at.max.y < line.at.min.y);
    assert!(when.at.max.x < line.at.min.x && line.at.max.x < size.at.min.x);
    assert!([when, line, size].iter().all(|seen| seen.is_whole()));
    // The desk rests until the words change: "1 min ago".
    for _ in 0..120 {
        desk.frame(Vec::new());
    }
    assert!((1.0..61.0).contains(&desk.rest), "in {} s", desk.rest);

    desk.key(Key::Escape, Modifiers::NONE);
    let seen = desk.frame(Vec::new());
    assert!(shows(&seen, "Good evening.") && !shows(&seen, "just now"));

    // The next message shows the conversation, and its receipt comes in.
    desk.press(find(&seen, "Receipts").at.center());
    desk.write("Count for me.");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "word word"));
    desk.press(find(&seen, "Receipts").at.center());
    let seen = desk.until(|seen| shows(seen, "All 2 requests stayed on this computer"));
    desk.press(find(&seen, "Close receipts").at.center());
    desk.until(|seen| shows(seen, "word word"));
}

#[test]
fn a_change_that_waits_for_the_person_closes_the_receipts() {
    let root = TempDir::new();
    root.skills("notes.add");
    // June speaks for 0.6 s, then proposes the change.
    let (mut reply, (call, stop)) = (says(&["Now. "; 20]).0, calls("notes.add"));
    reply.extend(call);
    let _host = Host::new(
        &root,
        Some(scripted(vec![(reply, stop)])),
        host::notes(Note::default()),
    );
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("Add milk.");
    desk.key(Key::Enter, Modifiers::NONE);
    let seen = desk.until(|seen| shows(seen, "Now. Now."));
    desk.press(find(&seen, "Receipts").at.center());
    desk.until(|seen| shows(seen, "stayed on this computer"));
    let seen = desk.until(|seen| shows(seen, "HELD FOR YOU"));
    assert!(!shows(&seen, "stayed on this computer"));
    // They can be read again before the answer. The change is then new to
    // the eye once more, and takes no answer at once.
    desk.time += 0.5;
    desk.press(find(&seen, "Receipts").at.center());
    desk.until(|seen| shows(seen, "stayed on this computer"));
    desk.key(Key::Escape, Modifiers::NONE);
    let seen = desk.frame(Vec::new());
    desk.press(find(&seen, "Approve").at.center());
    assert!(desk.talk.deciding().is_empty());
}

#[test]
fn news_shows_above_the_field_and_opens_and_leads_back_with_a_press() {
    let root = TempDir::new();
    root.library("calendar.list", "outbox");
    root.brief("calendar.list");
    let replies = ["Good evening.", "Stand-up at nine.", "Two notes."];
    let model = scripted(replies.map(|words| says(&[words])).into());
    let host = Host::new(&root, Some(model), host::routines(host::calendar(), 9));
    let mut desk = Desk::new(&root);
    let quiet = desk.ready();
    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Good evening.") && shows(seen, "New conv"));
    for (source, title) in [("calendar", "Morning brief"), ("mail", "Evening notes")] {
        host.catalog.changed(source, clock::now_ms());
        desk.until(|seen| shows(seen, title));
    }
    desk.write("Later");
    let seen = desk.frame(Vec::new());
    let field = find(&seen, "Later").at;
    assert_eq!(
        field,
        find(&quiet, "Message June").at.with_max_x(field.max.x)
    );
    let card = find(&seen, "Evening notes").at;
    assert!(card.max.y < field.min.y && find(&seen, "Good evening.").at.max.y < card.min.y);
    find(&seen, "and 1 more");
    assert!(!shows(&seen, "Back"));

    desk.press(find(&seen, "Open").at.center());
    let seen = desk.until(|seen| shows(seen, "Two notes.") && shows(seen, "Morning brief"));
    assert!(!shows(&seen, "more") && !shows(&seen, "Good evening."));
    desk.press(find(&seen, "Back").at.center());
    let seen = desk.until(|seen| shows(seen, "Good evening."));
    assert!(
        !shows(&seen, "Back") && shows(&seen, "Morning brief"),
        "what was read does not come back: {seen:#?}"
    );
    assert_eq!(desk.talk.draft, "Later", "the words being written stay");
}

#[test]
fn where_the_words_go_is_never_cut_from_the_mark() {
    let root = TempDir::new();
    root.skills("calendar.list");
    let model = scripted(vec![says(&["Good evening."])]);
    let _host = Host::new(&root, Some(model), host::calendar());
    let mut desk = Desk::new(&root);
    desk.ready();
    desk.write("Hello");
    desk.key(Key::Enter, Modifiers::NONE);
    desk.until(|seen| shows(seen, "Good evening.") && shows(seen, "New conv"));
    // The next window goes on with it, and asks a model elsewhere.
    let (route, model) = ("anthropic".to_owned(), "a-model-".repeat(8));
    let mut desk = Desk::asking(&root, Some(Choice { route, model }));
    let seen = desk.until(|seen| shows(seen, "a-model-") && shows(seen, "New"));
    let mark = &find(&seen, "June · AI").shown;
    assert!(
        mark.starts_with("June · AI · outside this computer, at Anthropic · a-"),
        "{mark}"
    );
    // A name of the usual length stands whole beside all the buttons.
    let (route, model) = ("ollama".to_owned(), "gemma4:e4b".to_owned());
    let mut desk = Desk::asking(&root, Some(Choice { route, model }));
    let seen = desk.until(|seen| shows(seen, "gemma4") && shows(seen, "Receipts"));
    let mark = &find(&seen, "June · AI").shown;
    assert_eq!(mark, "June · AI · on this computer · gemma4:e4b");
}

#[test]
fn a_first_start_says_what_june_is_and_asks_for_the_folder() {
    let root = TempDir::new();
    let _host = Host::closed(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    let seen = desk.until(|seen| shows(seen, "Use this folder"));
    find(&seen, NOTICE);
    find(&seen, "June · AI");
    find(&seen, "in one folder on this computer");
    assert!(!shows(&seen, "Message June"));
    desk.press(find(&seen, "Use this folder").at.center());
    desk.ready();
    desk.write("Hello");
    assert_eq!(desk.talk.draft, "Hello", "the field takes the keys");
}

#[test]
fn a_long_message_grows_to_six_rows_and_a_resting_field_draws_nothing() {
    let root = TempDir::new();
    let _host = Host::new(&root, Some(scripted(vec![])), Catalog::default());
    let mut desk = Desk::new(&root);
    desk.ready();
    let mark = |seen: &[Seen]| find(seen, "June · AI").at;
    let top = |seen: &[Seen]| find(seen, NOTICE).at.max.y;
    // Her greeting comes on a link of its own, on a busy computer after the
    // model is known, and moves the notice up.
    let one = desk.until(|seen| shows(seen, "Hello, I am June"));
    desk.write("one\ntwo\nthree");
    let three = desk.until(|seen| shows(seen, "three"));
    assert!((top(&one) - top(&three) - 48.0).abs() < 1.0);
    desk.write(&"\nmore".repeat(20));
    for _ in 0..120 {
        desk.frame(Vec::new());
    }
    let many = desk.frame(Vec::new());
    assert!((top(&one) - top(&many) - 120.0).abs() < 1.0);
    assert_eq!(mark(&one), mark(&many));
    assert!(desk.rest > 1e6, "draws again in {} s", desk.rest);
}
