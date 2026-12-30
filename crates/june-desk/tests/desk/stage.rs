//! The conversation on the stage, drawn without a window: what is seen, and
//! where, as events come in.

use eframe::egui::{
    Context, Event, Modifiers, MouseWheelSource, MouseWheelUnit, Pos2, Rect, TouchPhase, Vec2,
};
use june_desk::fonts;
use june_desk::stage::Stage;
use june_protocol::Event as Told;
use june_screen::Conversation;
use june_screen::palette::Family;

use crate::window::{self, Seen, find};

const DAY: &str = include_str!("../../../../tests/fixtures/desk/day.events.jsonl");
const TILE: Rect = Rect {
    min: Pos2::new(6.0, 5.0),
    max: Pos2::new(1194.0, 661.0),
};

/// A stage in a window that is never opened.
struct Window {
    ctx: Context,
    stage: Stage,
    tile: Rect,
    time: f64,
    /// Seconds until the stage wants its next frame, after the last one.
    rest: f64,
}

impl Window {
    fn new() -> Self {
        let ctx = Context::default();
        fonts::install(&ctx);
        Self {
            ctx,
            stage: Stage::new(Family::Ceramic),
            tile: TILE,
            time: 0.0,
            rest: 0.0,
        }
    }

    fn frame(&mut self, conversation: &Conversation, events: Vec<Event>) -> Vec<Seen> {
        self.time += 1.0 / 60.0;
        let (seen, rest) = window::frame(&self.ctx, self.time, events, |ui| {
            self.stage.show(ui, self.tile, conversation);
        });
        self.rest = rest;
        seen
    }

    /// Frames until nothing on the stage has moved for half a second.
    fn settle(&mut self, conversation: &Conversation) -> Vec<Seen> {
        let mut before = self.frame(conversation, Vec::new());
        let mut same = 0;
        for _ in 0..1_000 {
            let seen = self.frame(conversation, Vec::new());
            same = if seen == before { same + 1 } else { 0 };
            if same == 30 {
                return seen;
            }
            before = seen;
        }
        panic!("the stage never comes to rest: {before:#?}");
    }

    /// Turns the wheel by `points`; the words move down when it is positive.
    fn scroll(&mut self, conversation: &Conversation, points: f32) -> Vec<Seen> {
        let turn = Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: Vec2::new(0.0, points),
            phase: TouchPhase::Move,
            source: MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        };
        let over = Event::PointerMoved(self.tile.center());
        self.frame(conversation, vec![over, turn]);
        self.settle(conversation)
    }

    fn click(&mut self, conversation: &Conversation, at: Pos2) {
        for events in window::press(at) {
            self.frame(conversation, events);
        }
    }
}

fn day() -> Vec<Told> {
    let events = DAY.lines().map(serde_json::from_str);
    events.collect::<Result<_, _>>().unwrap()
}

fn after(events: &[Told]) -> Conversation {
    let mut conversation = Conversation::default();
    assert!(events.iter().all(|event| conversation.apply(event)));
    conversation
}

/// A conversation of `count` short notes, "note 0" the oldest.
fn notes(count: usize) -> Conversation {
    let mut conversation = Conversation::default();
    for n in 0..count {
        let event = serde_json::json!({
            "seq": n + 1,
            "body": {"type": "upsert", "item": {
                "id": format!("{n}.0"), "thread": "t1", "turn": "1", "status": "done",
                "kind": {"type": "user_text", "text": format!("note {n}")},
            }},
        });
        assert!(conversation.apply(&serde_json::from_value(event).unwrap()));
    }
    conversation
}

#[test]
fn a_long_conversation_opens_at_its_foot_and_a_short_one_at_its_head() {
    let mut window = Window::new();
    let seen = window.settle(&after(&day()[..4]));
    let first = find(&seen, "What is on today");
    assert!(first.at.min.y - TILE.min.y < 60.0, "{first:?}");

    let conversation = after(&day());
    window = Window::new();
    window.tile.max.y = 300.0;
    let seen = window.settle(&conversation);
    let held = find(&seen, "Garden order: close it by Thursday");
    assert!(held.is_whole(), "{held:?}");
    let left = window.tile.max.y - held.at.max.y;
    assert!(left < 60.0, "{left} points below {held:?}");
    let asked = find(&seen, "Yes, please.");
    assert!(asked.is_whole() && asked.at.max.y < held.at.min.y);
}

#[test]
fn only_the_blocks_in_view_are_drawn() {
    let conversation = notes(5_000);
    let mut window = Window::new();
    let seen = window.settle(&conversation);
    find(&seen, "note 4999");
    assert!(seen.len() < 20, "{} texts for 5,000 notes", seen.len());
    let seen = window.scroll(&conversation, 1e6);
    find(&seen, "4800 earlier");
    assert!(seen.len() < 20, "{} texts for 5,000 notes", seen.len());
}

#[test]
fn going_back_keeps_the_words_in_view_where_they_are() {
    let conversation = notes(450);
    let mut window = Window::new();
    window.settle(&conversation);
    for (earlier, first) in [("250 earlier", 250), ("50 earlier", 50)] {
        let seen = window.scroll(&conversation, 1e6);
        let words = format!("note {first}");
        let before = find(&seen, &words).at;
        let button = find(&seen, earlier).at.center();
        window.click(&conversation, button);
        let seen = window.frame(&conversation, Vec::new());
        assert_eq!(find(&seen, &words).at, before);
        find(&seen, &format!("note {}", first - 1));
    }
    let seen = window.scroll(&conversation, 1e6);
    find(&seen, "note 0");
    assert!(seen.iter().all(|seen| !seen.words.contains("earlier")));
}

/// No text lies over another or outside the tile's sides.
fn assert_apart(seen: &[Seen]) {
    for (n, a) in seen.iter().enumerate() {
        let sides = TILE.x_range();
        assert!(
            sides.contains(a.at.min.x) && sides.contains(a.at.max.x),
            "{a:?}"
        );
        for b in &seen[n + 1..] {
            let both = a.at.intersect(b.at);
            assert!(
                !both.is_positive() || both.height() < 1.0,
                "{a:?} and {b:?}"
            );
        }
    }
}

#[test]
fn no_two_blocks_cover_each_other() {
    let events = day();
    let mut window = Window::new();
    for end in 1..=events.len() {
        let conversation = after(&events[..end]);
        let seen = window.settle(&conversation);
        assert_apart(&seen);
    }
}

#[test]
fn a_reply_shows_each_word_as_it_comes() {
    let events = day();
    let words = |event: &Told| serde_json::to_string(event).unwrap();
    let first = events
        .iter()
        .position(|event| words(event).contains("\"append\""))
        .unwrap();
    let mut window = Window::new();
    let before = window.settle(&after(&events[..first]));
    assert!(
        before
            .iter()
            .all(|seen| !seen.words.contains("Four things"))
    );
    find(&before, "Thinking");
    let during = window.frame(&after(&events[..=first]), Vec::new());
    find(&during, "Four things today.");
    assert!(
        during
            .iter()
            .all(|seen| !seen.words.starts_with("Thinking"))
    );
}

#[test]
fn a_long_thought_counts_its_seconds() {
    let conversation = after(&day()[..2]);
    let mut window = Window::new();
    let first = window.frame(&conversation, Vec::new());
    assert_eq!(find(&first, "Thinking").words, "Thinking");
    window.settle(&conversation);
    assert!((2.0..3.0).contains(&window.rest), "{}", window.rest);
    window.time += 74.0;
    let later = window.frame(&conversation, Vec::new());
    assert_eq!(find(&later, "Thinking").words, "Thinking · 74 s");
    window.settle(&conversation);
    assert!(window.rest <= 1.0, "the next second: {}", window.rest);
}

#[test]
fn a_press_unfolds_a_result_and_another_folds_it() {
    let conversation = after(&day());
    let mut window = Window::new();
    let rows = |seen: &[Seen]| find(seen, "Plumber, about").at.height();
    let folded = window.settle(&conversation);
    let at = find(&folded, "calendar.list").at.center();
    window.click(&conversation, at);
    let open = window.settle(&conversation);
    assert!(rows(&open) > 1.5 * rows(&folded));
    assert_apart(&open);
    let at = find(&open, "calendar.list").at.center();
    window.click(&conversation, at);
    assert_eq!(rows(&window.settle(&conversation)), rows(&folded));
}

/// A conversation of one reply with `text`.
fn reply(text: &str, status: &str) -> Conversation {
    let mut conversation = Conversation::default();
    let event = serde_json::json!({
        "seq": 1,
        "body": {"type": "upsert", "item": {
            "id": "1.0", "thread": "t1", "turn": "1", "status": status,
            "kind": {"type": "assistant_text", "text": text},
        }},
    });
    assert!(conversation.apply(&serde_json::from_value(event).unwrap()));
    conversation
}

#[test]
fn a_reply_is_drawn_for_its_signs_and_no_part_covers_another() {
    let long = "warm ".repeat(60);
    let text = format!("# Oslo\nTake **these**:\n1. {long}\n2. Boots\n   - Wool\n\n```\nls *\n```");
    let mut window = Window::new();
    let seen = window.settle(&reply(&text, "done"));
    assert_apart(&seen);
    let at = |words: &str| find(&seen, words).at;
    find(&seen, "Take these:");
    assert!(
        at("Oslo").height() > at("Boots").height(),
        "a heading is larger"
    );
    let coat = at("warm");
    assert!(coat.height() > 2.0 * at("Boots").height(), "it wraps");
    assert!(at("1.").max.x < coat.min.x && at("Boots").min.x == coat.min.x);
    assert!(at("Wool").min.x > coat.min.x);
    find(&seen, "ls *");
}

#[test]
fn an_open_sign_shows_only_once_the_reply_is_whole() {
    let mut window = Window::new();
    let seen = window.settle(&reply("Take **two", "streaming"));
    find(&seen, "Take two");
    let seen = window.settle(&reply("Take **two", "done"));
    find(&seen, "Take **two");
    // Only a sign so far: nothing to see, and nothing breaks.
    window.settle(&reply("**", "streaming"));
}

#[test]
fn what_is_copied_of_a_reply_reads_as_it_is_shown() {
    let conversation = reply("Take **these**:\n- Coat\n- Boots", "done");
    let mut window = Window::new();
    let seen = window.settle(&conversation);
    let from = find(&seen, "Take these:").at.left_center();
    let to = find(&seen, "Boots").at.right_center();
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: eframe::egui::PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    window.frame(&conversation, vec![Event::PointerMoved(from)]);
    window.frame(&conversation, vec![button(from, true)]);
    window.frame(&conversation, vec![Event::PointerMoved(from.lerp(to, 0.5))]);
    window.frame(&conversation, vec![Event::PointerMoved(to)]);
    window.frame(&conversation, vec![button(to, false)]);
    window.time += 1.0 / 60.0;
    let (_, _, asked) = window::frame_with(&window.ctx, window.time, vec![Event::Copy], |ui| {
        window.stage.show(ui, window.tile, &conversation);
    });
    let copied = asked.iter().find_map(|command| match command {
        eframe::egui::OutputCommand::CopyText(text) => Some(&text[..]),
        _ => None,
    });
    assert_eq!(copied, Some("Take these:\n• Coat\n• Boots"));
}
