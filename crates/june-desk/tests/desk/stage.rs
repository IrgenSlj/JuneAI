//! The conversation on the stage, drawn without a window: what is seen, and
//! where, as events come in.

use eframe::egui::epaint::Shape;
use eframe::egui::{
    Context, Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Pos2, RawInput,
    Rect, TouchPhase, Vec2, ViewportId,
};
use june_desk::fonts;
use june_desk::stage::Stage;
use june_protocol::Event as Told;
use june_screen::Conversation;
use june_screen::palette::Family;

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

/// Words on the stage, where they are, and how much of them shows.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    words: String,
    at: Rect,
    clip: Rect,
}

impl Seen {
    fn is_whole(&self) -> bool {
        self.clip.expand(1.0).contains_rect(self.at)
    }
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
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 720.0))),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut output = self
            .ctx
            .run_ui(input, |ui| self.stage.show(ui, self.tile, conversation));
        let root = &output.viewport_output[&ViewportId::ROOT];
        self.rest = root.repaint_delay.as_secs_f64();
        let mut seen = Vec::new();
        for clipped in std::mem::take(&mut output.shapes) {
            if let Shape::Text(text) = &clipped.shape {
                seen.push(Seen {
                    words: text.galley.text().to_owned(),
                    at: text.galley.rect.translate(text.pos.to_vec2()),
                    clip: clipped.clip_rect,
                });
            }
        }
        output.drop_without_applying_deltas();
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
        for pressed in [true, false] {
            let press = Event::PointerButton {
                pos: at,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            self.frame(conversation, vec![Event::PointerMoved(at), press]);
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

fn find<'a>(seen: &'a [Seen], words: &str) -> &'a Seen {
    let found = seen.iter().find(|seen| seen.words.contains(words));
    found.unwrap_or_else(|| panic!("{words:?} is not in {seen:#?}"))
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
