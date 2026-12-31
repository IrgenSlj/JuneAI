//! What the words on the stage share: a family's colours and type, the
//! column they run in, and the buttons.

use std::sync::Arc;

use eframe::egui::text::{LayoutJob, TextFormat, TextWrapping};
use eframe::egui::{
    Color32, CursorIcon, FontFamily, FontId, Frame, Galley, Id, Pos2, Rect, Response, Role, Sense,
    Stroke, StrokeKind, TextBuffer, TextEdit, Ui, UiBuilder, Vec2, WidgetInfo,
};
use june_screen::colour::Rgb;
use june_screen::palette::{self, Family, Kind, Meaning, Surface};

use crate::fonts::BOLD;

/// The widest a line of text runs, in points: about 75 letters.
const MEASURE: f32 = 640.0;
pub(crate) const CARD_RADIUS: u8 = 12;
/// Inside a card, and between a card and the tile's edge.
pub(crate) const PAD: Vec2 = Vec2::new(16.0, 12.0);
pub(crate) const GAP: f32 = 12.0;

const BODY: f32 = 16.0;
pub(crate) const BODY_LINE: f32 = 24.0;
const ASIDE: f32 = 14.0;
const ASIDE_LINE: f32 = 21.0;
const SMALL: f32 = 13.0;
pub(crate) const SMALL_LINE: f32 = 19.0;
const LABEL: f32 = 11.0;
const TRACKING: f32 = 1.6;
/// Inside a button, and inside a small one.
const PRESS: Vec2 = Vec2::new(14.0, 5.0);
const PRESS_SMALL: Vec2 = Vec2::new(7.0, 3.0);

/// A family's colours for the conversation, worked out once.
#[derive(Clone, Debug)]
pub struct Look {
    pub(crate) tile: Rgb,
    pub(crate) you: Rgb,
    pub(crate) june: Rgb,
    pub(crate) held: Rgb,
    pub(crate) family: Family,
    pub(crate) ink: [Color32; 4],
    pub(crate) faint: [Color32; 4],
    pub(crate) now: Color32,
    pub(crate) done: Color32,
    pub(crate) failed: Color32,
    /// The words and the outline of a button that ends something.
    ends: Color32,
    pub(crate) held_edge: Color32,
}

/// The surface a text sits on, as a place in [`Look`]'s inks.
#[derive(Clone, Copy, Debug)]
pub(crate) enum On {
    Tile,
    You,
    June,
    Held,
}

impl Look {
    pub fn new(family: Family) -> Self {
        let tile = family.surface(Surface::Conversation).rgb;
        let you = family.surface(Surface::You).rgb;
        let june = family.surface(Surface::June).rgb;
        let held = family.held_card_on(tile);
        let on = [tile, you, june, held];
        let mark = |meaning| colour(family.meaning_on(meaning, tile, Kind::Graphic));
        Self {
            tile,
            you,
            june,
            held,
            family,
            ink: on.map(|on| colour(family.ink_on(on))),
            faint: on.map(|on| colour(family.ink2_on(on))),
            now: mark(Meaning::Now),
            done: mark(Meaning::Cool),
            failed: mark(Meaning::Accent2),
            ends: colour(palette::fit_lightness(ENDS.oklab(), tile, Kind::Text.ratio()).rgb()),
            held_edge: mark(Meaning::Held),
        }
    }

    pub(crate) fn body(&self, on: On) -> TextFormat {
        format(
            FontFamily::Proportional,
            BODY,
            BODY_LINE,
            self.ink[on as usize],
        )
    }

    /// A heading of this level, 1 the largest.
    pub(crate) fn head(&self, level: u8) -> TextFormat {
        let (size, line) = match level {
            1 => (20.0, 28.0),
            2 => (18.0, 26.0),
            _ => (BODY, BODY_LINE),
        };
        format(bold(), size, line, self.ink[On::June as usize])
    }

    /// Code among words whose lines are `line` high.
    pub(crate) fn code(&self, on: On, line: Option<f32>) -> TextFormat {
        TextFormat {
            line_height: line,
            ..format(
                FontFamily::Monospace,
                ASIDE,
                ASIDE_LINE,
                self.ink[on as usize],
            )
        }
    }

    pub(crate) fn small(&self, on: On) -> TextFormat {
        format(
            FontFamily::Monospace,
            SMALL,
            SMALL_LINE,
            self.faint[on as usize],
        )
    }

    pub(crate) fn surface(&self, on: On) -> Rgb {
        match on {
            On::Tile => self.tile,
            On::You => self.you,
            On::June => self.june,
            On::Held => self.held,
        }
    }

    /// What June thought: words to read, but not said to the person.
    pub(crate) fn aside(&self) -> TextFormat {
        format(FontFamily::Proportional, ASIDE, ASIDE_LINE, self.faint[0])
    }

    pub(crate) fn label(&self, on: On) -> TextFormat {
        TextFormat {
            extra_letter_spacing: TRACKING,
            ..format(
                FontFamily::Monospace,
                LABEL,
                SMALL_LINE,
                self.faint[on as usize],
            )
        }
    }
}

/// The heavy face, which [`install`](crate::fonts::install) names.
pub(crate) fn bold() -> FontFamily {
    FontFamily::Name(BOLD.into())
}

/// Where the column of words runs in a tile that spans `from` to `to`: its
/// left edge and its width.
pub(crate) fn column(from: f32, to: f32) -> (f32, f32) {
    let width = (to - from - 2.0 * PAD.x).min(MEASURE);
    (from + (to - from - width) / 2.0, width)
}

/// The red of a button that ends something, before it is fitted to its tile.
const ENDS: Rgb = Rgb::hex(0xE5_3E_3E);

/// How much a button calls for a press.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Weight {
    Filled,
    Outlined,
    /// It ends what someone else may do here: outlined, in red.
    Ends,
    /// Outlined, in the small letters of the line under the field.
    Small,
    /// Bare words.
    Quiet,
    /// It cannot be pressed now.
    Off,
}

/// Between a button's words and its edge.
fn inside(weight: Weight) -> Vec2 {
    match weight {
        Weight::Quiet => Vec2::ZERO,
        Weight::Small => PRESS_SMALL,
        _ => PRESS,
    }
}

/// A button with words on it, laid out.
pub(crate) struct Button {
    words: Arc<Galley>,
    weight: Weight,
    /// Its fill, if any, and its outline.
    fill: Color32,
    edge: Stroke,
    ink: Color32,
    ring: Color32,
}

impl Button {
    /// Of any but a quiet or a small one.
    pub(crate) const HEIGHT: f32 = ASIDE_LINE + 2.0 * PRESS.y;
    pub(crate) const SMALL_HEIGHT: f32 = SMALL_LINE + 2.0 * PRESS_SMALL.y;

    pub(crate) fn new(ui: &Ui, look: &Look, on: On, weight: Weight, words: &str) -> Self {
        Self::within(ui, look, on, weight, words, f32::INFINITY)
    }

    /// One at most `width` wide, whose words are cut to fit.
    pub(crate) fn within(
        ui: &Ui,
        look: &Look,
        on: On,
        weight: Weight,
        words: &str,
        width: f32,
    ) -> Self {
        let (ink, faint) = (look.ink[on as usize], look.faint[on as usize]);
        let clear = Color32::TRANSPARENT;
        let (fill, edge, ink) = match weight {
            Weight::Filled => (ink, Stroke::NONE, colour(look.surface(on))),
            Weight::Outlined | Weight::Small => (clear, Stroke::new(1.0, faint), ink),
            Weight::Ends => (clear, Stroke::new(1.0, look.ends), look.ends),
            Weight::Quiet => (clear, Stroke::NONE, faint),
            Weight::Off => (clear, Stroke::new(1.0, faint.gamma_multiply(0.5)), faint),
        };
        let format = match weight {
            Weight::Quiet => look.small(on),
            Weight::Small => TextFormat {
                color: ink,
                ..look.small(on)
            },
            _ => format(FontFamily::Proportional, ASIDE, ASIDE_LINE, ink),
        };
        Self {
            words: lay_out(ui, words, format, width - 2.0 * inside(weight).x, 1),
            weight,
            fill,
            edge,
            ink,
            ring: look.now,
        }
    }

    pub(crate) fn size(&self) -> Vec2 {
        self.words.size() + 2.0 * inside(self.weight)
    }

    /// Draws it with its top left corner at `at`; true when it is pressed.
    pub(crate) fn show(self, ui: &Ui, id: Id, at: Pos2) -> bool {
        let body = Rect::from_min_size(at, self.size());
        let radius = body.height() / 2.0;
        let painter = ui.painter();
        painter.rect(body, radius, self.fill, self.edge, StrokeKind::Inside);
        let words = body.center() - self.words.size() / 2.0;
        let name = self.words.text().to_owned();
        painter.galley(words, self.words, self.ink);
        let live = self.weight != Weight::Off;
        let sense = if live { Sense::click() } else { Sense::hover() };
        let press = ui.interact(body, id, sense);
        press.widget_info(|| WidgetInfo::labeled(Role::Button, live, &name));
        if !live {
            return false;
        }
        if press.has_focus() {
            let ring = Stroke::new(2.0, self.ring);
            painter.rect_stroke(body.expand(3.0), radius + 3.0, ring, StrokeKind::Inside);
        }
        press.on_hover_cursor(CursorIcon::PointingHand).clicked()
    }
}

/// The person's words, for a card at the right of a column `width` wide.
pub(crate) fn yours(ui: &Ui, look: &Look, text: &str, width: f32, rows: usize) -> Arc<Galley> {
    let wrap = width * 0.85 - 2.0 * PAD.x;
    lay_out(ui, text, look.body(On::You), wrap, rows)
}

/// What the outline of a field in a card leaves around its words.
const FIELD_ROOM: Vec2 = Vec2::new(10.0, 6.0);
const FIELD_RADIUS: u8 = 8;

/// How high a field in a card is that holds `text` and is `width` wide.
pub(crate) fn field_height(ui: &Ui, text: &str, format: &TextFormat, width: f32) -> f32 {
    let wrap = width - 2.0 * FIELD_ROOM.x;
    let words = lay_out(ui, text, format.clone(), wrap, usize::MAX);
    // An empty last line is a line too.
    let more = if text.ends_with('\n') { BODY_LINE } else { 0.0 };
    (words.size().y + more).max(BODY_LINE) + 2.0 * FIELD_ROOM.y
}

/// The field `id` in a card: `text` in `format`, with an outline of `edge`
/// at `at`.
pub(crate) fn field(
    ui: &mut Ui,
    id: Id,
    at: Rect,
    text: &mut String,
    format: &TextFormat,
    edge: Color32,
) -> Response {
    let edge = Stroke::new(1.0, edge);
    ui.painter()
        .rect_stroke(at, FIELD_RADIUS, edge, StrokeKind::Inside);
    let at = at.shrink2(FIELD_ROOM);
    let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
    caret(&mut ui, format.color);
    let mut lay = |ui: &Ui, text: &dyn TextBuffer, wrap: f32| {
        lay_out(ui, text.as_str(), format.clone(), wrap, usize::MAX)
    };
    ui.add(
        TextEdit::multiline(text)
            .id(id)
            .layouter(&mut lay)
            .frame(Frame::NONE)
            .margin(Vec2::ZERO)
            .desired_rows(1)
            .desired_width(at.width()),
    )
}

/// A caret in `ink` that stands still: a blink would keep the desk drawing
/// for as long as a field has the keys.
pub(crate) fn caret(ui: &mut Ui, ink: Color32) {
    let caret = &mut ui.visuals_mut().text_cursor;
    caret.blink = false;
    caret.stroke = Stroke::new(1.5, ink);
}

pub(crate) fn lay_out(
    ui: &Ui,
    text: &str,
    format: TextFormat,
    width: f32,
    rows: usize,
) -> Arc<Galley> {
    let mut job = LayoutJob::single_section(text.to_owned(), format);
    job.wrap = TextWrapping {
        max_width: width,
        max_rows: rows,
        // One row that is cut ends within a word, not before it.
        break_anywhere: rows == 1,
        ..Default::default()
    };
    ui.ctx().fonts_mut(|fonts| fonts.layout_job(job))
}

/// The same for words in more than one style.
pub(crate) fn lay_out_job(ui: &Ui, mut job: LayoutJob, width: f32) -> Arc<Galley> {
    job.wrap = TextWrapping::wrap_at_width(width);
    ui.ctx().fonts_mut(|fonts| fonts.layout_job(job))
}

fn format(family: FontFamily, size: f32, line: f32, color: Color32) -> TextFormat {
    TextFormat {
        font_id: FontId::new(size, family),
        line_height: Some(line),
        color,
        ..Default::default()
    }
}

pub fn colour(c: Rgb) -> Color32 {
    let [r, g, b] = c.0;
    Color32::from_rgb(r, g, b)
}
