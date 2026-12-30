//! Frames of a window that is never opened, and the words seen in them.

use eframe::egui::accesskit::Role;
use eframe::egui::epaint::Shape;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    Context, DroppedFile, Event, Id, Modifiers, OutputCommand, PointerButton, Pos2, RawInput, Rect,
    Ui, Vec2, ViewportId,
};

const FIELDS: &str = "fields";

/// Words on the stage, where they are, and how much of them shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub words: String,
    /// The part of the words that a cut line still shows.
    pub shown: String,
    pub at: Rect,
    pub clip: Rect,
}

impl Seen {
    pub fn is_whole(&self) -> bool {
        self.clip.expand(1.0).contains_rect(self.at)
    }
}

/// One frame at `time`: what `draw` puts in it, and the seconds until it
/// wants the next one.
pub fn frame(
    ctx: &Context,
    time: f64,
    events: Vec<Event>,
    draw: impl FnMut(&mut Ui),
) -> (Vec<Seen>, f64) {
    let (seen, rest, _) = frame_with(ctx, time, events, draw);
    (seen, rest)
}

/// The same, with what the window asks of the system.
pub fn frame_with(
    ctx: &Context,
    time: f64,
    events: Vec<Event>,
    draw: impl FnMut(&mut Ui),
) -> (Vec<Seen>, f64, Vec<OutputCommand>) {
    frame_dropping(ctx, time, events, &[], draw)
}

/// A file as the system hands it to the window.
#[derive(Debug)]
struct Dropped(PathBuf);

impl DroppedFile for Dropped {
    fn path(&self) -> &Path {
        &self.0
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.0).map_err(|error| error.to_string())
    }
}

/// The same, with `files` dropped on the window.
pub fn frame_dropping(
    ctx: &Context,
    time: f64,
    events: Vec<Event>,
    files: &[PathBuf],
    mut draw: impl FnMut(&mut Ui),
) -> (Vec<Seen>, f64, Vec<OutputCommand>) {
    let files = files
        .iter()
        .map(|file| Arc::new(Dropped(file.clone())) as _);
    let input = RawInput {
        dropped_files: files.collect(),
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 720.0))),
        time: Some(time),
        events,
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| draw(ui));
    if let Some(tree) = output.platform_output.accesskit_update.take() {
        let typed = [
            Role::TextInput,
            Role::MultilineTextInput,
            Role::PasswordInput,
        ];
        let fields = tree.nodes.iter();
        let fields = fields.filter(|(_, node)| typed.contains(&node.role()));
        let names = fields.map(|(_, node)| {
            let by = node.labelled_by().first();
            let by = by.and_then(|by| tree.nodes.iter().find(|(id, _)| id == by));
            let by = by.and_then(|(_, node)| node.value().or(node.label()));
            node.label().or(by).unwrap_or_default().to_owned()
        });
        // The tree lists them in no order.
        let mut names: Vec<String> = names.collect();
        names.sort_unstable();
        ctx.data_mut(|data| data.insert_temp(Id::unique(FIELDS), names));
    }
    let root = &output.viewport_output[&ViewportId::ROOT];
    let rest = root.repaint_delay.as_secs_f64();
    let mut seen = Vec::new();
    for clipped in std::mem::take(&mut output.shapes) {
        if let Shape::Text(text) = &clipped.shape {
            seen.push(Seen {
                words: text.galley.text().to_owned(),
                shown: text.galley.rows.iter().map(|row| row.text()).collect(),
                at: text.galley.rect.translate(text.pos.to_vec2()),
                clip: clipped.clip_rect,
            });
        }
    }
    let asked = std::mem::take(&mut output.platform_output.commands);
    output.drop_without_applying_deltas();
    (seen, rest, asked)
}

/// The names a screen reader has for the fields of the last frame.
pub fn fields(ctx: &Context) -> Vec<String> {
    ctx.data(|data| data.get_temp(Id::unique(FIELDS)).unwrap_or_default())
}

/// The events of two frames that press the primary button at `at` and let
/// it go.
pub fn press(at: Pos2) -> [Vec<Event>; 2] {
    [true, false].map(|pressed| {
        let press = Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        vec![Event::PointerMoved(at), press]
    })
}

pub fn find<'a>(seen: &'a [Seen], words: &str) -> &'a Seen {
    let found = seen.iter().find(|seen| seen.words.contains(words));
    found.unwrap_or_else(|| panic!("{words:?} is not in {seen:#?}"))
}
