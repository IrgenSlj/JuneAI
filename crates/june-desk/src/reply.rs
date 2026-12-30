//! June's reply on the stage: each part of it laid out under the last, with
//! the lines of a list hanging from their mark.

use std::sync::Arc;

use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::{Galley, Pos2, Rect, Ui};
use june_screen::reply::{Kind, Part, Run, read};

use crate::ink::{BODY_LINE, GAP, Look, On, PAD, bold, lay_out, lay_out_job};

/// Between two lines of a list.
const CLOSE: f32 = 4.0;
/// From a list's mark to its words, and from a list to one within it.
const HANG: f32 = 22.0;

/// How far a plate's corners are rounded.
pub(crate) const PLATE: f32 = 6.0;

/// A reply laid out from its top left corner.
pub(crate) struct Laid {
    pub(crate) texts: Vec<(Pos2, Arc<Galley>)>,
    /// Behind code.
    pub(crate) plates: Vec<Rect>,
    pub(crate) height: f32,
}

/// Lays out `text`, which may still be coming, `width` wide.
pub(crate) fn lay(ui: &Ui, look: &Look, text: &str, live: bool, width: f32) -> Laid {
    let mut laid = Laid {
        texts: Vec::new(),
        plates: Vec::new(),
        height: 0.0,
    };
    let mut before = None;
    for part in read(text, live) {
        laid.height += match (before, &part.kind) {
            (None, _) => 0.0,
            (Some(true), Kind::Item { .. }) => CLOSE,
            _ => GAP,
        };
        before = Some(matches!(part.kind, Kind::Item { .. }));
        laid.add(ui, look, &part, width);
    }
    if laid.texts.is_empty() {
        // Only signs so far: a line stands ready for the words.
        laid.height = BODY_LINE;
    }
    laid
}

impl Laid {
    fn add(&mut self, ui: &Ui, look: &Look, part: &Part, width: f32) {
        let body = look.body(On::June);
        let (from, inside, end) = match &part.kind {
            Kind::Words | Kind::Head(_) => (0.0, 0.0, 0.0),
            Kind::Code => (PAD.x, PAD.y, PAD.x),
            Kind::Item { mark, depth } => {
                let from = f32::from(*depth) * HANG;
                let mark = lay_out(ui, mark, body.clone(), width, 1);
                // "10." is wider than a dot.
                let hang = HANG.max(mark.size().x + 8.0);
                self.texts.push((Pos2::new(from, self.height), mark));
                (from + hang, 0.0, 0.0)
            }
        };
        let base = match part.kind {
            Kind::Head(level) => look.head(level),
            _ => body,
        };
        let mut job = LayoutJob::default();
        for run in &part.runs {
            job.append(&run.text, 0.0, styled(look, &base, run));
        }
        let words = lay_out_job(ui, job, (width - from - end).max(HANG));
        let size = words.size();
        let at = Pos2::new(from, self.height + inside);
        self.texts.push((at, words));
        let below = at.y + size.y + inside;
        if part.kind == Kind::Code {
            let plate = Rect::from_min_max(Pos2::new(0.0, self.height), Pos2::new(width, below));
            self.plates.push(plate);
        }
        self.height = below;
    }
}

fn styled(look: &Look, base: &TextFormat, run: &Run) -> TextFormat {
    let mut format = base.clone();
    if run.style.code {
        format = look.code(On::June, base.line_height);
    } else if run.style.bold {
        format.font_id.family = bold();
    }
    format.italics = run.style.slanted;
    format
}
