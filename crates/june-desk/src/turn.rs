//! June's own turn: words that June's code says, not a model, when June needs
//! something of the person, with a button for each thing one press can do. It
//! is shown and never saved, and it goes once the need is met.

use std::sync::Arc;

use eframe::egui::{Galley, Id, Pos2, Rect, Ui, Vec2};

use crate::ink::{Button, CARD_RADIUS, GAP, Look, On, PAD, Weight, colour, lay_out};

/// What one press can do about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// Keep the vault in the folder that the words name.
    UseFolder,
    ChooseModel,
    AddKey,
    OpenOllama,
    LookAgain,
    RunInBackground,
    /// Replace an older June in the background.
    StartAgain,
    /// Let no other account on this computer into June's folders.
    CloseFolders,
}

impl Act {
    pub(crate) fn words(self) -> &'static str {
        match self {
            Act::UseFolder => "Use this folder",
            Act::ChooseModel => "Choose a model",
            Act::AddKey => "Add your key",
            Act::OpenOllama => "Open Ollama",
            Act::LookAgain => "Look again",
            Act::RunInBackground => "Run in the background",
            Act::StartAgain => "Start it again",
            Act::CloseFolders => "Close it to them",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub words: String,
    /// The first is the one June suggests; none while June is at it.
    pub acts: Vec<Act>,
}

/// A turn laid out in a card.
pub(crate) struct Card {
    words: Arc<Galley>,
    acts: Vec<(Act, Button)>,
    size: Vec2,
}

impl Card {
    pub(crate) fn new(ui: &Ui, look: &Look, turn: &Turn, width: f32) -> Self {
        let wrap = width - 2.0 * PAD.x;
        let words = lay_out(ui, &turn.words, look.body(On::June), wrap, usize::MAX);
        let weights = std::iter::once(Weight::Filled).chain(std::iter::repeat(Weight::Outlined));
        let button =
            |(act, weight): (&Act, _)| (*act, Button::new(ui, look, On::June, weight, act.words()));
        let buttons = match turn.acts.is_empty() {
            true => 0.0,
            false => GAP + Button::HEIGHT,
        };
        let height = words.size().y + buttons + 2.0 * PAD.y;
        Self {
            words,
            acts: turn.acts.iter().zip(weights).map(button).collect(),
            size: Vec2::new(width, height),
        }
    }

    pub(crate) fn height(&self) -> f32 {
        self.size.y
    }

    /// Draws it with its top left corner at `at`; the act that is pressed.
    pub(crate) fn show(self, ui: &Ui, look: &Look, at: Pos2) -> Option<Act> {
        let card = Rect::from_min_size(at, self.size);
        let painter = ui.painter();
        painter.rect_filled(card, CARD_RADIUS, colour(look.june));
        painter.galley(card.min + PAD, self.words, look.ink[On::June as usize]);
        let mut at = card.left_bottom() + Vec2::new(PAD.x, -PAD.y - Button::HEIGHT);
        let mut pressed = None;
        for (act, button) in self.acts {
            let wide = button.size().x;
            if button.show(ui, Id::unique(act.words()), at) {
                pressed = Some(act);
            }
            at.x += wide + GAP;
        }
        pressed
    }
}
