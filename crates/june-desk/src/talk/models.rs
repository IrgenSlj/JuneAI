//! What can answer the person, read from the daemon while it shows, and the
//! one they choose.

use june_screen::models::Offers;
use june_screen::page;

use super::{Drawer, Model, Phase, Talk, Told};
use crate::link::http;

/// What the models drawer holds.
#[derive(Debug, Default)]
pub struct Models {
    /// What the last reading gave, or why it gave nothing.
    pub read: Option<Result<Offers, String>>,
    reading: bool,
}

impl Talk {
    /// What can answer, while it shows in place of the conversation.
    pub fn models(&self) -> Option<&Models> {
        match &self.drawer {
            Some(Drawer::Models(models)) => Some(models),
            _ => None,
        }
    }

    /// Whether the drawer can open: June has the folder it keeps its record
    /// in, without which it asks nobody.
    pub fn can_open_models(&self) -> bool {
        matches!(self.phase, Phase::Ready(_) | Phase::NeedsModel)
    }

    pub fn open_models(&mut self) {
        if self.can_open_models() {
            self.drawer = Some(Drawer::Models(Models::default()));
            self.look_again();
        }
    }

    /// Reads the open drawer's list once more, one reading at a time. What
    /// it holds stays until then.
    pub fn look_again(&mut self) {
        match &mut self.drawer {
            Some(Drawer::Models(models)) if !models.reading => models.reading = true,
            _ => return,
        }
        self.line.run(
            |why| Told::Models(Err(why)),
            |at, tell| {
                let infos = http::call(at, "/api/providers", None)?;
                tell(Told::Models(Ok(Offers::read(&infos))));
                Ok(())
            },
        );
    }

    pub(super) fn offered(&mut self, read: Result<Offers, String>) {
        if let Some(Drawer::Models(models)) = &mut self.drawer {
            *models = Models {
                read: Some(read),
                reading: false,
            };
        }
    }

    /// Whether another model may answer now. One that is at work stays until
    /// it is done, so that the desk says truly where the words go.
    pub fn can_choose(&self) -> bool {
        self.can_open_models() && !self.is_sending() && !page::is_running(&self.conversation)
    }

    /// Has `model` answer from the next message on. June remembers it once it
    /// has been asked.
    pub fn choose(&mut self, model: Model) {
        if self.can_choose() {
            self.asked = Some(model.choice.clone());
            self.phase = Phase::Ready(model);
            self.drawer = None;
            self.note = None;
        }
    }
}
