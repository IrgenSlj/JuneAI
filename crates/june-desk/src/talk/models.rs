//! What can answer the person, read from the daemon while it shows, the one
//! they choose, and the keys it takes.

use std::sync::{Arc, PoisonError};

use june_screen::models::Offers;
use june_screen::page;

use super::{Drawer, Model, Phase, Talk, Told, Tools};
use crate::link::http::{self, CallError};
use crate::link::key;

/// What the settings hold of the models. Without `Debug`, as it may hold a key.
#[derive(Default)]
pub struct Models {
    /// They come before the other settings: the person asked for them.
    pub first: bool,
    /// What the last reading gave, or why it gave nothing.
    pub read: Option<Result<Offers, String>>,
    reading: bool,
    /// The change to a key the person is about to make, and at which
    /// provider.
    pub change: Option<(String, Change)>,
    /// The provider whose key changes now.
    pub changing: Option<String>,
    /// What came of the last change, and at which provider.
    pub said: Option<(String, String)>,
    /// The programs the person added.
    pub tools: Tools,
}

/// A change to a provider's key.
pub enum Change {
    /// Keep this one, as far as it is typed.
    Keep(String),
    Remove,
}

impl Talk {
    /// What can answer, while it shows in place of the conversation.
    pub fn models(&self) -> Option<&Models> {
        match &self.drawer {
            Some(Drawer::Settings(models)) => Some(models),
            _ => None,
        }
    }

    /// Whether the settings can open: June has the folder it keeps its record
    /// in, without which it asks nobody.
    pub fn can_open_settings(&self) -> bool {
        matches!(
            self.phase,
            Phase::Ready(_) | Phase::Waits(..) | Phase::NeedsModel
        )
    }

    pub fn open_settings(&mut self) {
        self.open_at(false);
    }

    /// Opens the settings with the models first.
    pub fn open_models(&mut self) {
        self.open_at(true);
    }

    fn open_at(&mut self, first: bool) {
        if self.can_open_settings() {
            self.drawer = Some(Drawer::Settings(Box::new(Models {
                first,
                ..Models::default()
            })));
            self.look_again();
            self.look_at_fetch();
            self.look_at_tools();
            self.look_at_background();
            // June may have changed one on the person's word.
            self.look_at_settings();
        }
    }

    /// Reads the open drawer's list once more, one reading at a time. What
    /// it holds stays until then.
    pub fn look_again(&mut self) {
        match &mut self.drawer {
            Some(Drawer::Settings(models)) if !models.reading => models.reading = true,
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
        if let Some(Drawer::Settings(models)) = &mut self.drawer {
            models.read = Some(read);
            models.reading = false;
        }
    }

    /// Makes the change to a key that the drawer holds, through the program
    /// `june`. A key it keeps is tried at once, by asking the provider for
    /// its models: what is wrong with it shows here, not at a message.
    pub fn change_key(&mut self) {
        let can = self.can_choose();
        let Some(Drawer::Settings(models)) = self.drawer.as_mut().filter(|_| can) else {
            return;
        };
        let Some((route, change)) = models.change.take() else {
            return;
        };
        models.changing = Some(route.clone());
        models.said = None;
        let (failed, daemon) = (route.clone(), Arc::clone(&self.line.daemon));
        let told = |route, said, gone| Told::Key { route, said, gone };
        self.line.run(
            move |why| told(failed, why, false),
            move |at, tell| {
                let june = daemon
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .program();
                let done = match &change {
                    Change::Keep(typed) => key::keep(&june, &route, typed.trim()),
                    Change::Remove => key::remove(&june, &route),
                };
                let kept = done.is_ok() && matches!(change, Change::Keep(_));
                let gone = done.is_ok() && !kept;
                let mut said = done.unwrap_or_else(|why| why);
                if kept {
                    let path = format!("/api/providers/{route}/models");
                    if let Err(CallError::Refused(_, why)) = http::call(at, &path, None) {
                        said = format!("{said} {why}");
                    }
                }
                tell(told(route, said, gone));
                Ok(())
            },
        );
    }

    pub(super) fn keyed(&mut self, route: String, said: String, gone: bool) {
        if gone && matches!(&self.phase, Phase::Ready(model) if model.choice.route == route) {
            self.asked = None;
            self.phase = Phase::NeedsModel;
        }
        match &mut self.drawer {
            Some(Drawer::Settings(models)) => {
                models.changing = None;
                models.said = Some((route, said));
                // One that runs may have looked for the key before.
                models.reading = false;
                self.look_again();
            }
            // They left the drawer meanwhile.
            _ => self.note = Some(said),
        }
    }

    /// Whether another model may answer now. One that is at work stays until
    /// it is done, so that the desk says truly where the words go.
    pub fn can_choose(&self) -> bool {
        self.can_open_settings() && !self.is_sending() && !page::is_running(&self.conversation)
    }

    /// Has `model` answer from the next message on. June remembers it once it
    /// has been asked.
    pub fn choose(&mut self, model: Model) {
        if self.can_choose() {
            self.asked = Some(model.choice.clone());
            self.phase = Phase::Ready(model);
            self.drawer = None;
            self.note = None;
            self.answer_kept();
        }
    }
}
