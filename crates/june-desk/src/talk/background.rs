//! Running in the background, without which June keeps no time once the
//! window is closed. June asks for it at the person's first reminder, and
//! only a press switches it.

use std::sync::PoisonError;

use june_screen::page;
use serde_json::Value;

use super::{Talk, Told};
use crate::link::background;
use crate::turn::{Act, Turn};

const ASKS: &str = "I keep a reminder's time only while I run, and I stop when you close this window. I can run in the background instead, from login to logout. I cannot send a notification yet: a reminder whose time comes while the window is closed waits here until you open it.";
const DONE: &str = "I run in the background now, from login to logout, also with this window closed. To switch that off, press the line with my name at the foot of this window.";

/// What the window knows of it.
#[derive(Debug, Default)]
pub(super) struct Background {
    /// Whether June runs there; `None` until it is known, and where June
    /// cannot.
    on: Option<bool>,
    /// The program looks or switches now.
    busy: bool,
    asked: bool,
    says: Option<Says>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    Asks,
    Done,
}

impl Background {
    /// The person has gone on. What they pressed and have not heard of yet
    /// stays.
    pub(super) fn quiet(&mut self) {
        if !self.busy {
            self.says = None;
        }
    }
}

impl Talk {
    /// Whether June runs in the background, and whether a press can change
    /// that now. `None` where it is not known.
    pub fn background(&self) -> Option<(bool, bool)> {
        self.background.on.map(|on| (on, !self.background.busy))
    }

    /// Whether the program looks or switches now.
    pub fn is_asking_of_background(&self) -> bool {
        self.background.busy
    }

    /// Asks once, if `details` of a result say that June needs it.
    pub(super) fn need_background(&mut self, details: &Value) {
        if details["offer"] == "background" && !self.background.asked {
            self.background.asked = true;
            self.background.says = Some(Says::Asks);
            self.look_at_background();
        }
    }

    pub(super) fn look_at_background(&mut self) {
        self.run_background(None);
    }

    /// Has June run in the background, or no longer.
    pub fn switch_background(&mut self, on: bool) {
        self.note = None;
        self.run_background(Some(on));
    }

    fn run_background(&mut self, turn: Option<bool>) {
        if std::mem::replace(&mut self.background.busy, true) {
            return;
        }
        let daemon = self.line.daemon.clone();
        let told = move |on| Told::Background { on, turn };
        self.line.run(
            move |why| told(Err(why)),
            move |_, tell| {
                let (june, config) = {
                    let daemon = daemon.lock().unwrap_or_else(PoisonError::into_inner);
                    (daemon.program(), daemon.config().to_owned())
                };
                tell(told(match turn {
                    None => background::is_on(&june),
                    Some(on) => background::switch(&june, &config, on).map(|()| on),
                }));
                Ok(())
            },
        );
    }

    pub(super) fn hear_background(&mut self, on: Result<bool, String>, turn: Option<bool>) {
        self.background.busy = false;
        match (on, turn) {
            (Err(why), Some(_)) => {
                self.note = Some(why);
                // It may have failed halfway.
                self.look_at_background();
            }
            (on, turn) => {
                self.background.on = on.ok().or(self.background.on);
                if turn == Some(true) && self.background.says.is_some() {
                    self.background.says = Some(Says::Done);
                }
            }
        }
    }

    /// What June says of it once its answer is there.
    pub(super) fn background_turn(&self) -> Option<Turn> {
        let state = &self.background;
        let (words, acts) = match (state.says?, state.on?) {
            (Says::Asks, false) if state.busy => (ASKS, Vec::new()),
            (Says::Asks, false) => (ASKS, vec![Act::RunInBackground]),
            (Says::Done, true) => (DONE, Vec::new()),
            _ => return None,
        };
        let words = words.to_owned();
        (!page::is_running(&self.conversation)).then_some(Turn { words, acts })
    }
}
