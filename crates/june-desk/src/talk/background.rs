//! Running in the background, without which June keeps no time once the
//! window is closed. June asks for it at the person's first reminder, and
//! only a press switches it. An update leaves the old June running there: June
//! says so as the window opens, and one press replaces it.

use std::sync::{Mutex, PoisonError};

use june_screen::page;
use serde_json::Value;

use super::{Talk, Told};
use crate::link::background::{self, Runs};
use crate::link::daemon::Daemon;
use crate::turn::{Act, Turn};

const ASKS: &str = "I keep a reminder's time only while I run, and I stop when you close this window. I can run in the background instead, from login to logout. I cannot send a notification yet: a reminder whose time comes while the window is closed waits here until you open it.";
const DONE: &str = "I run in the background now, from login to logout, also with this window closed. To switch that off, press the line with my name at the foot of this window.";
const OLDER: &str = "The June in the background is still the one from before the last update. One press replaces it with the new one.";
const NEW: &str = "The June in the background is the new one now.";

/// What the window knows of it.
#[derive(Debug, Default)]
pub(super) struct Background {
    /// How June stands there; `None` until it is known, and where June
    /// cannot.
    runs: Option<Runs>,
    /// The program looks or switches now.
    busy: bool,
    asked: bool,
    /// June has said that the one there is older.
    told_older: bool,
    says: Option<Says>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    Asks,
    Done,
    Older,
    New,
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
    /// How June stands in the background, and whether a press can change
    /// that now. `None` where it is not known.
    pub fn background(&self) -> Option<(Runs, bool)> {
        self.background
            .runs
            .map(|runs| (runs, !self.background.busy))
    }

    /// Whether the program looks or switches now.
    pub fn is_asking_of_background(&self) -> bool {
        self.background.busy
    }

    /// Asks once, if `details` of a result say that June needs it.
    pub(super) fn need_background(&mut self, details: &Value) {
        if details["offer"] == "background" && !self.background.asked {
            self.background.asked = true;
            self.background.says.get_or_insert(Says::Asks);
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
        let told = move |runs| Told::Background { runs, turn };
        self.line.run(
            move |why| told(Err(why)),
            move |_, tell| {
                let (june, config) = {
                    let daemon = daemon.lock().unwrap_or_else(PoisonError::into_inner);
                    (daemon.program(), daemon.config().to_owned())
                };
                tell(told(match turn {
                    None => background::look(&june, &config),
                    Some(on) => background::switch(&june, &config, on).map(|()| match on {
                        true => Runs::On,
                        false => Runs::Off,
                    }),
                }));
                Ok(())
            },
        );
    }

    pub(super) fn hear_background(&mut self, runs: Result<Runs, String>, turn: Option<bool>) {
        self.background.busy = false;
        match (runs, turn) {
            (Err(why), Some(_)) => {
                self.note = Some(why);
                // It may have failed halfway.
                self.look_at_background();
            }
            (runs, turn) => {
                let state = &mut self.background;
                state.runs = runs.ok().or(state.runs);
                if turn == Some(true) {
                    state.says = state.says.map(|says| match says {
                        Says::Older | Says::New => Says::New,
                        Says::Asks | Says::Done => Says::Done,
                    });
                }
            }
        }
    }

    /// The June that serves this window runs in the background and is older.
    pub(super) fn hear_older(&mut self) {
        self.background.runs = Some(Runs::Older);
        if !std::mem::replace(&mut self.background.told_older, true) {
            self.background.says = Some(Says::Older);
        }
    }

    /// What June says of it once its answer is there.
    pub(super) fn background_turn(&self) -> Option<Turn> {
        let state = &self.background;
        let (words, act) = match (state.says?, state.runs?) {
            (Says::Asks, Runs::Off) => (ASKS, Some(Act::RunInBackground)),
            (Says::Older, Runs::Older) => (OLDER, Some(Act::StartAgain)),
            (Says::Done, Runs::On) => (DONE, None),
            (Says::New, Runs::On) => (NEW, None),
            _ => return None,
        };
        let acts = act.filter(|_| !state.busy).into_iter().collect();
        let words = words.to_owned();
        (!page::is_running(&self.conversation)).then_some(Turn { words, acts })
    }
}

/// Whether the running June is an older one in the background. The one this
/// window started cannot be, so nothing is asked of it.
pub(super) fn is_older(daemon: &Mutex<Daemon>) -> bool {
    let (june, config) = {
        let mut daemon = daemon.lock().unwrap_or_else(PoisonError::into_inner);
        if daemon.is_ours() {
            return false;
        }
        (daemon.program(), daemon.config().to_owned())
    };
    background::look(&june, &config) == Ok(Runs::Older)
}
