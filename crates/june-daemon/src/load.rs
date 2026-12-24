//! What June's work takes of this computer. A model that runs here fills its
//! memory and keeps its processor busy, so one task at a time uses one, and
//! June holds one model of hers in memory.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::{OwnedMutexGuard, watch};

#[derive(Default)]
pub(crate) struct Load {
    turn: Arc<tokio::sync::Mutex<()>>,
    /// The model June loaded last and the address she loaded it at. One that
    /// another program loaded is not hers to free.
    hers: Mutex<Option<(String, String)>>,
    /// The addresses and models that were found to fit.
    fit: Mutex<HashSet<(String, String)>>,
}

/// Held by the task whose turn it is.
pub(crate) type Turn = OwnedMutexGuard<()>;

impl Load {
    /// The turn, once the tasks before have ended; none when `interrupt`
    /// turns on first.
    pub async fn turn(&self, mut interrupt: watch::Receiver<bool>) -> Option<Turn> {
        tokio::select! {
            biased;
            Ok(_) = interrupt.wait_for(|on| *on) => None,
            turn = Arc::clone(&self.turn).lock_owned() => Some(turn),
        }
    }

    /// Whether a task has the turn now.
    pub fn is_taken(&self) -> bool {
        self.turn.try_lock().is_err()
    }

    /// The model June loaded at `base`, if it is another than `model`.
    pub fn before(&self, base: &str, model: &str) -> Option<String> {
        let hers = held(&self.hers);
        let (at, name) = hers.as_ref()?;
        (at == base && name != model).then(|| name.clone())
    }

    /// The model June loaded at `base`, which she is about to free.
    pub fn take(&self, base: &str) -> Option<String> {
        let hers = held(&self.hers).take_if(|(at, _)| at == base);
        hers.map(|(_, name)| name)
    }

    pub fn loaded(&self, base: &str, model: &str) {
        *held(&self.hers) = Some((base.to_owned(), model.to_owned()));
    }

    pub fn is_known_to_fit(&self, base: &str, model: &str) -> bool {
        held(&self.fit).contains(&(base.to_owned(), model.to_owned()))
    }

    pub fn fits(&self, base: &str, model: &str) {
        held(&self.fit).insert((base.to_owned(), model.to_owned()));
    }
}

fn held<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}
