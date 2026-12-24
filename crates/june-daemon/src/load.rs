//! What June's work takes of this computer. A model that runs here fills its
//! memory and keeps its processor busy, so one task at a time uses one, and
//! June holds one model of hers in memory.

use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::{OwnedMutexGuard, watch};

#[derive(Default)]
pub(crate) struct Load {
    turn: Arc<tokio::sync::Mutex<()>>,
    /// The model June loaded last and the address she loaded it at. One that
    /// another program loaded is not hers to free.
    hers: Mutex<Option<(String, String)>>,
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
        let hers = self.hers.lock().unwrap_or_else(PoisonError::into_inner);
        let (at, name) = hers.as_ref()?;
        (at == base && name != model).then(|| name.clone())
    }

    pub fn loaded(&self, base: &str, model: &str) {
        let mut hers = self.hers.lock().unwrap_or_else(PoisonError::into_inner);
        *hers = Some((base.to_owned(), model.to_owned()));
    }
}
