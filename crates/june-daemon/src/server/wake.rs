//! The routine wake loop. Each wake reads the wall clock and starts every
//! routine whose slot is open through the shared task path, then sleeps
//! until the next launch window opens, a minute at most. A sleep decides
//! only when to look again: after a suspend or a clock change the next wake
//! starts a slot only while its window is still open, and never one already
//! claimed.

use std::sync::Arc;

use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::App;
use crate::clock::Clock;
use crate::tasks;

/// The longest sleep: after a suspend, a slot starts at most this late.
const CHUNK_MS: i64 = 60_000;

pub(super) struct WakeLoop {
    stop: Arc<Notify>,
    task: JoinHandle<()>,
}

impl WakeLoop {
    /// The loop for the catalog's routines; none when it holds no routine.
    pub(super) fn spawn(app: Arc<App>, clock: Arc<dyn Clock>) -> Option<Self> {
        app.chat.catalog.routines().next()?;
        let stop = Arc::new(Notify::new());
        let stopped = Arc::clone(&stop);
        let task = tokio::spawn(async move {
            loop {
                app.wake(clock.now_ms()).await;
                let now = clock.now_ms();
                let next = app
                    .chat
                    .catalog
                    .routines()
                    .filter_map(|routine| routine.next(now))
                    .min();
                let wait = next.map_or(CHUNK_MS, |at| (at - now).clamp(1, CHUNK_MS));
                tokio::select! {
                    () = stopped.notified() => break,
                    () = clock.sleep(wait.unsigned_abs()) => {}
                }
            }
        });
        Some(Self { stop, task })
    }

    /// Returns once the loop has stopped; it starts no task after that.
    pub(super) async fn stop(self) {
        self.stop.notify_one();
        let _ = self.task.await;
    }

    pub(super) fn abort(&self) {
        self.task.abort();
    }
}

impl App {
    /// Starts each routine whose slot is open at `now_ms` in the vault
    /// served now.
    async fn wake(&self, now_ms: i64) {
        let Some(root) = self.vault.get() else {
            return;
        };
        for routine in self.chat.catalog.routines() {
            let Some(slot) = routine.due(now_ms) else {
                continue;
            };
            // An erasure waits from the fence check through the claim.
            let _admitted = self.erasing.read().await;
            let running = Arc::clone(&self.running);
            let hub = Arc::clone(&self.live);
            let woken = tasks::wake(&self.chat, running, hub, root.clone(), routine, slot).await;
            if let Err(error) = woken {
                crate::note!("june: routine {} did not start: {error}", routine.id);
            }
        }
    }
}
