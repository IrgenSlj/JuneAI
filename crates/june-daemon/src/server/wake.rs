//! The wake loop. Each wake reads the wall clock, tells each reminder whose
//! time has come, at once and also in quiet hours, for the person set it, and
//! starts every
//! routine whose slot is open through the shared task path, tells the
//! person what earlier ones ended with if June may speak now, then sleeps
//! until the next launch window opens, a minute at most, or until a source
//! changes or a routine's task ends. A sleep decides only when to look again: after a
//! suspend or a clock change the next wake starts a slot only while its
//! window is still open, and never one already claimed. A routine that
//! waits for a source starts in the open slot only when that source's last
//! change has started none yet, so a change outlasts closed hours and a
//! suspend, and starts one task however often it is told.

use std::collections::BTreeMap;
use std::sync::Arc;

use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::App;
use crate::clock::{self, Clock};
use crate::own::reminders;
use crate::{news, tasks};

/// The longest sleep: after a suspend, a slot starts at most this late.
const CHUNK_MS: i64 = 60_000;

pub(super) struct WakeLoop {
    stop: Arc<Notify>,
    task: JoinHandle<()>,
}

impl WakeLoop {
    /// The loop for the catalog's routines and the person's reminders; none
    /// when it has neither.
    pub(super) fn spawn(app: Arc<App>, clock: Arc<dyn Clock>) -> Option<Self> {
        if app.chat.catalog.routines().next().is_none() && !app.chat.catalog.reminds() {
            return None;
        }
        let stop = Arc::new(Notify::new());
        let stopped = Arc::clone(&stop);
        let task = tokio::spawn(async move {
            // The slot each routine last used for a change. A restart
            // forgets it, so a further change may start before the next slot.
            let mut used = BTreeMap::new();
            loop {
                let next = app.ring(clock.now_ms()).await;
                app.wake(clock.now_ms(), &mut used).await;
                app.tell(clock.now_ms()).await;
                let now = clock.now_ms();
                let routines = app.chat.catalog.routines();
                let next = routines
                    .filter_map(|routine| routine.next(now))
                    .chain(next)
                    .min();
                let wait = next.map_or(CHUNK_MS, |at| (at - now).clamp(1, CHUNK_MS));
                tokio::select! {
                    () = stopped.notified() => break,
                    () = app.chat.catalog.nudged() => {}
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
    /// Tells each reminder whose time has come at `now_ms`, and returns when
    /// the next one's does.
    async fn ring(&self, now_ms: i64) -> Option<i64> {
        const MINUTE_MS: i64 = 60_000;
        let root = self.vault.get().filter(|_| self.chat.catalog.reminds())?;
        // Without the local time there are none: none could be set.
        let local_ms = clock::local_at(now_ms)?;
        let ring = move || reminders::ring(&root, local_ms.div_euclid(MINUTE_MS));
        match tokio::task::spawn_blocking(ring).await {
            Ok(Ok((changed, next))) => {
                if changed {
                    self.news.send_replace(());
                }
                Some(now_ms + next? * MINUTE_MS - local_ms)
            }
            Ok(Err(error)) => {
                crate::note!("june: the reminders could not be told: {error}");
                None
            }
            Err(_) => None,
        }
    }

    /// Starts each routine whose slot is open at `now_ms` in the vault
    /// served now.
    async fn wake(&self, now_ms: i64, used: &mut BTreeMap<String, i64>) {
        let Some(root) = self.vault.get() else {
            return;
        };
        for routine in self.chat.catalog.routines() {
            let Some(open) = routine.due(now_ms) else {
                continue;
            };
            let at_ms = open.at_ms();
            let slot = match &routine.on {
                None => open,
                Some(_) if used.get(&routine.id) == Some(&at_ms) => continue,
                Some(source) => match self.chat.catalog.change(source, &routine.id) {
                    Some(slot) => slot,
                    None => continue,
                },
            };
            // An erasure waits from the fence check through the claim.
            let _admitted = self.erasing.read().await;
            let running = Arc::clone(&self.running);
            let hub = Arc::clone(&self.live);
            match tasks::wake(&self.chat, running, hub, root.clone(), routine, slot).await {
                Ok(true) => {
                    used.insert(routine.id.clone(), at_ms);
                }
                Ok(false) => {}
                Err(error) => {
                    crate::note!("june: routine {} did not start: {error}", routine.id);
                }
            }
        }
    }

    /// Tells what routines ended with, all of it at once, if June may speak
    /// first at `now_ms`.
    async fn tell(&self, now_ms: i64) {
        let Some(root) = self.vault.get() else {
            return;
        };
        // An erasure waits until no news file is written.
        let _admitted = self.erasing.read().await;
        let spend = |spent| self.chat.catalog.spend(spent, now_ms);
        match news::tell(&root, spend).await {
            Ok(true) => self.news.send_replace(()),
            Ok(false) => {}
            Err(error) => crate::note!("june: the news could not be told: {error}"),
        }
    }
}
