//! June's summary of what a long conversation grows out of, written once the
//! answer is out: small requests to the same model on the same turn of the
//! computer, each with its receipt. Whoever waits for that turn has it at
//! once; what is not done then is done after the next answer.

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use june_agent::{Config, Entry};
use june_harness::compaction;
use june_harness::task::Scope;
use june_runtime::Gate;
use tokio::runtime::Handle;
use tokio::sync::watch;

use crate::owner::{Conversation, Model, ProviderModel, ReceiptLog};
use crate::{summaries, transcript};

/// One of them took 24 to 49 seconds on a model of 8 billion parameters.
const MOST: Duration = Duration::from_secs(120);

/// What a task that goes on with a conversation reads of it, kept until its
/// answer is out.
pub(super) struct Sum {
    pub(super) config: Config,
    pub(super) target: String,
    pub(super) scope: Option<Scope>,
}

impl Sum {
    /// The conversation as the next message will find it.
    pub(super) fn entries(&self, thread: &june_core::Thread, said: &Conversation) -> Vec<Entry> {
        let (target, scope) = (&self.target, self.scope.as_ref());
        transcript::select(Some(thread), said.records(), target, scope, true, None).0
    }

    /// Sums up what the next message may push out of `entries`, unless the
    /// summary kept for conversation `id` covers it.
    pub(super) fn up(
        &self,
        root: &Path,
        id: &str,
        entries: &[Entry],
        mut asked: ProviderModel,
        mut log: ReceiptLog,
    ) -> io::Result<()> {
        let end = Instant::now() + MOST;
        let mut had = summaries::read(root, id);
        while let Some(step) = compaction::next(&self.config, entries, had.as_ref()) {
            log.admit(&step.request)?;
            let reply = asked.complete(&step.request, Some(end), None);
            let Some(summary) = step.finish(&reply) else {
                break;
            };
            summaries::write(root, id, &summary)?;
            had = Some(summary);
        }
        Ok(())
    }
}

/// Turns on once June is `closing` or a task is `waiting` for the computer's
/// turn.
pub(super) fn wanted(
    handle: &Handle,
    mut closing: watch::Receiver<bool>,
    mut waiting: watch::Receiver<usize>,
) -> watch::Receiver<bool> {
    let (stop, stopped) = watch::channel(false);
    handle.spawn(async move {
        tokio::select! {
            _ = closing.wait_for(|on| *on) => {}
            _ = waiting.wait_for(|count| *count > 0) => {}
            () = stop.closed() => {}
        }
        let _ = stop.send(true);
    });
    stopped
}
