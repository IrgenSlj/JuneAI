//! Replies as they stream, for the event streams that show them. The model
//! port adds each text delta to its conversation's reply; a follower, woken
//! by any change, reads what its client lacks. Nothing here is saved: the
//! reply's record replaces it.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard};

use tokio::sync::watch;

/// A reply's last version: the projection keeps the version above it for
/// the live item's removal.
const VERSIONS: u32 = (u32::MAX >> 1) - 1;

/// The reply each conversation is streaming now.
pub struct Hub {
    replies: Mutex<HashMap<String, Reply>>,
    /// Conversations fenced for erasure, whose streams end.
    closed: Mutex<HashSet<String>>,
    wake: watch::Sender<u64>,
}

/// A reply so far.
#[derive(Debug)]
pub struct Reply {
    /// The records its conversation had committed when it began.
    pub base: u64,
    /// Its version: how many deltas it holds.
    pub change: u32,
    pub text: String,
    /// The part the last delta went to.
    part: Option<usize>,
}

impl Default for Hub {
    fn default() -> Self {
        Self {
            replies: Mutex::default(),
            closed: Mutex::default(),
            wake: watch::Sender::new(0),
        }
    }
}

impl Hub {
    /// Conversation `thread` begins a reply after its first `base` records.
    pub fn begin(&self, thread: &str, base: u64) {
        let reply = Reply {
            base,
            change: 0,
            text: String::new(),
            part: None,
        };
        self.replies().insert(thread.to_owned(), reply);
    }

    /// Adds `delta` to part `part` of `thread`'s reply. A new part starts a
    /// new paragraph.
    pub fn push(&self, thread: &str, part: usize, delta: &str) {
        {
            let mut replies = self.replies();
            let Some(reply) = replies.get_mut(thread) else {
                return;
            };
            if delta.is_empty() || reply.change >= VERSIONS {
                return;
            }
            if reply.part.is_some_and(|last| last != part) {
                reply.text.push_str("\n\n");
            }
            reply.part = Some(part);
            reply.text.push_str(delta);
            reply.change += 1;
        }
        self.wake
            .send_modify(|count| *count = count.wrapping_add(1));
    }

    /// `thread`'s reply has ended; its record follows.
    pub fn end(&self, thread: &str) {
        self.replies().remove(thread);
    }

    /// Ends the streams of `threads` and drops their replies.
    pub fn close<'a>(&self, threads: impl IntoIterator<Item = &'a String>) {
        {
            let mut replies = self.replies();
            let mut closed = self.closed();
            for thread in threads {
                replies.remove(thread);
                closed.insert(thread.clone());
            }
        }
        self.wake
            .send_modify(|count| *count = count.wrapping_add(1));
    }

    /// Whether `thread`'s streams must end.
    pub fn is_closed(&self, thread: &str) -> bool {
        self.closed().contains(thread)
    }

    /// Applies `read` to `thread`'s reply, if one is streaming.
    pub fn view<T>(&self, thread: &str, read: impl FnOnce(&Reply) -> T) -> Option<T> {
        self.replies().get(thread).map(read)
    }

    /// A receiver that changes whenever any reply does.
    pub fn watch(&self) -> watch::Receiver<u64> {
        self.wake.subscribe()
    }

    fn replies(&self) -> MutexGuard<'_, HashMap<String, Reply>> {
        self.replies
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn closed(&self) -> MutexGuard<'_, HashSet<String>> {
        self.closed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_gathers_its_deltas_until_it_ends() {
        let hub = Hub::default();
        let wake = hub.watch();
        hub.push("t1", 0, "before");
        assert!(hub.view("t1", |_| ()).is_none(), "no reply has begun");
        hub.begin("t1", 4);
        for (part, delta) in [(0, "One"), (0, ""), (0, " part."), (2, "Two.")] {
            hub.push("t1", part, delta);
        }
        assert!(wake.has_changed().unwrap());
        let reply = hub.view("t1", |reply| (reply.base, reply.change, reply.text.clone()));
        assert_eq!(reply, Some((4, 3, "One part.\n\nTwo.".into())));
        assert!(hub.view("t2", |_| ()).is_none());
        hub.end("t1");
        assert!(hub.view("t1", |_| ()).is_none());
    }
}
