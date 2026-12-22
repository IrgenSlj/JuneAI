//! A recorded protocol v1 stream played back as if live, from JSON Lines.
//! Recordings carry no times, so each cue comes one beat after the last and
//! other events arrive with the cue before them.

use june_protocol::{Event, EventBody};
use june_screen::{Conversation, Eye};

/// Seconds between two recorded cues.
pub const BEAT: f64 = 2.0;
/// An event shown this many seconds after it fell due is a catch-up, as
/// after the window was hidden: a passed check in it shows nothing.
pub const LATE: f64 = 0.5;

/// A recording and how far it has played.
#[derive(Clone, Debug, Default)]
pub struct Replay {
    events: Vec<(f64, Event)>,
    next: usize,
    conversation: Conversation,
}

/// A line that is not a protocol v1 event.
#[derive(Debug)]
pub struct ReplayError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ReplayError {}

impl Replay {
    /// Reads JSON Lines, one event per line; blank lines are skipped.
    pub fn parse(text: &str) -> Result<Replay, ReplayError> {
        let mut at = 0.0;
        let mut events = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let event: Event = serde_json::from_str(line).map_err(|e| ReplayError {
                line: i + 1,
                message: e.to_string(),
            })?;
            if matches!(event.body, EventBody::Cue { .. }) {
                at += BEAT;
            }
            events.push((at, event));
        }
        Ok(Replay {
            events,
            ..Default::default()
        })
    }

    /// Adds the events due by `now` to the conversation and hands their cues
    /// to the eye: as live if due less than `LATE` seconds ago and the
    /// window shows, else as a catch-up. True when any cue arrived, and
    /// other events arrive only with one.
    pub fn feed(&mut self, eye: &mut Eye, now: f64, shown: bool) -> bool {
        let mut fed = false;
        while let Some((at, event)) = self.events.get(self.next).filter(|(at, _)| *at <= now) {
            if let EventBody::Cue { cue } = &event.body {
                if shown && now - at < LATE {
                    eye.cue(cue);
                } else {
                    eye.replay(cue);
                }
                fed = true;
            }
            self.conversation.apply(event);
            self.next += 1;
        }
        fed
    }

    /// What has played so far.
    pub fn conversation(&self) -> &Conversation {
        &self.conversation
    }

    /// When the next event falls due, if any is left.
    pub fn next_at(&self) -> Option<f64> {
        self.events.get(self.next).map(|(at, _)| *at)
    }
}
