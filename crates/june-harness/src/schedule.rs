//! Select the current routine slot from clock readings supplied by the host.
//! A slot is only a candidate. The owner must claim it before starting a task.

use june_core::{IdKind, canonical_json, format_id, sha256_hex};
use serde_json::json;

mod cron;
pub use cron::{Cron, CronError, LocalClock};

const DAY_MINUTES: u16 = 24 * 60;
const MAX_SLOT_MS: i64 = (1 << 48) - 1;

/// A half-open local time range, measured in minutes after midnight.
/// A range with an earlier end crosses midnight.
#[derive(Clone, Copy, Debug)]
pub struct ActiveHours {
    start: u16,
    end: u16,
}

impl ActiveHours {
    pub fn new(start: u16, end: u16) -> Option<Self> {
        (start < DAY_MINUTES && end < DAY_MINUTES && start != end).then_some(Self { start, end })
    }

    fn contains(self, minute: u16) -> bool {
        if self.start < self.end {
            (self.start..self.end).contains(&minute)
        } else {
            minute >= self.start || minute < self.end
        }
    }
}

/// A one-time or elapsed-time schedule with a bounded launch window.
/// The clock and nominal slot use UTC epoch milliseconds.
#[derive(Clone, Debug)]
pub struct Schedule {
    first_ms: i64,
    period_ms: Option<i64>,
    window: Window,
}

#[derive(Clone, Debug)]
struct Window {
    window_ms: u32,
    jitter_ms: u32,
    hours: Option<ActiveHours>,
}

/// A possible start with a stable journal ID across daemon restarts.
#[derive(Debug, PartialEq, Eq)]
pub struct Slot {
    at_ms: i64,
    conversation: String,
}

impl Slot {
    pub fn at_ms(&self) -> i64 {
        self.at_ms
    }

    pub fn conversation(&self) -> &str {
        &self.conversation
    }
}

impl Schedule {
    pub fn at(
        at_ms: i64,
        window_ms: u32,
        jitter_ms: u32,
        hours: Option<ActiveHours>,
    ) -> Option<Self> {
        let window = Window::new(window_ms, jitter_ms, hours)?;
        (0..=MAX_SLOT_MS).contains(&at_ms).then_some(Self {
            first_ms: at_ms,
            period_ms: None,
            window,
        })
    }

    /// Intervals are elapsed time. A wall-clock recurrence belongs to cron.
    pub fn every(
        first_ms: i64,
        period_ms: i64,
        window_ms: u32,
        jitter_ms: u32,
        hours: Option<ActiveHours>,
    ) -> Option<Self> {
        let mut schedule = Self::at(first_ms, window_ms, jitter_ms, hours)?;
        if period_ms < i64::from(window_ms) {
            return None;
        }
        schedule.period_ms = Some(period_ms);
        Some(schedule)
    }

    /// A wakeup considers only the most recent nominal slot. Its window starts
    /// at a deterministic jittered time and ends at nominal time plus expiry.
    /// The host supplies the current local minute (including any UTC offset).
    pub fn due(&self, routine: &str, now_ms: i64, local_minute: u16) -> Option<Slot> {
        if !(self.first_ms..=MAX_SLOT_MS).contains(&now_ms) {
            return None;
        }
        let elapsed = now_ms - self.first_ms;
        let age = self.period_ms.map_or(elapsed, |period| elapsed % period);
        self.window.select(routine, now_ms - age, age, local_minute)
    }
}

impl Window {
    fn new(window_ms: u32, jitter_ms: u32, hours: Option<ActiveHours>) -> Option<Self> {
        (jitter_ms < window_ms).then_some(Self {
            window_ms,
            jitter_ms,
            hours,
        })
    }

    fn select(&self, routine: &str, at_ms: i64, age: i64, local_minute: u16) -> Option<Slot> {
        if routine.is_empty()
            || !(0..=MAX_SLOT_MS).contains(&at_ms)
            || age >= i64::from(self.window_ms)
            || local_minute >= DAY_MINUTES
            || self
                .hours
                .is_some_and(|hours| !hours.contains(local_minute))
        {
            return None;
        }
        let hash = sha256_hex(&canonical_json(&json!([
            "june.routine.slot.v1",
            routine,
            at_ms
        ])));
        let entropy = u128::from_str_radix(&hash[..20], 16).expect("SHA-256 uses hexadecimal");
        let delay = entropy % (u128::from(self.jitter_ms) + 1);
        (u128::from(age as u64) >= delay).then(|| Slot {
            at_ms,
            conversation: format_id(IdKind::Thread, at_ms, entropy),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_slot_has_stable_jitter_and_an_exclusive_expiry() {
        let schedule = Schedule::at(1_000, 30, 20, None).unwrap();
        let slot = (1_000..=1_020)
            .find_map(|now| schedule.due("brief", now, 0))
            .unwrap();
        assert_eq!(slot.at_ms(), 1_000);
        assert_eq!(schedule.due("brief", 1_029, 0), Some(slot));
        assert!(schedule.due("brief", 999, 0).is_none());
        assert!(schedule.due("brief", 1_030, 0).is_none());
        assert_ne!(
            schedule.due("brief", 1_029, 0),
            schedule.due("other", 1_029, 0)
        );
        assert!(Schedule::at(1_000, 30, 30, None).is_none());
        // Jitter varies between routines and never changes the nominal time.
        let launch_times: std::collections::BTreeSet<_> = (0..32)
            .map(|i| (1_000..=1_020).find(|&now| schedule.due(&i.to_string(), now, 0).is_some()))
            .collect();
        assert!(launch_times.len() > 1);
    }

    #[test]
    fn waking_after_sleep_does_not_play_missed_slots() {
        let schedule = Schedule::every(100, 1_000, 50, 0, None).unwrap();
        assert!(schedule.due("brief", 5_150, 0).is_none());
        let current = schedule.due("brief", 6_120, 0).unwrap();
        assert_eq!(current.at_ms(), 6_100);
        assert_ne!(current, schedule.due("brief", 5_120, 0).unwrap());
        assert!(Schedule::every(100, 49, 50, 0, None).is_none());
    }

    #[test]
    fn active_hours_are_checked_on_every_wake_including_at_midnight() {
        let night = ActiveHours::new(22 * 60, 6 * 60).unwrap();
        let schedule = Schedule::at(100, 50, 0, Some(night)).unwrap();
        for minute in [22 * 60, 23 * 60 + 59, 0, 6 * 60 - 1] {
            assert!(schedule.due("brief", 100, minute).is_some());
        }
        for minute in [6 * 60, 22 * 60 - 1, DAY_MINUTES] {
            assert!(schedule.due("brief", 100, minute).is_none());
        }
        assert!(ActiveHours::new(60, 60).is_none());
    }
}
