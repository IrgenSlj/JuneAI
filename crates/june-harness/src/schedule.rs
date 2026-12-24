//! Select the current routine slot from clock readings supplied by the host,
//! and judge when June may tell what came of it. A slot is only a candidate.
//! The owner must claim it before starting a task.

use june_core::{IdKind, canonical_json, format_id, id_time, is_thread_id, sha256_hex};
use serde_json::{Value, json};

mod attention;
mod cron;
pub use attention::{Attention, Spent};
pub use cron::{Cron, CronError, LocalClock};

const DAY_MINUTES: u16 = 24 * 60;
const DAY_MS: i64 = 86_400_000;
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

/// A possible start with a stable journal ID across daemon restarts: a
/// schedule's nominal time, or a change of a source.
#[derive(Debug, PartialEq, Eq)]
pub struct Slot {
    at_ms: i64,
    conversation: String,
}

impl Slot {
    /// The start that `source`'s change at `at_ms` gives `routine`. The
    /// change names it, not the time the routine wakes, so a change told
    /// twice starts one task.
    pub fn changed(routine: &str, source: &str, at_ms: i64) -> Option<Self> {
        if routine.is_empty() || source.is_empty() || !(0..=MAX_SLOT_MS).contains(&at_ms) {
            return None;
        }
        let entropy = entropy(&json!(["june.routine.change.v1", routine, source, at_ms]));
        Some(Self {
            at_ms,
            conversation: format_id(IdKind::Thread, at_ms, entropy),
        })
    }

    /// The start that opens `conversation`, as an earlier slot named it.
    pub fn named(conversation: &str) -> Option<Self> {
        let at_ms = id_time(conversation).filter(|_| is_thread_id(conversation))?;
        Some(Self {
            at_ms,
            conversation: conversation.to_owned(),
        })
    }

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

    /// When a host should look again after `now_ms`: the next opening of a
    /// launch window, so a window shorter than the host's sleep is never
    /// stepped over; none once no slot follows. Active hours are judged at
    /// the wake.
    pub fn next(&self, routine: &str, now_ms: i64) -> Option<i64> {
        let nominal = match now_ms.checked_sub(self.first_ms) {
            Some(elapsed) if elapsed >= 0 => {
                now_ms - self.period_ms.map_or(elapsed, |period| elapsed % period)
            }
            _ => self.first_ms,
        };
        let opening = |at_ms: i64| at_ms + self.window.jitter(routine, at_ms).1;
        let current = opening(nominal);
        if current > now_ms {
            return (nominal <= MAX_SLOT_MS).then_some(current);
        }
        let following = nominal.checked_add(self.period_ms?)?;
        (following <= MAX_SLOT_MS).then(|| opening(following))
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
        let (entropy, delay) = self.jitter(routine, at_ms);
        (age >= delay).then(|| Slot {
            at_ms,
            conversation: format_id(IdKind::Thread, at_ms, entropy),
        })
    }

    /// The slot's entropy and how long after nominal `at_ms` its launch
    /// window opens.
    fn jitter(&self, routine: &str, at_ms: i64) -> (u128, i64) {
        let entropy = entropy(&json!(["june.routine.slot.v1", routine, at_ms]));
        let delay = entropy % (u128::from(self.jitter_ms) + 1);
        (entropy, i64::try_from(delay).expect("jitter fits u32"))
    }
}

/// The 80 bits that name a start in its conversation's id.
fn entropy(name: &Value) -> u128 {
    let hash = sha256_hex(&canonical_json(name));
    u128::from_str_radix(&hash[..20], 16).expect("SHA-256 uses hexadecimal")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_names_one_start_for_each_routine_source_and_time() {
        let named = |routine, source, at| Slot::changed(routine, source, at).unwrap();
        let slot = named("brief", "calendar", 1_000);
        assert_eq!(slot, named("brief", "calendar", 1_000));
        assert!(june_core::is_thread_id(slot.conversation()));
        let scheduled = Schedule::at(1_000, 1, 0, None).unwrap();
        for other in [
            named("plan", "calendar", 1_000),
            named("brief", "mail", 1_000),
            named("brief", "calendar", 1_001),
            scheduled.due("brief", 1_000, 0).unwrap(),
        ] {
            assert_ne!(slot.conversation(), other.conversation());
        }
        assert!(Slot::changed("", "calendar", 1_000).is_none());
        assert!(Slot::changed("brief", "", 1_000).is_none());
        assert!(Slot::changed("brief", "calendar", -1).is_none());
        assert!(Slot::changed("brief", "calendar", MAX_SLOT_MS + 1).is_none());
    }

    #[test]
    fn a_single_slot_has_stable_jitter_and_an_exclusive_expiry() {
        let schedule = Schedule::at(1_000, 30, 20, None).unwrap();
        let slot = (1_000..=1_020)
            .find_map(|now| schedule.due("brief", now, 0))
            .unwrap();
        assert_eq!(slot.at_ms(), 1_000);
        assert_eq!(Slot::named(slot.conversation()).as_ref(), Some(&slot));
        assert_eq!(Slot::named("elsewhere"), None);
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
    fn the_next_look_lands_on_the_next_window_opening() {
        // The jittered window is shorter than a minute's sleep, so a host
        // must wake at its opening rather than after a fixed chunk.
        let schedule = Schedule::every(1_000, 100_000, 30_000, 20_000, None).unwrap();
        let opening = schedule.next("brief", 0).unwrap();
        assert!((1_000..=21_000).contains(&opening));
        assert!(schedule.due("brief", opening - 1, 0).is_none());
        assert!(schedule.due("brief", opening, 0).is_some());
        let following = schedule.next("brief", opening).unwrap();
        assert!((101_000..=121_000).contains(&following));
        assert_eq!(schedule.next("brief", following - 1), Some(following));
        assert!(schedule.due("brief", following, 0).is_some());

        let once = Schedule::at(1_000, 30_000, 20_000, None).unwrap();
        let opening = once.next("brief", -5).unwrap();
        assert!(once.due("brief", opening, 0).is_some());
        assert!(once.next("brief", opening).is_none());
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
