use std::fmt;

use june_core::civil_date;

use super::{ActiveHours, DAY_MINUTES, Slot, Window};

const MINUTE_MS: u32 = 60_000;

/// The host's UTC reading and its local wall-clock reading at that instant.
/// `local_ms` is the epoch count after applying the time-zone offset.
#[derive(Clone, Copy, Debug)]
pub struct LocalClock {
    pub utc_ms: i64,
    pub local_ms: i64,
    /// This wall-clock minute has an earlier occurrence before a backward step.
    pub repeated: bool,
}

/// A numeric, five-field cron expression and its launch window.
#[derive(Clone, Debug)]
pub struct Cron {
    minute: Field,
    hour: Field,
    day: Field,
    month: Field,
    weekday: Field,
    window: Window,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CronError {
    FieldCount,
    InvalidField(&'static str),
    InvalidWindow,
}

impl fmt::Display for CronError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FieldCount => formatter.write_str("cron requires five fields"),
            Self::InvalidField(field) => write!(formatter, "invalid cron {field}"),
            Self::InvalidWindow => {
                formatter.write_str("cron requires jitter < expiry <= 60 seconds")
            }
        }
    }
}

impl std::error::Error for CronError {}

impl Cron {
    /// Accepts numeric values, wildcards, inclusive ranges, comma lists and
    /// steps on a wildcard or range. Sunday may be written as 0 or 7.
    pub fn parse(
        expression: &str,
        window_ms: u32,
        jitter_ms: u32,
        hours: Option<ActiveHours>,
    ) -> Result<Self, CronError> {
        let mut words = expression.split_ascii_whitespace();
        let (Some(minute), Some(hour), Some(day), Some(month), Some(weekday), None) = (
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
        ) else {
            return Err(CronError::FieldCount);
        };
        let window = Window::new(window_ms, jitter_ms, hours)
            .filter(|_| window_ms <= MINUTE_MS)
            .ok_or(CronError::InvalidWindow)?;
        Ok(Self {
            minute: Field::parse(minute, 0, 59).ok_or(CronError::InvalidField("minute"))?,
            hour: Field::parse(hour, 0, 23).ok_or(CronError::InvalidField("hour"))?,
            day: Field::parse(day, 1, 31).ok_or(CronError::InvalidField("day of month"))?,
            month: Field::parse(month, 1, 12).ok_or(CronError::InvalidField("month"))?,
            weekday: Field::parse(weekday, 0, 7).ok_or(CronError::InvalidField("day of week"))?,
            window,
        })
    }

    /// Judge only the current minute. A missing spring minute never appears
    /// in a reading, and a repeated autumn minute is eligible on its first pass.
    pub fn due(&self, routine: &str, clock: LocalClock) -> Option<Slot> {
        let minute_ms = i64::from(MINUTE_MS);
        let minute = clock.local_ms.div_euclid(minute_ms);
        let local_minute = minute.rem_euclid(i64::from(DAY_MINUTES)) as u16;
        if clock.repeated
            || !self.minute.contains(i64::from(local_minute % 60))
            || !self.hour.contains(i64::from(local_minute / 60))
        {
            return None;
        }
        let epoch_day = minute.div_euclid(i64::from(DAY_MINUTES));
        let (_, month, day) = civil_date(epoch_day);
        let weekday = (epoch_day + 4).rem_euclid(7); // The epoch began on Thursday.
        let weekday_matches =
            self.weekday.contains(weekday) || (weekday == 0 && self.weekday.contains(7));
        let day_matches = if self.day.wildcard || self.weekday.wildcard {
            self.day.contains(day) && weekday_matches
        } else {
            self.day.contains(day) || weekday_matches
        };
        if !self.month.contains(month) || !day_matches {
            return None;
        }
        let age = clock.local_ms.rem_euclid(minute_ms);
        self.window
            .select(routine, clock.utc_ms.checked_sub(age)?, age, local_minute)
    }

    /// When a host should look again after `clock`: this minute's launch
    /// opening while it is ahead, otherwise the next minute's, matching or
    /// not. A host so looks about once a minute for cron.
    pub fn next(&self, routine: &str, clock: LocalClock) -> Option<i64> {
        let minute_ms = i64::from(MINUTE_MS);
        let start = clock
            .utc_ms
            .checked_sub(clock.local_ms.rem_euclid(minute_ms))?;
        [start, start.checked_add(minute_ms)?]
            .into_iter()
            .map(|at_ms| at_ms + self.window.jitter(routine, at_ms).1)
            .find(|&opening| opening > clock.utc_ms)
    }
}

#[derive(Clone, Copy, Debug)]
struct Field {
    bits: u64,
    wildcard: bool,
}

impl Field {
    fn parse(text: &str, low: u8, high: u8) -> Option<Self> {
        let mut bits = 0;
        for term in text.split(',') {
            let (range, step) = match term.split_once('/') {
                Some((range, step)) => {
                    let step = number(step)?;
                    if step == 0 || (range != "*" && !range.contains('-')) {
                        return None;
                    }
                    (range, step)
                }
                None => (term, 1),
            };
            let (start, end) = if range == "*" {
                (low, high)
            } else if let Some((start, end)) = range.split_once('-') {
                (number(start)?, number(end)?)
            } else {
                let value = number(range)?;
                (value, value)
            };
            if start < low || end > high || start > end {
                return None;
            }
            for value in (start..=end).step_by(usize::from(step)) {
                bits |= 1_u64 << value;
            }
        }
        Some(Self {
            bits,
            wildcard: text == "*",
        })
    }

    fn contains(self, value: i64) -> bool {
        self.bits & (1_u64 << value) != 0
    }
}

fn number(text: &str) -> Option<u8> {
    text.bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| text.parse().ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(expression: &str, day: i64, minute: i64) -> bool {
        let ms = (day * 1_440 + minute) * i64::from(MINUTE_MS);
        Cron::parse(expression, MINUTE_MS, 0, None)
            .unwrap()
            .due(
                "test",
                LocalClock {
                    utc_ms: ms,
                    local_ms: ms,
                    repeated: false,
                },
            )
            .is_some()
    }

    #[test]
    fn numeric_ranges_lists_steps_and_day_fields() {
        let expression = "0,10-40/15 8-10 1 * 5";
        assert!(matches(expression, 0, 8 * 60 + 25)); // Thursday the first.
        assert!(matches(expression, 1, 10 * 60 + 40)); // Friday the second.
        assert!(!matches(expression, 2, 8 * 60 + 25));
        assert!(!matches(expression, 0, 8 * 60 + 15));
        assert!(!matches(expression, 0, 11 * 60 + 25));
        assert!(!matches("0 8 * * 7", 1, 8 * 60));
        assert!(matches("0 8 * * 7", 3, 8 * 60));
        assert!(matches("*/5 8 * * 0", 3, 8 * 60 + 35));
    }

    #[test]
    fn leap_day_follows_the_gregorian_calendar() {
        assert!(matches("30 7 29 2 *", 11_016, 450)); // 2000-02-29
        assert!(!matches("30 7 29 2 *", 47_541, 450)); // 2100-03-01
    }

    #[test]
    fn malformed_fields_and_out_of_range_windows_are_rejected() {
        for expression in [
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "+1 * * * *",
            "3-1 * * * *",
            "*/0 * * * *",
            "1, * * * *",
            "5/3 * * * *",
            "* * 0 * *",
            "* * * 13 *",
            "* * * * 8",
        ] {
            assert!(
                Cron::parse(expression, MINUTE_MS, 0, None).is_err(),
                "{expression}"
            );
        }
        assert!(matches!(
            Cron::parse("* * * * *", MINUTE_MS + 1, 0, None),
            Err(CronError::InvalidWindow)
        ));
    }

    #[test]
    fn the_next_look_is_this_or_the_next_minutes_opening() {
        let cron = Cron::parse("* * * * *", 10_000, 5_000, None).unwrap();
        // Local time runs an hour ahead; minutes still start together.
        let clock = |utc_ms: i64| LocalClock {
            utc_ms,
            local_ms: utc_ms + 3_600_000,
            repeated: false,
        };
        let minute = i64::from(MINUTE_MS);
        let opening = cron.next("test", clock(120 * minute)).unwrap();
        assert!((120 * minute..=121 * minute + 5_000).contains(&opening));
        assert!(cron.due("test", clock(opening - 1)).is_none());
        assert!(cron.due("test", clock(opening)).is_some());
        let following = cron.next("test", clock(opening)).unwrap();
        assert_eq!(following.div_euclid(minute), opening.div_euclid(minute) + 1);
        assert!(cron.due("test", clock(following)).is_some());
    }

    #[test]
    fn clock_changes_offer_the_current_minute_only() {
        let cron = Cron::parse("30 2 * * *", 10_000, 1_000, None).unwrap();
        let start = 2 * 60 * 60_000 + 30 * 60_000;
        let clock = |local_ms: i64, offset: i64, repeated: bool| LocalClock {
            utc_ms: local_ms - offset,
            local_ms,
            repeated,
        };
        let slot = cron
            .due("test", clock(start + 1_000, 1_800_000, false))
            .unwrap();
        assert_eq!(slot.at_ms(), start - 1_800_000);
        assert!(cron.due("test", clock(start + 1_000, 0, true)).is_none());
        assert!(
            cron.due("test", clock(start + 10_000, 1_800_000, false))
                .is_none()
        );
        // A simulated gap from 01:59 to 03:00 never offers 02:30.
        assert!(
            cron.due("test", clock(start - 31 * 60_000, 0, false))
                .is_none()
        );
        assert!(
            cron.due("test", clock(start + 30 * 60_000, 3_600_000, false))
                .is_none()
        );
    }
}
