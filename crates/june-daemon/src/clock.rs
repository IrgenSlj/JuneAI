//! Timestamps in the reference's shape: UTC, millisecond precision, `Z`.
//! `Date.toISOString()` always writes exactly three fractional digits.

use std::time::{SystemTime, UNIX_EPOCH};

const DAY_MS: i64 = 86_400_000;

pub fn now_iso() -> String {
    format_iso(now_ms())
}

/// Milliseconds since the Unix epoch, negative before it.
pub fn now_ms() -> i64 {
    let millis = |duration: std::time::Duration| i64::try_from(duration.as_millis());
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(after) => millis(after).unwrap_or(i64::MAX),
        Err(before) => millis(before.duration()).map_or(i64::MIN, |ms| -ms),
    }
}

/// Milliseconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn format_iso(ms: i64) -> String {
    let (year, month, day) = civil(ms.div_euclid(DAY_MS));
    let of_day = ms.rem_euclid(DAY_MS);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        of_day / 3_600_000,
        of_day / 60_000 % 60,
        of_day / 1_000 % 60,
        of_day % 1_000
    )
}

/// The proleptic Gregorian date `days` after 1970-01-01, by Howard
/// Hinnant's `civil_from_days`: count in 400-year eras of 146,097 days,
/// with years starting in March so the leap day falls last.
fn civil(days: i64) -> (i64, i64, i64) {
    let shifted = days + 719_468; // days from 0000-03-01
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    (era * 400 + year_of_era + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_milliseconds_and_z() {
        assert_eq!(format_iso(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
        assert_eq!(format_iso(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_iso(-1), "1969-12-31T23:59:59.999Z");
        assert_eq!(format_iso(951_782_400_000), "2000-02-29T00:00:00.000Z");
        assert_eq!(format_iso(4_107_542_400_000), "2100-03-01T00:00:00.000Z");
    }

    #[test]
    fn civil_dates_match_a_day_by_day_walk() {
        let leap = |year: i64| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let length = |year: i64, month: i64| match month {
            2 if leap(year) => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        // From 1600-01-01, 135,140 days before the epoch, to past 2400.
        let mut date = (1600, 1, 1);
        for days in -135_140..156_000 {
            assert_eq!(civil(days), date, "day {days}");
            date.2 += 1;
            if date.2 > length(date.0, date.1) {
                date = (date.0, date.1 + 1, 1);
                if date.1 > 12 {
                    date = (date.0 + 1, 1, 1);
                }
            }
        }
    }

    #[test]
    fn now_is_after_this_code_was_written() {
        assert!(now_ms() > 1_765_000_000_000);
        assert!(now_iso().ends_with('Z'));
    }
}
