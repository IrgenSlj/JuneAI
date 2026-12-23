//! Timestamps in the reference's shape: UTC, millisecond precision, `Z`.
//! `Date.toISOString()` always writes exactly three fractional digits.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use june_core::civil_date;

mod time_zone;
pub use time_zone::TimeZone;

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

/// What the local wall clock reads now, if this computer's zone can be read.
pub fn local_ms() -> Option<i64> {
    local_at(now_ms())
}

/// What the local wall clock reads at `now_ms`.
pub(crate) fn local_at(now_ms: i64) -> Option<i64> {
    let zone = TimeZone::load_local().ok()?;
    Some(zone.clock(now_ms)?.local_ms)
}

/// The name of the day `days` after 1970-01-01, which was a Thursday.
pub(crate) fn weekday(days: i64) -> &'static str {
    match days.rem_euclid(7) {
        0 => "Thursday",
        1 => "Friday",
        2 => "Saturday",
        3 => "Sunday",
        4 => "Monday",
        5 => "Tuesday",
        _ => "Wednesday",
    }
}

/// The wall clock and the sleep of the routine wake loop. The wall clock
/// decides when a slot is due; a sleep only decides when to look again, and
/// a suspended machine may stretch it.
pub trait Clock: Send + Sync {
    /// Milliseconds since the Unix epoch.
    fn now_ms(&self) -> i64;
    fn sleep(&self, ms: u64) -> Pin<Box<dyn Future<Output = ()> + Send + '_>>;
}

/// The operating system's clock.
pub struct System;

impl Clock for System {
    fn now_ms(&self) -> i64 {
        now_ms()
    }

    fn sleep(&self, ms: u64) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(tokio::time::sleep(Duration::from_millis(ms)))
    }
}

/// Milliseconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn format_iso(ms: i64) -> String {
    let (year, month, day) = civil_date(ms.div_euclid(DAY_MS));
    let of_day = ms.rem_euclid(DAY_MS);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        of_day / 3_600_000,
        of_day / 60_000 % 60,
        of_day / 1_000 % 60,
        of_day % 1_000
    )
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
    fn now_is_after_this_code_was_written() {
        assert!(now_ms() > 1_765_000_000_000);
        assert!(now_iso().ends_with('Z'));
    }
}
