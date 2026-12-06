//! Timestamps in the reference's shape: UTC, millisecond precision, `Z`.
//! `Date.toISOString()` always writes exactly three fractional digits.

use time::OffsetDateTime;

pub fn now_iso() -> String {
    format_iso(OffsetDateTime::now_utc())
}

pub fn now_ms() -> i64 {
    (OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000) as i64
}

pub fn format_iso(now: OffsetDateTime) -> String {
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        now.year(),
        now.month() as u8,
        now.day(),
        now.hour(),
        now.minute(),
        now.second(),
        now.nanosecond() / 1_000_000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_milliseconds_and_z() {
        let now = OffsetDateTime::from_unix_timestamp_nanos(1_700_000_000_123_456_789)
            .expect("valid time");
        assert_eq!(format_iso(now), "2023-11-14T22:13:20.123Z");
        let whole = OffsetDateTime::from_unix_timestamp(0).expect("valid time");
        assert_eq!(format_iso(whole), "1970-01-01T00:00:00.000Z");
    }
}
