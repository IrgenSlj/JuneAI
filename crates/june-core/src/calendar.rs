/// The proleptic Gregorian date `days` after 1970-01-01, by Howard
/// Hinnant's `civil_from_days`: count in 400-year eras of 146,097 days,
/// with years starting in March so the leap day falls last.
pub fn civil_date(days: i64) -> (i64, i64, i64) {
    const DAYS_PER_ERA: i64 = 146_097;
    // Shift to March without adding the offset to an unbounded day count.
    let shifted = days.rem_euclid(DAYS_PER_ERA) + 719_468;
    let era = days.div_euclid(DAYS_PER_ERA) + shifted.div_euclid(DAYS_PER_ERA);
    let day_of_era = shifted.rem_euclid(DAYS_PER_ERA);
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

/// The days from 1970-01-01 to `text`, a date as `2026-12-22` that exists.
pub fn parse_date(text: &str) -> Option<i64> {
    let shape = |(at, byte): (usize, u8)| match at {
        4 | 7 => byte == b'-',
        _ => byte.is_ascii_digit(),
    };
    if text.len() != 10 || !text.bytes().enumerate().all(shape) {
        return None;
    }
    let part = |range: std::ops::Range<usize>| text[range].parse::<i64>().ok();
    let date = (part(0..4)?, part(5..7)?, part(8..10)?);
    // Shift to a year that starts in March, so the leap day falls last.
    let (year, month) = match date.1 {
        1 | 2 => (date.0 - 1, date.1 + 9),
        month => (date.0, month - 3),
    };
    let leaps = year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400);
    let days = 365 * year + leaps + (153 * month + 2) / 5 + date.2 - 1 - 719_468;
    (civil_date(days) == date).then_some(days)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            assert_eq!(civil_date(days), date, "day {days}");
            let text = format!("{:04}-{:02}-{:02}", date.0, date.1, date.2);
            assert_eq!(parse_date(&text), Some(days), "{text}");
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
    fn a_date_that_does_not_exist_is_none() {
        for text in [
            "2026-02-29",
            "2026-13-01",
            "2026-00-10",
            "2026-04-31",
            "2026-04-00",
            "2026-4-01",
            "26-04-01",
            "2026/04/01",
            "today",
            "2026-04-01T09",
            "2026-04-é",
        ] {
            assert_eq!(parse_date(text), None, "{text}");
        }
        assert!(parse_date("2028-02-29").is_some());
    }
}
