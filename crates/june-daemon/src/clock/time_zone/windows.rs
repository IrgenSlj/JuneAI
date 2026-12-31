//! The zone that Windows is set to. Windows keeps it in its registry, as an
//! offset and two yearly dates. June reads it with Windows' own `reg` program,
//! since a call into Windows would be unsafe code, and writes it as the POSIX
//! rule that ends a TZif file.

use super::TimeZone;
use super::footer::Footer;

/// What `reg query` says of the key `TimeZoneInformation`, as a zone.
fn zone(told: &str) -> Option<TimeZone> {
    Footer::parse(rule(told)?.as_bytes(), b'2').map(TimeZone::ruled)
}

fn rule(told: &str) -> Option<String> {
    let value = |name: &str| {
        told.lines().find_map(|line| {
            let mut words = line.split_whitespace();
            let (found, _kind) = (words.next()?, words.next()?);
            (found == name).then(|| words.next()).flatten()
        })
    };
    // Minutes west of UTC, as in POSIX. A negative one is written as if it
    // had no sign.
    let minutes = |name: &str| {
        let bits = u32::from_str_radix(value(name)?.strip_prefix("0x")?, 16).ok()?;
        Some(i64::from(bits.cast_signed()))
    };
    let whole_year = |west: i64| format!("STD{}", clock(west * 60));
    let fixed = || minutes("ActiveTimeBias").map(whole_year);
    if minutes("DynamicDaylightTimeDisabled").is_some_and(|off| off != 0) {
        return fixed();
    }
    let bias = minutes("Bias")?;
    let standard = bias + minutes("StandardBias").unwrap_or(0);
    let summer = bias + minutes("DaylightBias").unwrap_or(0);
    match (
        date(value("DaylightStart")?)?,
        date(value("StandardStart")?)?,
    ) {
        (When::Never, _) | (_, When::Never) => Some(whole_year(standard)),
        (When::Yearly(starts), When::Yearly(ends)) => Some(format!(
            "STD{}DST{},{starts},{ends}",
            clock(standard * 60),
            clock(summer * 60)
        )),
        // The offset of now is right until the next reading.
        _ => fixed(),
    }
}

enum When {
    Never,
    Yearly(String),
    /// On one date of one year.
    Once,
}

/// Reads the eight numbers of a change: year, month, week, hour, minute,
/// second, millisecond and weekday. The fifth week is the last.
fn date(hex: &str) -> Option<When> {
    let digits: Option<Vec<u32>> = hex.chars().map(|c| c.to_digit(16)).collect();
    let digits = digits.filter(|digits| digits.len() == 32)?;
    let numbers = digits.chunks_exact(4).map(|of| {
        // The low byte comes first.
        i64::from(((of[2] << 4 | of[3]) << 8) | of[0] << 4 | of[1])
    });
    let numbers: Vec<i64> = numbers.collect();
    let [
        year,
        month,
        week,
        hour,
        minute,
        second,
        thousandths,
        weekday,
    ] = numbers[..]
    else {
        return None;
    };
    Some(match (year, month) {
        (_, 0) => When::Never,
        (0, _) => {
            // A change at midnight can stand there as 23:59:59.999.
            let at = (hour * 60 + minute) * 60 + second + i64::from(thousandths >= 500);
            When::Yearly(format!("M{month}.{week}.{weekday}/{}", clock(at)))
        }
        _ => When::Once,
    })
}

/// `seconds` as POSIX writes a time or an offset.
fn clock(seconds: i64) -> String {
    let (sign, of) = (if seconds < 0 { "-" } else { "" }, seconds.abs());
    format!("{sign}{}:{:02}:{:02}", of / 3_600, of / 60 % 60, of % 60)
}

/// The zone as read less than a minute ago, or read now.
#[cfg(windows)]
pub(super) fn local() -> std::io::Result<TimeZone> {
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};

    const FRESH: Duration = Duration::from_secs(60);
    static READ: Mutex<Option<(Instant, TimeZone)>> = Mutex::new(None);

    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, zone)) = read.as_ref().filter(|(at, _)| at.elapsed() < FRESH) {
        return Ok(zone.clone());
    }
    let odd = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Windows tells no time zone",
        )
    };
    let now = zone(&asked()?).ok_or_else(odd)?;
    *read = Some((Instant::now(), now.clone()));
    Ok(now)
}

#[cfg(windows)]
fn asked() -> std::io::Result<String> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    const KEY: &str = r"HKLM\SYSTEM\CurrentControlSet\Control\TimeZoneInformation";
    /// Without it a black window flashes up.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    // By its whole path, so no other program of that name is started.
    let windows = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let ran = Command::new(std::path::Path::new(&windows).join(r"System32\reg.exe"))
        .args(["query", KEY])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()?;
    Ok(String::from_utf8_lossy(&ran.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: i64 = 3_600;

    fn told(values: &[(&str, &str)]) -> String {
        let mut told = "\r\nHKEY_LOCAL_MACHINE\\SYSTEM\\TimeZoneInformation\r\n".to_owned();
        for (name, value) in values {
            let kind = if value.starts_with("0x") {
                "REG_DWORD"
            } else {
                "REG_BINARY"
            };
            told.push_str(&format!("    {name}    {kind}    {value}\r\n"));
        }
        told + "    TimeZoneKeyName    REG_SZ    W. Europe Standard Time\r\n\r\n"
    }

    /// Hours between the local clock and UTC at `second`.
    fn ahead(zone: &TimeZone, second: i64) -> f64 {
        let clock = zone.clock(second * 1_000).unwrap();
        (clock.local_ms - clock.utc_ms) as f64 / 3_600_000.0
    }

    #[test]
    fn a_zone_with_summer_time_changes_on_its_two_days() {
        let berlin = zone(&told(&[
            ("Bias", "0xffffffc4"),
            ("DaylightBias", "0xffffffc4"),
            ("DaylightStart", "00000300050002000000000000000000"),
            ("StandardBias", "0x0"),
            ("StandardStart", "00000A00050003000000000000000000"),
            ("DynamicDaylightTimeDisabled", "0x0"),
            ("ActiveTimeBias", "0xffffffc4"),
        ]))
        .unwrap();
        // Both at 01:00 UTC, on 29 March and on 25 October 2026.
        for (change, before, after) in [(1_774_746_000, 1.0, 2.0), (1_792_890_000, 2.0, 1.0)] {
            assert_eq!(ahead(&berlin, change - HOUR), before);
            assert_eq!(ahead(&berlin, change), after);
        }
        let new_york = zone(&told(&[
            ("Bias", "0x12c"),
            ("DaylightBias", "0xffffffc4"),
            ("DaylightStart", "00000300020002000000000000000000"),
            ("StandardBias", "0x0"),
            ("StandardStart", "00000B00010002000000000000000000"),
        ]))
        .unwrap();
        // 07:00 UTC on 8 March 2026.
        assert_eq!(ahead(&new_york, 1_772_953_200 - HOUR), -5.0);
        assert_eq!(ahead(&new_york, 1_772_953_200), -4.0);
    }

    #[test]
    fn a_zone_without_summer_time_stays() {
        let never = "00000000000000000000000000000000";
        let india = [
            ("Bias", "0xfffffeb6"),
            ("DaylightBias", "0xffffffc4"),
            ("DaylightStart", never),
            ("StandardBias", "0x0"),
            ("StandardStart", never),
        ];
        let india = zone(&told(&india)).unwrap();
        assert_eq!(ahead(&india, 1_782_900_000), 5.5);
        // The person switched summer time off, or it is a rule of one year.
        for (start, off) in [("0000", "0x1"), ("EA07", "0x0")] {
            let start = format!("{start}0300050002000000000000000000");
            let zone = zone(&told(&[
                ("Bias", "0xffffffc4"),
                ("DaylightBias", "0xffffffc4"),
                ("DaylightStart", &start),
                ("StandardStart", &start),
                ("DynamicDaylightTimeDisabled", off),
                ("ActiveTimeBias", "0xffffffc4"),
            ]));
            assert_eq!(ahead(&zone.unwrap(), 1_782_900_000), 1.0);
        }
    }

    #[test]
    fn a_change_a_moment_before_midnight_is_at_midnight() {
        let When::Yearly(rule) = date("00000A00030017003B003B00E7030600").unwrap() else {
            panic!("a rule for every year");
        };
        assert_eq!(rule, "M10.3.6/24:00:00");
    }

    #[test]
    fn anything_else_is_no_zone() {
        let whole = "00000300050002000000000000000000";
        for (bias, start) in [
            ("0xffffffc4", "0000030005000200000000000000000"),
            ("0xffffffc4", "é0000300050002000000000000000000"),
            ("0xffffffc4", "00000D00050002000000000000000000"),
            ("0xffffffc4", "00000300FFFFFFFFFFFFFFFFFFFFFFFF"),
            ("0x7fffffff", whole),
            ("0x80000000", whole),
            ("60", whole),
        ] {
            let values = [
                ("Bias", bias),
                ("DaylightStart", start),
                ("StandardStart", whole),
            ];
            assert!(zone(&told(&values)).is_none(), "{bias} {start}");
        }
        assert!(zone("").is_none() && zone("Bias").is_none());
    }

    #[cfg(windows)]
    #[test]
    fn this_computer_tells_its_zone() {
        let told = asked().unwrap();
        assert!(zone(&told).is_some(), "{told}");
        assert!(local().is_ok() && local().is_ok());
    }
}
