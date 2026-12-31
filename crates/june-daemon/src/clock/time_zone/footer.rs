//! POSIX TZ rules following a wide TZif transition table.

use june_core::civil_date;

const DAY: i64 = 86_400;
const HOUR: i64 = 3_600;

#[derive(Clone, Debug)]
pub(super) struct Footer {
    standard: i32,
    summer: Option<Season>,
}

#[derive(Clone, Debug)]
struct Season {
    offset: i32,
    starts: Rule,
    ends: Rule,
}

#[derive(Clone, Debug)]
struct Rule {
    date: Date,
    wall_seconds: i64,
}

#[derive(Clone, Debug)]
enum Date {
    /// 1–365, not counting February 29.
    Julian(i64),
    /// 0–365, counting February 29.
    Ordinal(i64),
    /// The fifth occurrence means the last, even if it is the fourth.
    Week {
        month: usize,
        week: i64,
        weekday: i64,
    },
}

impl Footer {
    pub(super) fn parse(text: &[u8], version: u8) -> Option<Self> {
        let mut input = Input(text);
        input.name()?;
        // POSIX offsets count west of UTC. TZif offsets count east.
        let standard = i32::try_from(-input.time(24, true)?).ok()?;
        if input.0.is_empty() {
            return Some(Self {
                standard,
                summer: None,
            });
        }
        input.name()?;
        let offset = if input.0.first() == Some(&b',') {
            standard + HOUR as i32
        } else {
            i32::try_from(-input.time(24, true)?).ok()?
        };
        input.expect(b',')?;
        let starts = input.rule(version)?;
        input.expect(b',')?;
        let ends = input.rule(version)?;
        input.0.is_empty().then_some(Self {
            standard,
            summer: Some(Season {
                offset,
                starts,
                ends,
            }),
        })
    }

    pub(super) fn offsets(&self) -> impl Iterator<Item = i32> {
        std::iter::once(self.standard).chain(self.summer.as_ref().map(|summer| summer.offset))
    }

    pub(super) fn offset(&self, second: i64) -> i32 {
        let Some(summer) = &self.summer else {
            return self.standard;
        };
        let (year, _, _) = civil_date(second.div_euclid(DAY));
        // Signed rule times and offsets can put the transition in a neighboring
        // UTC year. Start wins ties for all-year daylight saving.
        let latest = (year - 1..=year + 1)
            .flat_map(|year| {
                [
                    (summer.starts.utc_second(year, self.standard), true),
                    (summer.ends.utc_second(year, summer.offset), false),
                ]
            })
            .filter(|&(at, _)| at <= i128::from(second))
            .max();
        match latest {
            Some((_, true)) => summer.offset,
            _ => self.standard,
        }
    }
}

impl Rule {
    fn utc_second(&self, year: i64, wall_offset: i32) -> i128 {
        let first = first_day(year);
        let leap = first_day(year + 1) - first == 366;
        let ordinal = match self.date {
            Date::Julian(day) => day - 1 + i64::from(day >= 60 && leap),
            Date::Ordinal(day) => day,
            Date::Week {
                month,
                week,
                weekday,
            } => {
                const MONTH_STARTS: [i64; 13] =
                    [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
                let start = MONTH_STARTS[month - 1] + i64::from(leap && month > 2);
                let end = MONTH_STARTS[month] + i64::from(leap && month >= 2);
                let start_weekday = (first + start + 4).rem_euclid(7);
                let day = start + (weekday - start_weekday).rem_euclid(7) + (week - 1) * 7;
                if day >= end { day - 7 } else { day }
            }
        };
        i128::from(first + ordinal) * i128::from(DAY) + i128::from(self.wall_seconds)
            - i128::from(wall_offset)
    }
}

/// Unix day count on January 1.
fn first_day(year: i64) -> i64 {
    fn leap_days(year: i64) -> i64 {
        let before = year - 1;
        before.div_euclid(4) - before.div_euclid(100) + before.div_euclid(400)
    }

    (year - 1970) * 365 + leap_days(year) - leap_days(1970)
}

struct Input<'a>(&'a [u8]);

impl Input<'_> {
    fn eat(&mut self, byte: u8) -> bool {
        if let Some(rest) = self.0.strip_prefix(&[byte]) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> Option<()> {
        self.eat(byte).then_some(())
    }

    fn token(&mut self, allowed: impl Fn(u8) -> bool) -> &[u8] {
        let end = self
            .0
            .iter()
            .position(|&b| !allowed(b))
            .unwrap_or(self.0.len());
        let (value, rest) = self.0.split_at(end);
        self.0 = rest;
        value
    }

    fn name(&mut self) -> Option<()> {
        let name = if self.eat(b'<') {
            let count = self
                .token(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-'))
                .len();
            self.expect(b'>')?;
            count
        } else {
            self.token(|b| b.is_ascii_alphabetic()).len()
        };
        (name >= 3).then_some(())
    }

    fn number(&mut self, low: i64, high: i64) -> Option<i64> {
        let digits = self.token(|b| b.is_ascii_digit());
        if digits.is_empty() || digits.len() > 3 {
            return None;
        }
        let value = digits
            .iter()
            .fold(0, |value, &digit| value * 10 + i64::from(digit - b'0'));
        (low..=high).contains(&value).then_some(value)
    }

    fn time(&mut self, max_hour: i64, signed: bool) -> Option<i64> {
        let sign = if signed && self.eat(b'-') {
            -1
        } else {
            if signed {
                self.eat(b'+');
            }
            1
        };
        let mut seconds = self.number(0, max_hour)? * HOUR;
        if self.eat(b':') {
            seconds += self.number(0, 59)? * 60;
            if self.eat(b':') {
                seconds += self.number(0, 59)?;
            }
        }
        Some(seconds * sign)
    }

    fn rule(&mut self, version: u8) -> Option<Rule> {
        let date = if self.eat(b'M') {
            let month = self.number(1, 12)? as usize;
            self.expect(b'.')?;
            let week = self.number(1, 5)?;
            self.expect(b'.')?;
            Date::Week {
                month,
                week,
                weekday: self.number(0, 6)?,
            }
        } else if self.eat(b'J') {
            Date::Julian(self.number(1, 365)?)
        } else {
            Date::Ordinal(self.number(0, 365)?)
        };
        let wall_seconds = if self.eat(b'/') {
            let extended = version >= b'3';
            self.time(if extended { 167 } else { 24 }, extended)?
        } else {
            2 * HOUR
        };
        Some(Rule { date, wall_seconds })
    }
}
