//! The time that the person's own words name: "tomorrow at 9", "Sunday
//! 18:30", "in two hours". A small model gets dates wrong, so it hands the
//! words over and June's code works the time out, forward from now.
//!
//! Words this cannot read are an error, and June asks. A guess would ring
//! at the wrong time.

use june_core::{civil_date, parse_date};

use super::claims::is_in;
use crate::clock::weekday;

/// Minutes on the local wall clock since 1970-01-01 00:00.
pub(super) type Minute = i64;

pub(super) const DAY: Minute = 1_440;
const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];
const NUMBERS: [(&str, i64); 21] = [
    ("one", 1),
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
    ("seven", 7),
    ("eight", 8),
    ("nine", 9),
    ("ten", 10),
    ("eleven", 11),
    ("twelve", 12),
    ("thirteen", 13),
    ("fourteen", 14),
    ("fifteen", 15),
    ("eighteen", 18),
    ("twenty", 20),
    ("thirty", 30),
    ("forty", 40),
    ("fifty", 50),
    ("sixty", 60),
];
/// Words that say nothing of the time.
const FILLERS: &str = "about and around at by coming for from now of oclock on sharp the this";
const REPEATS: &str = "daily each every monthly weekdays weekly yearly";

const NO_TIME: &str = "They gave no time of day. Ask at what time.";
const NO_REPEAT: &str = "June cannot repeat a reminder yet. Say so, and offer to set it once.";

/// The time that `text` names after `now`, or what to do instead, for the
/// model to read.
pub(super) fn when(text: &str, now: Minute) -> Result<Minute, String> {
    let words = words(text);
    if words.iter().any(|word| is_in(word, REPEATS)) {
        return Err(NO_REPEAT.to_owned());
    }
    let told = Told::read(&words, now.div_euclid(DAY)).ok_or_else(|| {
        format!(
            "`{text}` is no time June can read. If they gave a day and a time, write it like \
             tomorrow 9:00, Sunday 18:30, 2026-12-24 09:00 or in two hours. If not, ask when."
        )
    })?;
    let at = told.after(now).ok_or(NO_TIME)?;
    if at <= now {
        return Err(passed(text, now));
    }
    Ok(at)
}

/// `at`, the time as the model wrote it, on the day that `said`, the person's
/// message, names: today, when it speaks of today and of no other day. Past
/// midnight a small model makes "this morning" into tomorrow.
pub(super) fn as_said(at: &str, said: &str, now: Minute) -> String {
    let today = now.div_euclid(DAY);
    let (at_words, said) = (words(at), words(said));
    let Some(part) = only_today(&said, today).filter(|_| !at_words.is_empty()) else {
        return at.to_owned();
    };
    let at_words: Vec<&str> = at_words.iter().map(String::as_str).collect();
    let (mut told, mut rest) = (Told::default(), &at_words[..]);
    let mut kept = vec!["today"];
    while !rest.is_empty() {
        let day = told.day;
        let Some(took) = told.take(rest, today) else {
            return at.to_owned();
        };
        if told.day == day {
            kept.extend(&rest[..took]);
        }
        rest = &rest[took..];
    }
    if told.span.is_some() || told.day.is_some_and(|(day, _)| day == today) {
        return at.to_owned();
    }
    if told.part.is_none() {
        kept.extend(part);
    }
    kept.join(" ")
}

/// When `words` speak of today and of no other day, the part of the day that
/// they name with it, if any.
fn only_today(words: &[String], today: i64) -> Option<Option<&str>> {
    const OTHERS: &str = "day days month months next tomorrow week weekend weeks";
    let is_other = |(at, word): (usize, &String)| {
        // "June" is also who they talk to, and "may" is not always a month.
        let near = &words[at.saturating_sub(3)..words.len().min(at + 2)];
        let dated = near
            .iter()
            .any(|word| word.starts_with(|c: char| c.is_ascii_digit()));
        is_in(word, OTHERS)
            || (month(word).is_some() && (dated || !is_in(word, "june may")))
            || (1..7).any(|ahead| begins(&weekday(today + ahead).to_lowercase(), word))
            || parse_date(word).is_some_and(|day| day != today)
    };
    if words.iter().enumerate().any(is_other) {
        return None;
    }
    let part = words.windows(2).find_map(|pair| {
        let of_today = pair[0] == "this" && is_in(&pair[1], "morning afternoon evening night");
        of_today.then_some(pair[1].as_str())
    });
    let tonight = words.iter().find(|word| *word == "tonight");
    let part = part.or(tonight.map(String::as_str));
    (part.is_some() || words.iter().any(|word| word == "today")).then_some(part)
}

/// Whether a word of `text` may name a day or a time. It says yes too often
/// rather than too seldom: "may" and "two" count.
pub(super) fn names_time(text: &str) -> bool {
    const NAMES: &str = "afternoon am day days evening h hour hours hr hrs midday midnight min mins \
         minute minutes morning night noon pm quarter today tomorrow tonight week weekend weeks";
    words(text).iter().any(|word| {
        word.starts_with(|c: char| c.is_ascii_digit())
            || is_in(word, NAMES)
            || NUMBERS.iter().any(|(name, _)| name == word)
            || month(word).is_some()
            || (0..7).any(|day| begins(&weekday(day).to_lowercase(), word))
    })
}

/// The time that `text` moves a reminder to that is set for `from`: where it
/// names no day or no time of day, that of `from` stays.
pub(super) fn moved(text: &str, from: Minute, now: Minute) -> Result<Minute, String> {
    let words = words(text);
    let today = now.div_euclid(DAY);
    let Some(mut told) = Told::read(&words, today).filter(|_| !words.is_empty()) else {
        return when(text, now);
    };
    let is_none = told.day.is_none() && told.clock.is_none() && told.part.is_none();
    if told.span.is_some() || is_none {
        return when(text, now);
    }
    let day = from.div_euclid(DAY);
    if told.day.is_none() && day >= today {
        told.day = Some((day, 0));
    }
    if told.clock.is_none() && told.part.is_none() {
        let of_day = from.rem_euclid(DAY);
        told.clock = Some(Clock {
            hour: of_day / 60,
            minute: of_day % 60,
            whole_day: true,
        });
    }
    match told.after(now) {
        Some(at) if at > now => Ok(at),
        _ => Err(passed(text, now)),
    }
}

fn passed(text: &str, now: Minute) -> String {
    format!(
        "`{text}` has passed: it is {} now. Ask which time they mean.",
        time(now)
    )
}

/// The time of day of `at`, on a clock of 24 hours.
pub(super) fn time(at: Minute) -> String {
    let of_day = at.rem_euclid(DAY);
    format!("{:02}:{:02}", of_day / 60, of_day % 60)
}

/// `text` in lower case, cut into numbers, clock times, dates and words.
fn words(text: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let text = text.to_lowercase().replace(['\'', '’'], "");
    for piece in text.split(|c: char| c.is_whitespace() || c == ',') {
        words.push(String::new());
        let date = piece
            .get(..10)
            .filter(|date| parse_date(date).is_some())
            .unwrap_or_default();
        words.push(date.to_owned());
        // "2026-12-24T09:00" is a date and a time.
        let letters: Vec<char> = piece[date.len()..].chars().collect();
        words.push(String::new());
        for (at, &letter) in letters.iter().enumerate() {
            let before = at.checked_sub(1).map(|at| letters[at]);
            let is_digit = |letter: Option<&char>| letter.is_some_and(char::is_ascii_digit);
            let between = is_digit(before.as_ref()) && is_digit(letters.get(at + 1));
            let turns = before.is_some_and(|before| {
                before.is_alphanumeric() && before.is_ascii_digit() != letter.is_ascii_digit()
            });
            let last = words.last_mut().expect("never empty");
            match letter {
                // "9.30" is a time; the dots of "p.m." say nothing.
                ':' | '.' if between => last.push(':'),
                '.' | '!' | '?' | ';' | '(' | ')' => {}
                '-' => words.push(String::new()),
                _ if turns && letter.is_alphanumeric() => words.push(letter.into()),
                _ => last.push(letter),
            }
        }
    }
    words.retain(|word| !word.is_empty() && word != "t");
    words
}

/// The hours that a word of the day covers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Morning,
    Afternoon,
    /// From the evening into the small hours.
    Night,
}

/// A clock time as it was told.
struct Clock {
    hour: i64,
    minute: i64,
    /// Written so that it can only be read on a clock of 24 hours.
    whole_day: bool,
}

/// What the words read so far tell.
#[derive(Default)]
struct Told {
    /// Days since 1970-01-01, and how many days on it comes again.
    day: Option<(i64, i64)>,
    clock: Option<Clock>,
    part: Option<Part>,
    /// Minutes from now.
    span: Option<i64>,
    /// A date in figures came: its time is one of 24 hours.
    in_figures: bool,
    /// The word before was "in", or "next".
    within: bool,
    next: bool,
}

impl Told {
    /// All that `words` tell on the day `today`; none if one of them says
    /// something else, or two of them do not go together.
    fn read(words: &[String], today: i64) -> Option<Self> {
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let mut told = Self::default();
        let mut rest = &words[..];
        while !rest.is_empty() {
            rest = &rest[told.take(rest, today)?..];
        }
        let alone = told.day.is_none() && told.clock.is_none() && told.part.is_none();
        (told.span.is_none() || alone).then_some(told)
    }

    /// Takes the first thing that `words` tell, and returns how many words
    /// that took.
    fn take(&mut self, words: &[&str], today: i64) -> Option<usize> {
        let (within, next) = (self.within, self.next);
        (self.within, self.next) = (false, false);
        let day = |ahead| (today + ahead, 0);
        Some(match *words {
            [] => 0,
            ["in", ..] => {
                self.within = true;
                1
            }
            ["next", ..] => {
                self.next = true;
                1
            }
            [word, ..] if is_in(word, FILLERS) => {
                self.within = within;
                1
            }
            ["today", ..] => self.on(day(0), 1)?,
            ["tomorrow", ..] => self.on(day(1), 1)?,
            ["day", "after", "tomorrow", ..] => self.on(day(2), 3)?,
            ["tonight", ..] => {
                self.on(day(0), 1)?;
                self.during(Part::Night)?
            }
            ["am" | "morning", ..] => self.during(Part::Morning)?,
            ["pm" | "afternoon", ..] => self.during(Part::Afternoon)?,
            ["evening" | "night", ..] => self.during(Part::Night)?,
            ["noon" | "midday", ..] => self.clock(12, 0, true, 1)?,
            ["midnight", ..] => self.clock(24, 0, true, 1)?,
            ["half", "past", ref hour @ ..] => {
                let (hour, took) = number(hour)?;
                self.clock(hour, 30, false, took + 2)?
            }
            [
                quarter @ ("quarter" | "half"),
                "an" | "of" | "hour",
                ref more @ ..,
            ] => {
                let hour = more.iter().position(|word| *word == "hour");
                let took = if words[1] == "hour" { 2 } else { hour? + 3 };
                self.wait(if quarter == "half" { 30 } else { 15 }, took)?
            }
            ["half", ..] if self.span.is_some() => self.wait(30, 1)?,
            ["quarter", side @ ("past" | "to"), ref hour @ ..] => {
                let (hour, took) = number(hour)?;
                self.beside(15, side, hour, took + 2)?
            }
            ["a", "quarter" | "half", ..] => 1,
            [word, ref after @ ..] => {
                if let Some(day) = parse_date(word) {
                    self.in_figures = true;
                    return self.on((day, 0), 1);
                }
                if let Some(clock) = figures(word) {
                    let whole = clock.0 == 0 || clock.0 > 12 || word.starts_with('0');
                    return self.clock(clock.0, clock.1, whole, 1);
                }
                let named = |day: &i64| begins(&weekday(today + day).to_lowercase(), word);
                if let Some(ahead) = (0..7).find(named) {
                    let ahead = if next && ahead == 0 { 7 } else { ahead };
                    return self.on((today + ahead, 7), 1);
                }
                if let Some(month) = month(word) {
                    let (date, took) = number(after)?;
                    let took = took + usize::from(is_ordinal(after.get(took)));
                    return self.date(month, date, &after[took..], 1 + took, today);
                }
                let (number, took) = number(words)?;
                self.counted(number, &words[took..], took, within, today)?
            }
        })
    }

    /// Takes a `number` and what it counts in `words`, which come after the
    /// `took` words of the number.
    fn counted(
        &mut self,
        number: i64,
        words: &[&str],
        took: usize,
        within: bool,
        today: i64,
    ) -> Option<usize> {
        let unit = |word: &str| match word {
            "min" | "mins" | "minute" | "minutes" => Some(1),
            "hour" | "hours" | "hr" | "hrs" => Some(60),
            _ => None,
        };
        match *words {
            ["and", "a", "half", hours, ..] if unit(hours) == Some(60) => {
                self.wait(number * 60 + 30, took + 4)
            }
            [side @ ("past" | "to"), ref hour @ ..]
            | ["minutes", side @ ("past" | "to"), ref hour @ ..] => {
                let (told, more) = self::number(hour)?;
                self.beside(number, side, told, took + words.len() - hour.len() + more)
            }
            ["h", ref minutes @ ..] if !within => match minutes.first().and_then(|m| two(m)) {
                Some(minute) => self.clock(number, minute, true, took + 2),
                None => self.clock(number, 0, true, took + 1),
            },
            ["h", ..] => self.wait(number * 60, took + 1),
            ["day" | "days", ..] => self.on((today + number, 0), took + 1),
            ["week" | "weeks", ..] => self.on((today + 7 * number, 0), took + 1),
            [word, ..] if unit(word).is_some() => self.wait(number * unit(word)?, took + 1),
            _ => {
                let ordinal = usize::from(is_ordinal(words.first()));
                let words = &words[ordinal..];
                let of = usize::from(words.first() == Some(&"of"));
                let took = took + ordinal;
                if let Some(month) = words.get(of).and_then(|word| month(word)) {
                    return self.date(month, number, &words[of + 1..], took + of + 1, today);
                }
                if ordinal == 1 {
                    let is_it = |day: &i64| civil_date(*day).2 == number;
                    let day = (today..today + 62).find(is_it)?;
                    return self.on((day, 0), took);
                }
                if within {
                    // "in 5" is five of something.
                    return None;
                }
                self.clock(number, 0, number == 0 || number > 12, took)
            }
        }
    }

    /// The `date` of a `month`, in the year that `words` begin with or else
    /// the next one to come.
    fn date(
        &mut self,
        month: i64,
        date: i64,
        words: &[&str],
        took: usize,
        today: i64,
    ) -> Option<usize> {
        let in_year = |year: i64| parse_date(&format!("{year:04}-{month:02}-{date:02}"));
        let year = words.first().and_then(|word| word.parse::<i64>().ok());
        if let Some(year) = year.filter(|year| *year > 2000) {
            return self.on((in_year(year)?, 0), took + 1);
        }
        let this = civil_date(today).0;
        // The 29th of February may be years away.
        let day = (this..this + 9)
            .filter_map(in_year)
            .find(|day| *day >= today)?;
        self.on((day, 0), took)
    }

    fn on(&mut self, day: (i64, i64), took: usize) -> Option<usize> {
        // "Thursday 24 December" names one day twice.
        if self.day.is_some_and(|told| told.0 != day.0) {
            return None;
        }
        self.day = Some(day);
        Some(took)
    }

    fn during(&mut self, part: Part) -> Option<usize> {
        self.part.replace(part).is_none().then_some(1)
    }

    fn wait(&mut self, minutes: i64, took: usize) -> Option<usize> {
        self.span = Some(self.span.unwrap_or(0) + minutes);
        Some(took)
    }

    /// `minutes` past the `hour`, or to it.
    fn beside(&mut self, minutes: i64, side: &str, hour: i64, took: usize) -> Option<usize> {
        match (side, hour) {
            ("past", _) => self.clock(hour, minutes, false, took),
            (_, 1) => self.clock(12, 60 - minutes, false, took),
            _ => self.clock(hour - 1, 60 - minutes, false, took),
        }
    }

    fn clock(&mut self, hour: i64, minute: i64, whole_day: bool, took: usize) -> Option<usize> {
        let exists = (0..24).contains(&hour) && (0..60).contains(&minute);
        if self.clock.is_some() || !(exists || (hour, minute) == (24, 0)) {
            return None;
        }
        self.clock = Some(Clock {
            hour,
            minute,
            whole_day,
        });
        Some(took)
    }

    /// The first time after `now` that this tells of, or the last one before
    /// it if all have passed; none without a time of day.
    fn after(&self, now: Minute) -> Option<Minute> {
        if let Some(span) = self.span {
            return Some(now + span);
        }
        let today = now.div_euclid(DAY);
        let days = match self.day {
            Some((day, again)) => [day, day + again],
            None => [today, today + 1],
        };
        let is_today = self.day.is_none_or(|(day, _)| day == today);
        let times = self.times(self.day.is_none(), is_today)?;
        let at = |day: i64| times.iter().map(move |time| day * DAY + time);
        let mut all = days.into_iter().flat_map(at);
        let last = days[1] * DAY + times.last()?;
        Some(all.find(|at| *at > now).unwrap_or(last))
    }

    /// The minutes after midnight that the clock time may mean, the likelier
    /// first. Of "at 5" with no day, the next one counts, day or night.
    fn times(&self, no_day: bool, is_today: bool) -> Option<Vec<i64>> {
        let Some(clock) = &self.clock else {
            return Some(vec![match self.part? {
                Part::Morning => 9 * 60,
                Part::Afternoon => 15 * 60,
                Part::Night => 20 * 60,
            }]);
        };
        let told = clock.hour * 60 + clock.minute;
        let early = clock.hour % 12 * 60 + clock.minute;
        let late = early + 12 * 60;
        let as_told = clock.whole_day || self.in_figures;
        Some(match self.part {
            _ if clock.hour == 0 || clock.hour > 12 => vec![told],
            Some(Part::Morning) => vec![early],
            // Twelve at night is midnight, and three at night comes after it.
            Some(Part::Night) if early < 5 * 60 => vec![early + DAY],
            Some(_) => vec![late],
            None if as_told => vec![told],
            None if no_day => vec![early, late],
            None if (7..12).contains(&clock.hour) && is_today => vec![early, late],
            None if (7..12).contains(&clock.hour) => vec![early],
            None => vec![late],
        })
    }
}

/// The number that `words` begin with, and how many words it takes.
fn number(words: &[&str]) -> Option<(i64, usize)> {
    let named = |word: &&str| NUMBERS.iter().find(|(name, _)| name == word);
    let first = words.first()?;
    if first.len() < 5 && first.bytes().all(|byte| byte.is_ascii_digit()) {
        return Some((first.parse().ok()?, 1));
    }
    if matches!(*first, "a" | "an") {
        return Some((1, 1));
    }
    let (_, tens) = named(first)?;
    let ones = words.get(1).and_then(named).map(|(_, ones)| *ones);
    Some(match ones.filter(|ones| *ones < 10 && *tens >= 20) {
        Some(ones) => (tens + ones, 2),
        None => (*tens, 1),
    })
}

/// The hour and the minute of a clock time such as `9:30`.
fn figures(word: &str) -> Option<(i64, i64)> {
    let (hour, minute) = word.split_once(':')?;
    // Seconds that say nothing may follow.
    let minute = minute.strip_suffix(":00").unwrap_or(minute);
    Some((hour.parse().ok()?, two(minute)?))
}

fn two(figures: &str) -> Option<i64> {
    figures.parse().ok().filter(|_| figures.len() == 2)
}

/// The day that `text` is, written out: "Thursday, 24 December 2026". Without
/// a year it is the last such day up to `today`.
pub(super) fn written_day(text: &str, today: Option<i64>) -> Option<i64> {
    let (mut date, mut of, mut year, mut named) = (None, None, None, None);
    for word in &words(text) {
        let odd = if let Ok(number) = word.parse::<i64>() {
            let part = if word.len() == 4 {
                &mut year
            } else {
                &mut date
            };
            part.replace(number).is_some()
        } else if let Some(month) = month(word) {
            of.replace(month).is_some()
        } else if (0..7).any(|day| begins(&weekday(day).to_lowercase(), word)) {
            named.replace(word.clone()).is_some()
        } else {
            !is_in(word, "the of nd rd st th")
        };
        if odd {
            return None;
        }
    }
    let (date, month) = (date?, of?);
    let in_year = |year: i64| parse_date(&format!("{year:04}-{month:02}-{date:02}"));
    let day = match year {
        Some(year) => in_year(year)?,
        None => {
            let today = today?;
            let (year, ..) = civil_date(today);
            let this = in_year(year).filter(|day| *day <= today);
            this.or_else(|| in_year(year - 1))?
        }
    };
    let agrees = |word: &String| begins(&weekday(day).to_lowercase(), word);
    named.as_ref().is_none_or(agrees).then_some(day)
}

/// The number of the month that `word` names, whole or cut short.
fn month(word: &str) -> Option<i64> {
    let month = MONTHS.iter().position(|month| begins(month, word))?;
    i64::try_from(month + 1).ok()
}

/// Whether `word` is `name`, or enough of its beginning to know it by.
fn begins(name: &str, word: &str) -> bool {
    word.len() >= 3 && name.starts_with(word)
}

fn is_ordinal(word: Option<&&str>) -> bool {
    word.is_some_and(|word| is_in(word, "nd rd st th"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(time: &str) -> Minute {
        let (date, clock) = time.split_once(' ').unwrap();
        let (hour, minute) = figures(clock).unwrap();
        parse_date(date).unwrap() * DAY + hour * 60 + minute
    }

    #[test]
    fn the_persons_words_name_the_next_such_time() {
        // A Wednesday afternoon.
        let now = at("2026-12-23 14:05");
        for (words, time) in [
            ("tomorrow at 9", "2026-12-24 09:00"),
            ("tomorrow 9:00", "2026-12-24 09:00"),
            ("Tomorrow, 9 a.m.", "2026-12-24 09:00"),
            ("tomorrow at 5", "2026-12-24 17:00"),
            ("tomorrow at 5 am", "2026-12-24 05:00"),
            ("tomorrow at 05:00", "2026-12-24 05:00"),
            ("9.30 tomorrow", "2026-12-24 09:30"),
            ("tomorrow morning", "2026-12-24 09:00"),
            ("tomorrow morning at half past 7", "2026-12-24 07:30"),
            ("tomorrow at noon", "2026-12-24 12:00"),
            ("tomorrow at 12", "2026-12-24 12:00"),
            ("the day after tomorrow at 10", "2026-12-25 10:00"),
            // Without a day, the next time the clock shows it.
            ("at 5", "2026-12-23 17:00"),
            ("at 9", "2026-12-23 21:00"),
            ("at 1", "2026-12-24 01:00"),
            ("at 1:30 pm", "2026-12-24 13:30"),
            ("5pm", "2026-12-23 17:00"),
            ("18:30", "2026-12-23 18:30"),
            ("09:00", "2026-12-24 09:00"),
            ("18h30", "2026-12-23 18:30"),
            ("quarter to five", "2026-12-23 16:45"),
            ("ten past 6", "2026-12-23 18:10"),
            ("five minutes to 1", "2026-12-24 00:55"),
            ("today at 11", "2026-12-23 23:00"),
            ("tonight", "2026-12-23 20:00"),
            ("tonight at 11", "2026-12-23 23:00"),
            ("tonight at 12", "2026-12-24 00:00"),
            ("this evening at eight", "2026-12-23 20:00"),
            ("at 7 in the evening", "2026-12-23 19:00"),
            ("in the morning", "2026-12-24 09:00"),
            ("midnight", "2026-12-24 00:00"),
            // From now.
            ("in two hours", "2026-12-23 16:05"),
            ("in 20 minutes", "2026-12-23 14:25"),
            ("in twenty-five minutes", "2026-12-23 14:30"),
            ("20 min from now", "2026-12-23 14:25"),
            ("in an hour", "2026-12-23 15:05"),
            ("in 2h", "2026-12-23 16:05"),
            ("in half an hour", "2026-12-23 14:35"),
            ("in a quarter of an hour", "2026-12-23 14:20"),
            ("in an hour and a half", "2026-12-23 15:35"),
            ("in 2 and a half hours", "2026-12-23 16:35"),
            ("in 1 hour and 10 minutes", "2026-12-23 15:15"),
            ("in 3 days at 10", "2026-12-26 10:00"),
            ("in two weeks at 9", "2027-01-06 09:00"),
            // Days by name and by date.
            ("Sunday 18:30", "2026-12-27 18:30"),
            ("on Sunday evening", "2026-12-27 20:00"),
            ("fri at 8", "2026-12-25 08:00"),
            ("Wednesday at 16:00", "2026-12-23 16:00"),
            ("Wednesday at 9:00", "2026-12-23 21:00"),
            ("Wednesday 09:00", "2026-12-30 09:00"),
            ("next Wednesday at 16:00", "2026-12-30 16:00"),
            ("2026-12-24 09:00", "2026-12-24 09:00"),
            ("2026-12-24T09:00:00", "2026-12-24 09:00"),
            ("2026-12-24 5:00", "2026-12-24 05:00"),
            ("Thursday 24 December at 9", "2026-12-24 09:00"),
            ("January 3rd at 10", "2027-01-03 10:00"),
            ("the 3rd of January 2028 at 10", "2028-01-03 10:00"),
            ("3 Jan 10:00", "2027-01-03 10:00"),
            ("on the 2nd at noon", "2027-01-02 12:00"),
        ] {
            assert_eq!(when(words, now), Ok(at(time)), "{words}");
        }
    }

    #[test]
    fn a_time_that_is_missing_past_or_unclear_is_asked_for() {
        let now = at("2026-12-23 14:05");
        for (words, why) in [
            ("tomorrow", "no time of day"),
            ("Sunday", "no time of day"),
            ("in 3 days", "no time of day"),
            ("", "no time of day"),
            ("today at 09:00", "has passed: it is 14:05 now"),
            ("2026-12-01 09:00", "has passed"),
            ("every day at 9", "cannot repeat"),
            ("daily at 9", "cannot repeat"),
            ("soon", "is no time June can read"),
            ("when I get home", "is no time June can read"),
            ("next week", "is no time June can read"),
            ("half 8", "is no time June can read"),
            ("tomorrow at 25", "is no time June can read"),
            ("in 5", "is no time June can read"),
            ("in about 5", "is no time June can read"),
            ("tomorrow at 9:75", "is no time June can read"),
            ("Sunday and Monday at 9", "is no time June can read"),
            ("at 9 and at 10", "is no time June can read"),
            ("24/12 at 9", "is no time June can read"),
            ("tomorrow in two hours", "is no time June can read"),
            ("30 February at 9", "is no time June can read"),
            ("99999999999999999999", "is no time June can read"),
            ("morgen um neun", "is no time June can read"),
        ] {
            let told = when(words, now);
            assert!(
                told.as_ref().is_err_and(|error| error.contains(why)),
                "{words}: {told:?}"
            );
        }
    }
}
