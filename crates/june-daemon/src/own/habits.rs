//! Habits: what the person did, counted for them. Each year is one file,
//! `habits/2026.md`, with a line for each entry:
//!
//! ```text
//! - 2026-12-22 walk: 30 minutes, in the park
//! ```
//!
//! The person may correct, add or delete any line; June reads the files
//! anew for each question and adds up in code. A repeated save adds a second
//! line, unless they ask to change one.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::Path;

use june_agent::{ToolDef, ToolEffect, ToolResult};
use june_core::{civil_date, parse_date};
use serde_json::{Value, json};

use super::claims::is_in;
use super::notes::{is_same, plain};
use super::{
    Run, add_line, can_add, change, done, files, iso, kept, line, past_day, past_days, today, tool,
    undo,
};
use crate::clock::weekday;
use crate::need::Need;
use crate::vault;

pub(super) const FOLDER: &str = "habits";
pub(super) const SAVE: &str = "save_habit";
pub(super) const READ: &str = "read_habits";
/// The most entries one answer lists; the sums cover them all.
const LISTED: usize = 40;
/// The most letters of a name or a unit, and of a detail.
const SHORT: usize = 40;
const LONG: usize = 200;

pub(super) fn tools() -> [(ToolDef, Run); 2] {
    let save = tool(
        SAVE,
        "Save one thing the person did, on today or another day: how long they slept, a walk or \
         workout, focused work, a meal, water, or a habit with their own name. A plain statement \
         is enough, such as \"slept six hours\" or \"had soup\": save it without asking. Not for \
         plans, wishes, questions or other people. When they ask to change an entry saved before, \
         call it with what is right.",
        ToolEffect::Write,
        json!({
            "habit": {"type": "string", "description": "What they did, in their own word, lower-case: ran is run, cycled is cycling. Such as sleep, water, reading, focused work"},
            "amount": {"type": "number", "description": "The number they said. Leave out if they said none"},
            "unit": {"type": "string", "description": "The unit they used, such as minutes, hours, ml, km"},
            "detail": {"type": "string", "description": "What else they said of it, such as salad for a meal. Leave out if nothing"},
            "day": {"type": "string", "description": "The day in their own word, such as yesterday or Sunday, or an ISO date. Leave out for today"},
        }),
        &["habit"],
    );
    let read = tool(
        READ,
        "Read what the person has saved about their habits: sleep, workouts, meals, water and \
         others. The only way to know what they did, how much, how often or when last. Call it \
         first for any question about their own days.",
        ToolEffect::Read,
        json!({
            "habit": {"type": "string", "description": "The habit's name. Leave out for all habits"},
            "from": {"type": "string", "description": "First day: an ISO date, or their own words, such as yesterday, Sunday, last week or this month. Leave out to find when they last did it"},
            "to": {"type": "string", "description": "Last day, written the same way. Leave out for today"},
        }),
        &[],
    );
    [
        (save, |root, said, call| {
            save_habit(root, said, &call.arguments, today())
        }),
        (read, |root, _, call| {
            read_habits(root, &call.arguments, today())
        }),
    ]
}

/// Whether June can write in this year's file, if there is one.
pub(crate) fn need(root: &Path) -> Need {
    can_add("habits", "save your habits", root, file)
}

fn save_habit(root: &Path, said: &str, asked: &Value, today: Option<i64>) -> ToolResult {
    match change::wish(said, true) {
        Some(change::Wish::Change) => return change::habit(root, said, asked, today),
        Some(change::Wish::Out) => return ToolResult::error(change::CALL_OUT),
        Some(change::Wish::Unclear) => return ToolResult::error(change::UNCLEAR),
        None => {}
    }
    let mut entry = match entry(said, asked, today) {
        Ok(entry) => entry,
        Err(why) => return ToolResult::error(&format!("Nothing was saved. {why}")),
    };
    if today == Some(entry.day) {
        entry.day = day_in(said, today).unwrap_or(entry.day);
    }
    if is_by_another(said) || entry.amount.is_none() && is_of_another(root, said, &entry.habit) {
        return ToolResult::error(ANOTHERS);
    }
    match append(root, &entry) {
        Ok(()) => kept(
            &format!(
                "Saved in the habits file, for {}: {entry}",
                weekday(entry.day)
            ),
            format!("saved {entry}"),
            undo::of_line(&file(entry.day), &format!("- {entry}")),
        ),
        Err(error) => ToolResult::error(&format!(
            "Nothing was saved: June cannot write in {}: {error}. Tell the person.",
            file(entry.day)
        )),
    }
}

/// The entry that `asked` describes, or what is wrong with it.
pub(super) fn entry(said: &str, asked: &Value, today: Option<i64>) -> Result<Entry, String> {
    let text = |key: &str, most| line(asked[key].as_str().unwrap_or_default(), most);
    // The line's own signs would make the file read back otherwise.
    let habit = line(
        &text("habit", SHORT)?.to_lowercase().replace(':', " "),
        SHORT,
    )?;
    if habit.is_empty() {
        return Err("Name the habit.".into());
    }
    let day = past_day(asked["day"].as_str().unwrap_or("today"), today)?;
    if today.is_some_and(|today| day > today) {
        return Err(format!(
            "{} is still to come. Habits are what the person has done.",
            iso(day)
        ));
    }
    let mut amount = asked["amount"].as_f64();
    if amount.is_some_and(|amount| amount < 0.0) {
        return Err("The amount is below zero.".into());
    }
    let unit = text("unit", SHORT)?.replace(',', " ");
    let mut detail = text("detail", LONG)?;
    if is_time(&unit)
        && let Some(hour) = amount.take()
    {
        detail = format!("{hour} {unit} {detail}").trim_end().to_owned();
    }
    let mut unit = unit;
    // A small model fills in a number and a unit that nobody said.
    let said_none = || plain(said).split(' ').any(|word| is_in(word, NONE));
    if unit == "none" || (amount == Some(0.0) && !said_none()) {
        amount = amount.filter(|amount| *amount != 0.0);
        unit.clear();
    }
    if let Some(time) = amount.and_then(|amount| time_of_day(said, amount, &unit)) {
        amount = None;
        unit.clear();
        if !detail.contains(time.trim_start_matches("at ")) {
            detail = format!("{time} {detail}").trim_end().to_owned();
        }
    }
    if let Some(number) = amount.and_then(|amount| not_said(said, amount)) {
        return Err(format!(
            "They said {number}, and no other number. Call it again with that amount, or with \
             none if {number} is something else."
        ));
    }
    // No amount is below zero, so this is the one number they said.
    if let (None, false, Some(number)) = (amount, unit.is_empty(), not_said(said, -1.0)) {
        return Err(format!(
            "The amount is missing. They said {number}: call it again with both, `amount` {number} \
             and `unit` {unit}, or with neither if {number} is something else."
        ));
    }
    if detail == unit {
        detail.clear();
    }
    Ok(Entry {
        day,
        habit,
        amount,
        unit,
        detail,
    })
}

/// The one past day that `said` names, if it does not speak of today too. A
/// small model leaves "yesterday" out, and the entry would count for today.
fn day_in(said: &str, today: Option<i64>) -> Option<i64> {
    const NOW: &str = "now this today tonight";
    /// Before a day that is only compared with, or not the day of the entry.
    const BESIDE: &str = "as before by for from like since than till to until";
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    if words.iter().any(|word| is_in(word, NOW)) {
        return None;
    }
    let days = words.iter().enumerate().filter_map(|(at, word)| {
        let before = &words[..at];
        let name = match (*word, before) {
            ("yesterday", [.., "day", "before"]) => "day before yesterday".to_owned(),
            ("yesterday", [.., other]) if is_in(other, BESIDE) => return None,
            ("yesterday", _) => "yesterday".to_owned(),
            (day, [.., "last"]) => format!("last {day}"),
            (day, [] | [.., "on"]) => day.to_owned(),
            _ => return None,
        };
        past_day(&name, today).ok()
    });
    let days = BTreeSet::from_iter(days);
    days.first().copied().filter(|_| days.len() == 1)
}

/// Adds `entry` to its year's file.
fn append(root: &Path, entry: &Entry) -> io::Result<()> {
    add_line(
        root,
        &file(entry.day),
        &head(entry.day),
        &format!("- {entry}"),
    )
}

/// How the file of `day`'s year begins.
pub(super) fn head(day: i64) -> String {
    format!(
        "# Habits {}\n\nOne line for each entry. Correct, add or delete any line: June reads this \
         file each time.",
        civil_date(day).0
    )
}

fn read_habits(root: &Path, asked: &Value, today: Option<i64>) -> ToolResult {
    let day = |key: &str| match asked[key].as_str() {
        None => Ok(None),
        // A small model writes the question's word where it should leave it out.
        Some(text) if text.is_empty() || is_in(&text.to_lowercase(), ANY_DAY) => Ok(None),
        Some(text) => past_days(text, today).map(Some),
    };
    let (from, to) = match (day("from"), day("to")) {
        // "last week" alone ends with that week; a day alone runs to today.
        (Ok(Some((from, to))), Ok(None)) if from < to => (from, to),
        (Ok(from), Ok(to)) => (
            from.map_or(i64::MIN, |days| days.0),
            to.map(|days| days.1).or(today).unwrap_or(i64::MAX),
        ),
        (Err(why), _) | (_, Err(why)) => return ToolResult::error(&why),
    };
    let (mut entries, unread) = match saved(root) {
        Ok(saved) => saved,
        Err(error) => {
            return ToolResult::error(&format!(
                "June cannot read the habits: {error}. Tell the person."
            ));
        }
    };
    let names: BTreeSet<String> = entries.iter().map(|entry| entry.habit.clone()).collect();
    let habit = asked["habit"].as_str().unwrap_or_default().trim();
    let habit = habit.to_lowercase();
    entries.retain(|entry| entry.day <= to && is_named(&entry.habit, &habit));
    entries.sort_by_key(|entry| entry.day);
    let earlier = entries.partition_point(|entry| entry.day < from);
    let last = entries.drain(..earlier).rfind(|entry| !entry.is_not_done());
    let mut told = if names.is_empty() {
        "No habit is saved yet.".to_owned()
    } else if let Some(last) = last.filter(|_| entries.is_empty()) {
        let day = weekday(last.day);
        format!("Nothing is saved for this in those days. The last before them, on {day}: {last}")
    } else if entries.is_empty() {
        let names = Vec::from_iter(names).join(", ");
        format!("Nothing is saved for this in those days. Habits with entries: {names}.")
    } else {
        told(&entries)
    };
    if unread > 0 {
        told.push_str(&format!(
            "\n{unread} lines in the habits files are not in June's form and are not counted. Tell the person."
        ));
    }
    let count = entries.len();
    let noun = if count == 1 { "entry" } else { "entries" };
    done(&told, format!("read {count} {noun}"))
}

/// Whether a question about `asked` means `habit`: walk and walking are one,
/// and no name means all.
pub(super) fn is_named(habit: &str, asked: &str) -> bool {
    habit.starts_with(asked) || asked.starts_with(habit)
}

/// The sums of `entries`, then the newest of them.
fn told(entries: &[Entry]) -> String {
    let mut habits: BTreeMap<&str, Vec<&Entry>> = BTreeMap::new();
    for entry in entries {
        habits.entry(&entry.habit).or_default().push(entry);
    }
    let mut told = "Sums:".to_owned();
    for (habit, entries) in habits {
        let on = |not: bool| {
            let entries = entries.iter().filter(|entry| entry.is_not_done() == not);
            entries.map(|entry| entry.day).collect::<BTreeSet<i64>>()
        };
        let (days, without) = (on(false), on(true));
        let mut totals: Vec<(String, f64)> = Vec::new();
        for entry in entries.iter().filter(|entry| !entry.is_not_done()) {
            let Some(amount) = entry.amount else {
                continue;
            };
            let unit = same_unit(&entry.unit);
            // "1 cup" and "2 cups" are three cups.
            let same = |(of, _): &&mut (String, f64)| *of == unit || is_same(of, &unit);
            if let Some((of, total)) = totals.iter_mut().find(same) {
                *total += amount;
                if unit.len() > of.len() {
                    *of = unit;
                }
            } else {
                totals.push((unit, amount));
            }
        }
        told.push_str(&format!(
            "\n- {habit}: entries {}, days {}",
            entries.len(),
            days.len()
        ));
        if !without.is_empty() {
            told.push_str(&format!(", days without it {}", without.len()));
        }
        for (unit, amount) in totals {
            told.push_str(&format!(", total {}", measure(amount, &unit)));
        }
    }
    let newest = &entries[entries.len().saturating_sub(LISTED)..];
    told.push_str(&match entries.len() - newest.len() {
        0 => "\nEntries:".to_owned(),
        _ => format!("\nThe newest {LISTED} entries:"),
    });
    for entry in newest {
        told.push_str(&format!("\n- {entry}"));
    }
    told
}

/// Whether `unit` makes its number a time of day, which does not add up.
fn is_time(unit: &str) -> bool {
    ["am", "pm", "a.m.", "p.m."].contains(&unit.to_lowercase().as_str())
}

/// Words for a day that name none.
const ANY_DAY: &str = "all always any ever first last latest";
/// Words that say a zero.
const NONE: &str = "0 didnt no none not without zero";
/// First words of a sentence about someone or something else, unless it goes
/// on with an I.
const OTHERS: &str = "he her his it my our she that the their there they this your";
const BEING: &str = "are got had has is was were will";
const OWN: &str = "i id im ive we weve";
/// Habits that also stand after such a word, as in "my lunch was soup".
const USUAL: &str = "bed breakfast coffee cycle dinner drink exercise focus gym lunch meal medicine \
     nap read reading run sleep snack stretch study swim training walk water weight work workout \
     yoga";
/// What the model reads then. It asks nothing: habits are the person's own.
const ANOTHERS: &str = "Nothing was saved, since this is not something they did. They only tell you \
     about it. Say in one short sentence what you think of it, or ask about it.";

/// People that a sentence can be about, after "my" or "his".
const PEOPLE: &str = "aunt boss boyfriend brother child colleague cousin dad daughter father friend \
     girlfriend grandfather grandma grandmother grandpa husband kid mom mother mum neighbor \
     neighbour nephew niece partner sister son uncle wife";
const THEY_DID: &str = "he she";
const WHOSE: &str = "her his my our the their your";

/// Whether `said` tells what another person did: the number in it is theirs
/// then, however usual the habit. With an I or a me in it, it may be both.
fn is_by_another(said: &str) -> bool {
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    let other = match words[..] {
        [first, next, ..] => is_in(first, THEY_DID) || is_in(first, WHOSE) && is_in(next, PEOPLE),
        _ => false,
    };
    other
        && !words
            .iter()
            .any(|word| is_in(word, OWN) || is_in(word, "me us"))
}

/// Whether `said` tells of another person or of a thing, so that `habit` is no
/// habit of theirs. After a few saves a small model writes "my sister has a new
/// job" into their habits. One of the usual habits, or one they have saved
/// before, is theirs.
fn is_of_another(root: &Path, said: &str, habit: &str) -> bool {
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    let told = match words[..] {
        [first, next, ..] => is_in(first, OTHERS) || is_in(next, BEING),
        _ => false,
    };
    let usual = |word: &str| USUAL.split(' ').any(|usual| is_same(usual, word));
    told && !words.iter().any(|word| is_in(word, OWN))
        && !habit.split(' ').any(usual)
        && !names(root).contains(habit)
}

/// The time of day in what the person `said` that `amount` was taken from, as
/// they wrote it: a small model saves "slept at 1am" as one hour. None when
/// they also said that number as an amount, or did not say it at all.
fn time_of_day(said: &str, amount: f64, unit: &str) -> Option<String> {
    let words: Vec<&str> = said.split_whitespace().collect();
    let bare = |word: &str| {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        word.to_lowercase().replace('.', "")
    };
    let mut time = None;
    for (at, word) in words.iter().enumerate() {
        let next = words.get(at + 1).map(|word| bare(word)).unwrap_or_default();
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        let digits = word.trim_start_matches(|c: char| c.is_ascii_digit() || ".,:".contains(c));
        let number = word[..word.len() - digits.len()].trim_end_matches(['.', ',']);
        let (hour, minutes) = number.split_once(':').unwrap_or((number, ""));
        let (is_clock, after) = (number.contains(':'), bare(digits));
        let value = |text: &str| text.replace(',', ".").parse::<f64>().ok();
        let Some(hour) = value(hour) else {
            // "an hour" is one of them.
            let one = ["a", "an", "one"].contains(&bare(word).as_str());
            if one
                && amount == 1.0
                && !unit.is_empty()
                && next.starts_with(unit.trim_end_matches('s'))
            {
                return None;
            }
            continue;
        };
        let minutes = value(minutes).unwrap_or(0.0);
        if ![hour, hour + minutes / 60.0, hour + minutes / 100.0].contains(&amount) {
            continue;
        }
        let before = at.checked_sub(1).map(|at| words[at].to_lowercase());
        let led = before.filter(|word| ["at", "until", "till"].contains(&word.as_str()));
        let spaced = after.is_empty() && (is_time(&next) || next == "oclock" || next == "o'clock");
        let ends = after.is_empty() && ["", "and", "but", "then"].contains(&next.as_str());
        if !(is_clock || is_time(&after) || spaced || (led.is_some() && ends)) {
            return None;
        }
        let tail = if spaced {
            format!(" {}", bare(words[at + 1]))
        } else {
            String::new()
        };
        let led = led.map(|word| format!("{word} ")).unwrap_or_default();
        time = Some(format!("{led}{word}{tail}"));
    }
    time
}

/// The one number the person `said`, where `amount` is neither that nor the
/// same in another unit. None when they said more than one or any in words:
/// the amount may be worked out from those.
fn not_said(said: &str, amount: f64) -> Option<&str> {
    const IN_WORDS: &str = "one two three four five six seven eight nine ten eleven twelve \
        fifteen twenty thirty forty fifty sixty ninety hundred thousand dozen couple few half \
        quarter twice double both an none no nothing";
    if plain(said).split(' ').any(|word| is_in(word, IN_WORDS)) {
        return None;
    }
    let mut numbers = said
        .split(|c: char| !(c.is_ascii_digit() || ".,:/-".contains(c)))
        .map(|number| number.trim_matches(|c: char| !c.is_ascii_digit()))
        .filter(|number| !number.is_empty());
    let number = numbers.next().filter(|_| numbers.next().is_none())?;
    // With a comma it is 1,200 or 7,5.
    let read = [number.replace(',', ""), number.replace(',', ".")];
    let values = read.iter().filter_map(|text| text.parse::<f64>().ok());
    let values: Vec<f64> = values.collect();
    let same = |value: &f64| {
        let units = [1.0, 60.0, 1000.0, 1.0 / 60.0, 1.0 / 1000.0];
        units.iter().any(|by| (value * by - amount).abs() < 0.01)
    };
    (!values.is_empty() && !values.iter().any(same)).then_some(number)
}

/// One name for the ways to write a unit of time, so that they add up.
fn same_unit(unit: &str) -> String {
    match unit.to_lowercase().as_str() {
        "min" | "mins" | "minute" | "minutes" => "minutes".into(),
        "h" | "hr" | "hrs" | "hour" | "hours" => "hours".into(),
        other => other.into(),
    }
}

/// `amount` to three decimals at most, with its unit.
fn measure(amount: f64, unit: &str) -> String {
    let amount = (amount * 1000.0).round() / 1000.0;
    format!("{amount} {unit}").trim_end().to_owned()
}

/// The names of the habits saved so far; none when they cannot be read.
pub(super) fn names(root: &Path) -> BTreeSet<String> {
    let (entries, _) = saved(root).unwrap_or_default();
    entries.into_iter().map(|entry| entry.habit).collect()
}

/// Every entry in the vault, and how many list lines are none.
fn saved(root: &Path) -> io::Result<(Vec<Entry>, usize)> {
    let (lines, unread) = lines(root)?;
    let entries = lines.into_iter().map(|(_, entry)| entry);
    Ok((entries.collect(), unread))
}

/// Where a line stands: its file, from the vault's folder, and how it reads.
pub(super) type Place = (String, String);

/// Every entry in the vault with its line, and how many list lines are none.
pub(super) fn lines(root: &Path) -> io::Result<(Vec<(Place, Entry)>, usize)> {
    let (mut entries, mut unread) = (Vec::new(), 0);
    for (path, bytes) in files(root, FOLDER)? {
        let file = vault::relative_path(root, &path);
        for whole in String::from_utf8_lossy(&bytes).lines() {
            let Some(line) = whole.trim().strip_prefix(['-', '*']) else {
                continue;
            };
            match Entry::parse(line.trim()) {
                Some(entry) => entries.push(((file.clone(), whole.to_owned()), entry)),
                None => unread += 1,
            }
        }
    }
    Ok((entries, unread))
}

/// The file of `day`'s year, from the vault's folder.
pub(super) fn file(day: i64) -> String {
    format!("{FOLDER}/{:04}.md", civil_date(day).0)
}

/// One thing the person did.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Entry {
    pub(super) day: i64,
    pub(super) habit: String,
    pub(super) amount: Option<f64>,
    pub(super) unit: String,
    pub(super) detail: String,
}

impl Entry {
    /// Whether it says that they did not do it that day: "No coffee today".
    fn is_not_done(&self) -> bool {
        self.amount == Some(0.0)
    }

    /// Reads `2026-12-22 walk: 30 minutes, in the park`, as the person may
    /// write it too.
    fn parse(line: &str) -> Option<Self> {
        let (day, rest) = line.split_once(' ')?;
        let (habit, rest) = rest.split_once(':').unwrap_or((rest, ""));
        let (habit, rest) = (habit.trim().to_lowercase(), rest.trim());
        if habit.is_empty() {
            return None;
        }
        let (amount, unit, detail) = amount(rest).unwrap_or((None, "", rest));
        Some(Self {
            day: parse_date(day)?,
            habit,
            amount,
            unit: unit.to_owned(),
            detail: detail.to_owned(),
        })
    }
}

/// The number that `text` begins with, its unit and what follows; none when
/// it begins with something else, such as a time of day. A comma inside a
/// number marks thousands before three digits, else the decimals.
fn amount(text: &str) -> Option<(Option<f64>, &str, &str)> {
    let digits = |text: &str| text.bytes().take_while(u8::is_ascii_digit).count();
    let (mut number, mut rest) = (String::new(), text);
    loop {
        let (part, after) = rest.split_at(digits(rest));
        number.push_str(part);
        rest = after;
        match (rest.as_bytes().first(), digits(rest.get(1..).unwrap_or(""))) {
            (Some(b','), 3) => {}
            (Some(b',' | b'.'), 1..) => number.push('.'),
            _ => break,
        }
        rest = &rest[1..];
    }
    let number = number.parse().ok()?;
    if !rest.is_empty() && !rest.starts_with([' ', ',']) && !rest.starts_with(char::is_alphabetic) {
        return None;
    }
    let (unit, detail) = rest.split_once(',').unwrap_or((rest, ""));
    let first = unit.split_whitespace().next().unwrap_or("");
    (!is_time(first)).then(|| (Some(number), unit.trim(), detail.trim()))
}

impl fmt::Display for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", iso(self.day), self.habit)?;
        let amount = self.amount.map(|amount| measure(amount, &self.unit));
        let told = [amount.as_deref(), Some(self.detail.as_str())];
        let told: Vec<&str> = told
            .into_iter()
            .flatten()
            .filter(|t| !t.is_empty())
            .collect();
        if !told.is_empty() {
            write!(f, ": {}", told.join(", "))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Vault;
    use super::*;

    impl Vault {
        fn save(&self, asked: Value) -> ToolResult {
            save_habit(&self.0, "", &asked, parse_date("2026-12-22"))
        }

        fn read(&self, asked: Value) -> String {
            let result = read_habits(&self.0, &asked, parse_date("2026-12-22"));
            assert!(!result.is_error, "{}", result.content);
            result.content
        }

        fn year(&self) -> std::path::PathBuf {
            self.0.join("habits/2026.md")
        }
    }

    #[test]
    fn an_amount_the_person_did_not_say_is_refused() {
        for (said, amount, wrong) in [
            ("I walked 30 minutes", 45.0, Some("30")),
            ("I drank 1,200 ml", 1.0, Some("1,200")),
            ("I walked 30 minutes", 30.0, None),
            ("I walked 2 hours", 120.0, None),
            ("I ran 5k", 5000.0, None),
            ("I slept 7,5 hours", 7.5, None),
            ("I drank 1,200 ml", 1200.0, None),
            ("I slept from 11 to 7", 8.0, None),
            ("On 24 December I walked an hour", 1.0, None),
            ("I walked for two hours on the 24th", 2.0, None),
            ("I slept until 7:30", 7.5, None),
            ("I walked", 45.0, None),
        ] {
            assert_eq!(not_said(said, amount), wrong, "{said}, {amount}");
        }
        let asked = json!({"habit": "walk", "amount": 45});
        let told = entry("I walked 30 minutes", &asked, parse_date("2026-12-22"));
        assert!(told.err().unwrap().starts_with("They said 30, and no"));
        // A unit alone: the number they said would be lost.
        let today = parse_date("2026-12-22");
        let asked = json!({"habit": "run", "unit": "km"});
        let told = entry("I ran 5 km this morning", &asked, today);
        assert!(told.err().unwrap().contains("They said 5:"));
        assert!(entry("I ran some km", &asked, today).is_ok());
    }

    #[test]
    fn what_is_saved_is_one_line_of_markdown_and_is_added_up() {
        let vault = Vault::new();
        assert_eq!(vault.read(json!({})), "No habit is saved yet.");
        let saved = vault.save(json!({"habit": "Walk", "amount": 30, "unit": "minutes"}));
        assert_eq!(
            saved.content,
            "Saved in the habits file, for Tuesday: 2026-12-22 walk: 30 minutes"
        );
        assert_eq!(
            saved.details,
            Some(json!({
                "said": "saved 2026-12-22 walk: 30 minutes",
                "undo": {"file": "habits/2026.md", "line": "- 2026-12-22 walk: 30 minutes"},
            }))
        );
        for asked in [
            json!({"habit": "walk", "amount": 12.5, "unit": "min", "detail": "min", "day": "2026-12-20"}),
            json!({"habit": "meal", "detail": "salad,\nwith bread"}),
            json!({"habit": "sleep: deep", "amount": 7, "unit": "hours", "day": "2025-12-31"}),
            json!({"habit": "bed", "amount": 1, "unit": "am", "day": "Sunday"}),
        ] {
            assert!(!vault.save(asked).is_error);
        }
        let file = std::fs::read_to_string(vault.year()).unwrap();
        let (_, lines) = file.split_once("each time.\n\n").unwrap();
        assert!(file.starts_with("# Habits 2026\n\n"), "{file}");
        assert_eq!(
            lines,
            "- 2026-12-22 walk: 30 minutes\n- 2026-12-20 walk: 12.5 min\n\
             - 2026-12-22 meal: salad, with bread\n- 2026-12-20 bed: 1 am\n"
        );
        assert_eq!(
            vault.read(json!({"from": "2025-12-01"})),
            "Sums:\n- bed: entries 1, days 1\n- meal: entries 1, days 1\n- sleep deep: entries 1, days 1, total 7 hours\n\
             - walk: entries 2, days 2, total 42.5 minutes\nEntries:\n\
             - 2025-12-31 sleep deep: 7 hours\n- 2026-12-20 walk: 12.5 min\n\
             - 2026-12-20 bed: 1 am\n- 2026-12-22 walk: 30 minutes\n\
             - 2026-12-22 meal: salad, with bread"
        );
    }

    #[test]
    fn the_person_can_correct_the_file_in_any_editor() {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join("habits")).unwrap();
        let theirs = "My own words.\n* 2026-12-21 Sleep: 7,5 hours\n- 2026-12-21 steps: 9,500\n\
                      - 2026-12-20 sleep: 23:30 to 7:00\n- 2026-12-19 run: 5km, by the sea\n\
                      - buy new shoes\n- 2026-12-18 stretch";
        std::fs::write(vault.year(), theirs).unwrap();
        assert!(!vault.save(json!({"habit": "nap"})).is_error);
        let file = std::fs::read_to_string(vault.year()).unwrap();
        assert_eq!(file, format!("{theirs}\n- 2026-12-22 nap\n"));
        let read = vault.read(json!({}));
        for told in [
            "- sleep: entries 2, days 2, total 7.5 hours\n",
            "- steps: entries 1, days 1, total 9500\n",
            "- run: entries 1, days 1, total 5 km\n",
            "- 2026-12-20 sleep: 23:30 to 7:00\n",
            "- 2026-12-19 run: 5 km, by the sea\n",
            "\n1 lines in the habits files are not in June's form",
        ] {
            assert!(read.contains(told), "{told} in {read}");
        }
    }

    #[test]
    fn a_file_that_is_no_plain_text_hides_no_habit() {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
        std::fs::write(vault.0.join("habits/._2026.md"), b"\xff\n- x\n").unwrap();
        std::fs::write(
            vault.year(),
            b"- 2026-12-21 meal: caf\xe9\n- 2026-12-21 walk: 5 km\n",
        )
        .unwrap();
        let read = vault.read(json!({"habit": "walk"}));
        assert!(read.ends_with("- 2026-12-21 walk: 5 km"), "{read}");
    }

    #[test]
    fn one_cup_and_two_cups_are_three() {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
        let theirs = "- 2026-12-21 coffee: 1 cup\n- 2026-12-22 coffee: 2 Cups\n\
                      - 2026-12-22 run: 5 km\n- 2026-12-22 run: 20 minutes\n";
        std::fs::write(vault.year(), theirs).unwrap();
        let read = vault.read(json!({}));
        for sum in [
            "days 2, total 3 cups\n",
            "days 1, total 5 km, total 20 minutes\n",
        ] {
            assert!(read.contains(sum), "{read}");
        }
    }

    #[test]
    fn a_question_finds_the_habit_by_its_name_and_days() {
        let vault = Vault::new();
        for (habit, day) in [("walking", 20), ("sleep", 20), ("walk", 22)] {
            let day = format!("2026-12-{day}");
            assert!(!vault.save(json!({"habit": habit, "day": day})).is_error);
        }
        let read = vault.read(json!({"habit": "Walk", "from": "2026-12-01"}));
        assert!(
            read.contains("walking") && !read.contains("sleep"),
            "{read}"
        );
        let read = vault.read(json!({"from": "2026-12-20", "to": "2026-12-21"}));
        assert!(!read.contains("2026-12-22"), "{read}");
        let sunday = vault.read(json!({"habit": "sleep", "from": "last week"}));
        assert!(sunday.contains("2026-12-20 sleep"), "{sunday}");
        for word in ["last", "ever", "All", ""] {
            let ever = vault.read(json!({"habit": "sleep", "from": word}));
            assert_eq!(ever, vault.read(json!({"habit": "sleep"})), "{word}");
        }
        let last = vault.read(json!({"habit": "sleep", "from": "this week"}));
        assert!(last.contains("on Sunday: 2026-12-20 sleep"), "{last}");
        let last = vault.read(json!({"habit": "sleep", "from": "today"}));
        assert!(last.ends_with("The last before them, on Sunday: 2026-12-20 sleep"));
        let none = vault.read(json!({"habit": "swim", "from": "2026-12-01"}));
        assert!(none.ends_with("Habits with entries: sleep, walk, walking."));
        for _ in 0..LISTED {
            assert!(
                !vault
                    .save(json!({"habit": "water", "amount": 0.1}))
                    .is_error
            );
        }
        let many = vault.read(json!({}));
        assert!(
            many.contains("water: entries 40, days 1, total 4\n"),
            "{many}"
        );
        assert!(many.contains("The newest 40 entries:") && !many.contains("- 2026-12-20"));
    }

    #[test]
    fn june_never_says_it_saved_what_it_did_not() {
        let vault = Vault::new();
        let long = "a".repeat(SHORT + 1);
        for asked in [
            json!({"habit": "swim", "day": "2026-12-23"}),
            json!({"habit": "swim", "day": "someday"}),
            json!({"habit": "swim", "amount": -1}),
            json!({"habit": " : "}),
            json!({"habit": long}),
        ] {
            let result = vault.save(asked.clone());
            assert!(result.is_error && result.details.is_none(), "{asked}");
            assert!(result.content.starts_with("Nothing was saved."), "{asked}");
        }
        assert!(save_habit(&vault.0, "", &json!({"habit": "swim"}), None).is_error);
        assert!(!vault.0.join("habits").exists());
    }

    #[cfg(unix)] // Elsewhere June does not know today, so no year's file.
    #[test]
    fn june_says_that_it_cannot_write_the_file() {
        use crate::need::Level;

        let vault = Vault::new();
        assert_eq!(need(&vault.0).level, Level::Ready);
        let year = format!("habits/{:04}.md", civil_date(today().unwrap()).0);
        std::fs::create_dir_all(vault.0.join(year)).unwrap();
        let lacks = need(&vault.0);
        assert_eq!(lacks.level, Level::Limited);
        assert!(lacks.words().unwrap().contains("I can still answer"));
        let refused = save_habit(&vault.0, "", &json!({"habit": "swim"}), today());
        assert!(
            refused
                .content
                .starts_with("Nothing was saved: June cannot write")
        );
    }
    #[test]
    fn a_time_of_day_is_no_amount() {
        let time = |said, amount, unit| time_of_day(said, amount, unit);
        for (said, amount, is) in [
            ("I walked 30 minutes today and slept at 1am.", 1.0, "at 1am"),
            ("Slept at 1 a.m. again", 1.0, "at 1 am"),
            ("went to bed at 1:30", 1.5, "at 1:30"),
            ("I slept until 7.", 7.0, "until 7"),
            ("Up at 7 o'clock!", 7.0, "at 7 o'clock"),
            ("11pm bed", 11.0, "11pm"),
        ] {
            assert_eq!(time(said, amount, "hours").as_deref(), Some(is), "{said}");
        }
        for (said, amount) in [
            ("Slept 6 hours, from 1am.", 6.0),
            ("Slept from 11pm to 7am.", 8.0),
            ("I walked 1 hour at 1am.", 1.0),
            ("I walked an hour at 1am.", 1.0),
            ("Ran at 7 km an hour", 7.0),
            ("Drank 300ml at 3", 300.0),
        ] {
            assert_eq!(time(said, amount, "hours"), None, "{said}");
        }
        let vault = Vault::new();
        let asked = json!({"habit": "sleep", "amount": 1, "unit": "hour"});
        let today = parse_date("2026-12-22");
        let saved = save_habit(&vault.0, "I slept at 1am.", &asked, today);
        assert!(
            saved.content.ends_with("sleep: at 1am"),
            "{}",
            saved.content
        );
    }
    #[test]
    fn what_others_did_is_no_habit_of_theirs() {
        let vault = Vault::new();
        let today = parse_date("2026-12-22");
        let save = |said: &str, asked: Value| save_habit(&vault.0, said, &asked, today);
        for (said, habit) in [
            ("It rained all morning.", "rain"),
            ("My sister has a new job.", "sister"),
            ("Tom is turning forty this year.", "tom"),
            ("My train was late again.", "train"),
        ] {
            let result = save(said, json!({"habit": habit, "detail": said}));
            assert!(result.is_error && result.content.contains("not something they did"));
        }
        for (said, habit) in [
            ("I meditated today.", "meditate"),
            ("Did my stretches", "stretch"),
            ("My lunch was soup", "meal"),
            ("My walk was lovely", "walk"),
        ] {
            assert!(!save(said, json!({"habit": habit})).is_error, "{said}");
        }
        // With a number it is counted, and so is a habit they have saved.
        let chess = json!({"habit": "chess", "amount": 2, "unit": "games"});
        assert!(!save("My chess tonight: 2 games", chess).is_error);
        assert!(!save("My chess was fun", json!({"habit": "chess"})).is_error);
    }

    #[test]
    fn what_another_person_did_is_not_saved_even_with_a_number() {
        let vault = Vault::new();
        let of = |said: &str, habit: &str| {
            let asked = json!({"habit": habit, "amount": 10, "unit": "hours"});
            save_habit(&vault.0, said, &asked, parse_date("2026-12-22"))
        };
        for said in [
            "My brother slept ten hours.",
            "She slept ten hours.",
            "His wife slept 10 hours.",
        ] {
            assert_eq!(of(said, "sleep").content, ANOTHERS, "{said}");
        }
        for said in [
            "My sleep was ten hours.",
            "My brother and I slept ten hours.",
            "My brother let me sleep ten hours.",
            "The night was good, ten hours.",
        ] {
            assert!(!of(said, "sleep").is_error, "{said}");
        }
    }

    #[test]
    fn a_past_day_that_they_named_is_never_lost() {
        let today = parse_date("2026-12-24"); // A Thursday.
        let day = |said: &str, asked: Value| {
            let vault = Vault::new();
            let result = save_habit(&vault.0, said, &asked, today);
            assert!(!result.is_error, "{said}: {}", result.content);
            result.content
        };
        let run = || json!({"habit": "run", "amount": 5, "unit": "km"});
        for (said, date) in [
            ("Yesterday I ran 5 km.", "2026-12-23"),
            ("Ran 5 km the day before yesterday", "2026-12-22"),
            ("I ran 5 km on Sunday.", "2026-12-20"),
            ("Sunday: ran 5 km", "2026-12-20"),
            ("I ran 5 km last Thursday", "2026-12-17"),
            // Today, or no one day.
            ("I ran 5 km.", "2026-12-24"),
            ("I ran 5 km today, yesterday I rested.", "2026-12-24"),
            ("Ran 5 km this morning, not like on Sunday", "2026-12-24"),
            ("Ran 5 km, more than yesterday", "2026-12-24"),
            ("Ran 5 km, the first time since Sunday", "2026-12-24"),
            ("Did my Sunday run, 5 km", "2026-12-24"),
        ] {
            let told = day(said, run());
            assert!(told.contains(&format!(": {date} run")), "{said}: {told}");
        }
        // The model also fills in today; another day that it read stays.
        let mut asked = run();
        asked["day"] = json!("today");
        assert!(day("Yesterday I ran 5 km.", asked.clone()).contains(": 2026-12-23 run"));
        asked["day"] = json!("2026-12-01");
        assert!(day("Yesterday I ran 5 km.", asked.clone()).contains(": 2026-12-01 run"));
        asked["day"] = json!("the day before yesterday");
        assert!(day("Ran 5 km two days ago", asked).contains(": 2026-12-22 run"));
    }

    #[test]
    fn a_day_without_a_habit_is_no_day_of_it() {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join(FOLDER)).unwrap();
        let lines = "- 2026-12-19 run: 5 km\n- 2026-12-20 run: 0 km\n- 2026-12-21 run: 0\n";
        std::fs::write(vault.year(), lines).unwrap();
        let read = vault.read(json!({"habit": "run"}));
        assert!(
            read.contains("- run: entries 3, days 1, days without it 2, total 5 km\n"),
            "{read}"
        );
        let last = vault.read(json!({"habit": "run", "from": "today"}));
        assert!(
            last.ends_with("on Saturday: 2026-12-19 run: 5 km"),
            "{last}"
        );
    }

    #[test]
    fn a_zero_that_nobody_said_is_left_out() {
        let vault = Vault::new();
        let today = parse_date("2026-12-22");
        let soup = json!({"habit": "meal", "amount": 0, "unit": "none", "detail": "soup"});
        let saved = save_habit(&vault.0, "Had soup for dinner.", &soup, today).content;
        assert!(saved.ends_with("meal: soup"), "{saved}");
        let none = json!({"habit": "coffee", "amount": 0, "unit": "cups"});
        let saved = save_habit(&vault.0, "No coffee today!", &none, today).content;
        assert!(saved.ends_with("coffee: 0 cups"), "{saved}");
    }
}
