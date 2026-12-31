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

mod said;
use said::*;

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
    // Two hours are not 120 hours, whatever the model worked out.
    if let (Some(told), Some((long, of))) = (amount, length_said(said)) {
        let minutes = |amount: f64, unit: &str| match &same_unit(unit)[..] {
            "minutes" => Some(amount),
            "hours" => Some(amount * 60.0),
            _ => None,
        };
        let same = |told: f64| Some((told - minutes(long, of)?).abs() < 0.01);
        if minutes(told, &unit).and_then(same) == Some(false) {
            (amount, unit) = (Some(long), of.to_owned());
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
mod tests;
