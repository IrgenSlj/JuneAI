//! Changing what is saved, when the person's own words ask for it. The tool
//! that saves such a thing then puts the new line where the old one was. June
//! picks the old one in code, and asks when more than one fits.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;

use june_agent::ToolResult;
use june_core::parse_date;
use serde_json::Value;

use super::claims::{TAKES, is_in};
use super::notes::{self, Note, is_same, plain, telling};
use super::reminders::{self, Place, Reminder};
use super::when::{DAY, Minute, moved};
use super::{habits, iso, kept, undo};
use crate::clock::weekday;
use crate::vault;

/// What the person wants done to a thing they saved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wish {
    Change,
    Out,
    /// Words for it, but it may as well be something new.
    Unclear,
}

/// Words before a request that say nothing of it.
const POLITE: &str = "actually also and can could hey june no now ok okay oops please sorry then \
     will would yes you";
const CHANGES: &str = "change correct edit fix move postpone push replace reschedule update";
pub(super) const OUTS: &str = "cancel delete erase remove undo";
const WHICH: &str = "all it last my one our that the them this today todays what yesterday \
     yesterdays";

/// What a save tool answers when something should go.
pub(super) const CALL_OUT: &str = "Nothing was saved. They want something taken out: call take_out \
     for that.";
pub(super) const UNCLEAR: &str = "Nothing was saved or changed. Do they want an entry changed, or \
     another one saved? Ask them in one short question.";
/// What the model reads when several things fit: an answer such as "the
/// second" would not tell a tool that a change is meant.
const ASK_WHICH: &str = "Ask them to say it again with the one they mean, by its day, its time or \
     its number.";

/// What the person asks for in `said`: as what they begin with, or, when a
/// line may only add up, `anywhere` in it.
pub(super) fn wish(said: &str, anywhere: bool) -> Option<Wish> {
    let parts = said.split_inclusive(['.', '!', '?', ',', ';', ':', '\n']);
    let parts: Vec<String> = parts.map(plain).filter(|part| !part.is_empty()).collect();
    let mut asked = false;
    for part in &parts {
        let words: Vec<&str> = part.split(' ').collect();
        let polite = words.iter().take_while(|word| is_in(word, POLITE)).count();
        let begins = asks(&words[polite..]);
        let wants = (1..words.len())
            .filter(|at| matches!(words[..*at], [.., wish, "to"] if is_in(wish, "like need want")));
        let wants = wants.filter_map(|at| asks(&words[at..])).next();
        if let Some(wish) = begins.or(wants) {
            return Some(wish);
        }
        // The first that says something is what they begin with.
        if polite < words.len() {
            if !anywhere {
                return None;
            }
            let unclear = |at: usize| words[at - 1] != "to" && asks(&words[at..]).is_some();
            asked |= (1..words.len()).any(unclear) || words.contains(&"mistake");
        }
    }
    asked.then_some(Wish::Unclear)
}

/// What `words` ask for, if they begin with that.
fn asks(words: &[&str]) -> Option<Wish> {
    let (verb, rest) = words.split_first()?;
    let names = rest.first().is_some_and(|word| is_in(word, WHICH));
    // "Take the walk out", and "change walk to 45".
    if *verb == "take" && rest.iter().take(6).skip(1).any(|word| *word == "out") && names {
        return Some(Wish::Out);
    }
    let to = rest.iter().skip(1).any(|word| is_in(word, "from into to"));
    if is_in(verb, OUTS) && (names || rest.len() < 5) {
        return Some(Wish::Out);
    }
    (is_in(verb, CHANGES) && (names || to)).then_some(Wish::Change)
}

/// Changes the entry of a habit to what `asked` says; what it leaves out stays.
pub(super) fn habit(root: &Path, said: &str, asked: &Value, today: Option<i64>) -> ToolResult {
    let new = match habits::entry(said, asked, today) {
        Ok(new) => new,
        Err(why) => return nothing(&why),
    };
    let mut fits = match habits::lines(root) {
        Ok((lines, _)) => lines,
        Err(error) => return nothing(&format!("June cannot read the habits: {error}.")),
    };
    fits.retain(|(_, entry)| habits::is_named(&entry.habit, &new.habit));
    let Some(newest) = fits.iter().map(|(_, entry)| entry.day).max() else {
        let names = Vec::from_iter(habits::names(root)).join(", ");
        return nothing(&format!(
            "No entry of {} is saved. Habits with entries: {names}. Tell them.",
            new.habit
        ));
    };
    // A small model fills in today where they named no day.
    let day = asked["day"].as_str().unwrap_or_default().trim();
    let is_today = today == Some(new.day);
    let is_said = |word: &str| plain(said).split(' ').any(|told| told == word);
    let named = !day.is_empty() && (!is_today || is_said("today") || said.contains(day));
    let on = |day: i64| fits.iter().filter(move |(_, entry)| entry.day == day);
    let mut day = if named { new.day } else { newest };
    let same = |entry: &habits::Entry| {
        (new.amount.is_none() || new.amount == entry.amount)
            && (new.detail.is_empty() || new.detail == entry.detail)
    };
    // "Move my walk to yesterday": only the day is new.
    let moves = named && on(day).next().is_none() && newest + 7 > day;
    if moves && on(newest).all(|(_, entry)| same(entry)) {
        day = newest;
    }
    if on(day).next().is_none() {
        return nothing(&format!(
            "No entry of {} is saved for {} {}. The newest is for {} {}. Tell them.",
            new.habit,
            weekday(day),
            iso(day),
            weekday(newest),
            iso(newest)
        ));
    }
    fits.retain(|(_, entry)| entry.day == day);
    narrow(&mut fits, said, new.amount);
    let ((file, line), old) = match one(fits, |(_, entry)| entry.to_string()) {
        Ok(one) => one,
        Err(which) => return nothing(&which),
    };
    let mut to = old.clone();
    if named {
        to.day = new.day;
    }
    if new.amount.is_some() {
        to.amount = new.amount;
        if !new.unit.is_empty() {
            to.unit = new.unit;
        }
    }
    if !new.detail.is_empty() {
        to.detail = new.detail;
    }
    if to == old {
        return ToolResult::ok(&format!("It reads so already: {old}"));
    }
    let head = habits::head(to.day);
    let (at, new) = (habits::file(to.day), format!("- {to}"));
    let changed = undo::change_line(root, &file, &line, Some((&at, &head, &new)));
    let content = format!(
        "Changed in the habits file, for {}: {to}. Before, it was: {old}",
        weekday(to.day)
    );
    told(changed, &content, format!("changed {old} to {to}"))
}

/// Keeps of `fits` those with a number that the person `said`, besides the
/// `new` one, if any has.
pub(super) fn narrow(fits: &mut Vec<(habits::Place, habits::Entry)>, said: &str, new: Option<f64>) {
    let numbers = numbers(said);
    let told = |entry: &habits::Entry| {
        let amount = entry.amount.filter(|_| entry.amount != new);
        amount.is_some_and(|amount| numbers.contains(&amount))
    };
    if fits.iter().any(|(_, entry)| told(entry)) {
        fits.retain(|(_, entry)| told(entry));
    }
}

fn numbers(said: &str) -> Vec<f64> {
    let words = said.split_whitespace().filter_map(|word| {
        let word = word.trim_start_matches(|c: char| !c.is_ascii_digit());
        let end = word.find(|c: char| !c.is_ascii_digit() && c != '.' && c != ',');
        let number = word[..end.unwrap_or(word.len())].trim_end_matches(['.', ',']);
        number.replace(',', ".").parse().ok()
    });
    words.collect()
}

/// The only one of `fits`, or the last of several that read the same; else
/// what to ask.
pub(super) fn one<T>(mut fits: Vec<T>, reads: impl Fn(&T) -> String) -> Result<T, String> {
    let read: BTreeSet<String> = fits.iter().map(&reads).collect();
    if read.len() > 1 {
        let read: Vec<String> = fits.iter().rev().take(10).map(&reads).collect();
        return Err(format!(
            "{} fit:\n- {}\n{ASK_WHICH}",
            fits.len(),
            read.join("\n- ")
        ));
    }
    fits.pop()
        .ok_or_else(|| "Nothing fits. Tell them.".to_owned())
}

/// Moves the open reminder that `text` and `said` tell of to the time `at`,
/// or has it say `text` when they give no time. None when no reminder fits
/// and they ask for one. The caller holds the reminders' lock.
pub(super) fn reminder(
    root: &Path,
    said: &str,
    text: &str,
    at: &str,
    now: Minute,
) -> Option<ToolResult> {
    let open = match reminders::open(root) {
        Ok((open, _)) => open,
        Err(error) => {
            return Some(nothing(&format!(
                "June cannot read its reminders: {error}."
            )));
        }
    };
    let all: Vec<Reminder> = open.iter().map(|(_, reminder)| reminder.clone()).collect();
    let fits = about(open, &format!("{text} {said}"));
    if fits.is_empty() {
        let asks = plain(said)
            .split(' ')
            .any(|word| is_in(word, "remind alarm"));
        return (!asks).then(|| nothing(&none_open(&all)));
    }
    let (place, old) = match one(fits, |(_, reminder)| told_at(reminder)) {
        Ok(one) => one,
        Err(which) => return Some(nothing(&which)),
    };
    let mut new = old.clone();
    if at.trim().is_empty() {
        text.clone_into(&mut new.text);
    } else {
        match moved(at, old.at, now) {
            Ok(at) => new.at = at,
            Err(why) => return Some(nothing(&why)),
        }
    }
    let set = told_at(&new);
    if all.contains(&new) {
        return Some(ToolResult::ok(&format!("It is set so already: {set}")));
    }
    let day = new.at.div_euclid(DAY);
    let (file, head, line) = (reminders::file(day), reminders::head(day), new.line());
    let from = vault::relative_path(root, &place.path);
    let changed = undo::change_line(root, &from, &place.line, Some((&file, &head, &line)));
    let content = format!(
        "Reminder changed. It is now set for {set}. Before, it was: {}",
        told_at(&old)
    );
    Some(told(
        changed,
        &content,
        format!("Reminder changed to {set}"),
    ))
}

/// The `open` reminders that share the most telling words with `words`; the
/// only one there is when `words` tell of none.
pub(super) fn about(open: Vec<(Place, Reminder)>, words: &str) -> Vec<(Place, Reminder)> {
    let words = subject(words);
    if words.is_empty() && open.len() == 1 {
        return open;
    }
    best(open, |(_, reminder)| {
        shared(&telling(&reminder.text), &words)
    })
}

pub(super) fn told_at(reminder: &Reminder) -> String {
    format!("{}: {}", reminders::on(reminder.at), reminder.text)
}

pub(super) fn none_open(open: &[Reminder]) -> String {
    let open: Vec<String> = open.iter().take(10).map(told_at).collect();
    match open.len() {
        0 => "No reminder is set. Tell them.".to_owned(),
        _ => format!(
            "No reminder fits. These are set:\n- {}\n{ASK_WHICH}",
            open.join("\n- ")
        ),
    }
}

/// The telling words of `text` that name a thing: not the request, a day or a
/// time.
pub(super) fn subject(text: &str) -> BTreeSet<String> {
    const ASKS: &str = "alarm entry habit instead reminder reminders take mark";
    let is_day = |word: &str| (0..7).any(|day| weekday(day).to_lowercase() == word);
    let mut words = telling(text);
    words.retain(|word| {
        let asks = [CHANGES, OUTS, ASKS, TAKES]
            .iter()
            .any(|list| is_in(word, list));
        let is_number = word.starts_with(|c: char| c.is_ascii_digit());
        !asks && !is_number && !is_day(word)
    });
    words
}

pub(super) fn shared(words: &BTreeSet<String>, asked: &BTreeSet<String>) -> usize {
    let is_asked = |word: &&String| asked.iter().any(|asked| is_same(asked, word));
    words.iter().filter(is_asked).count()
}

/// Those of `things` with the highest `score`, if that is above none.
pub(super) fn best<T>(things: Vec<T>, score: impl Fn(&T) -> usize) -> Vec<T> {
    let most = things.iter().map(&score).max().unwrap_or(0);
    let fits = things.into_iter().filter(|thing| score(thing) == most);
    fits.filter(|_| most > 0).collect()
}

/// Has the note that `title` or else `said` names hold `text`. June changes a
/// note of one line; in a longer one it would lose what the model left out.
pub(super) fn note(root: &Path, said: &str, title: &str, text: &str) -> ToolResult {
    let note = match named_note(root, title, said) {
        Ok(note) => note,
        Err(why) => return nothing(&why),
    };
    let lines: Vec<&str> = note
        .text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let body = match lines[..] {
        [head, body] if head.starts_with('#') => body,
        [body] if !body.starts_with('#') => body,
        _ => {
            return nothing(&format!(
                "The note {} has several lines, and June changes only a note of one. Tell them \
                 to change it in that file.",
                note.file
            ));
        }
    };
    if body == text {
        return ToolResult::ok(&format!("The note {} reads so already.", note.file));
    }
    let at = note.text.rfind(body).unwrap_or_default();
    let end = &note.text[at + body.len()..];
    let new = format!("{}{text}{end}", &note.text[..at]);
    let changed = undo::change_note(root, &note.file, &note.text, Some(&new));
    let content = format!(
        "Changed in the vault, in {}: {text}\nBefore, it was: {body}",
        note.file
    );
    told(
        changed,
        &content,
        format!("changed {}: {}", note.file, notes::start(text)),
    )
}

/// The one note that fits `title` best, or else `said`.
pub(super) fn named_note(root: &Path, title: &str, said: &str) -> Result<Note, String> {
    let read =
        || notes::read(root).map_err(|error| format!("June cannot read the notes: {error}."));
    let named = |words: &str| -> Result<Vec<Note>, String> {
        let words = subject(words);
        Ok(best(read()?, |note| shared(&telling_title(note), &words)))
    };
    let mut fits = named(title)?;
    if fits.is_empty() {
        fits = named(said)?;
    }
    if fits.is_empty() {
        let mut files: Vec<String> = read()?.into_iter().map(|note| note.file).collect();
        files.sort();
        files.reverse();
        files.truncate(10);
        return Err(match files.len() {
            0 => "There is no note yet. Tell them.".to_owned(),
            _ => format!(
                "No note has such a title. The newest: {}. {ASK_WHICH}",
                files.join(", ")
            ),
        });
    }
    let note = one(fits, |note| note.file.clone())?;
    if note.file.matches('/').count() > 1 {
        return Err(format!(
            "The note {} is in a folder of theirs, where June changes nothing. Tell them to open \
             that file.",
            note.file
        ));
    }
    Ok(note)
}

fn telling_title(note: &Note) -> BTreeSet<String> {
    // A sentence of its own, or a name in it would count only when long.
    let words = plain(&note.title());
    let words = words.split(' ').filter(|word| word.chars().count() > 2);
    let words = words.filter(|word| parse_date(word).is_none());
    words.map(str::to_owned).collect()
}

pub(super) fn nothing(why: &str) -> ToolResult {
    ToolResult::error(&format!("Nothing was changed. {why}"))
}

/// The result of a change that June's code has read back from the file.
pub(super) fn told(changed: io::Result<Option<Value>>, content: &str, said: String) -> ToolResult {
    match changed {
        Ok(Some(undo)) => kept(content, said, undo),
        Ok(None) => nothing("June cannot find it in the file any more. Tell them to look there."),
        Err(error) => nothing(&format!(
            "June cannot write in that file: {error}. Tell them."
        )),
    }
}

#[cfg(test)]
mod tests;
