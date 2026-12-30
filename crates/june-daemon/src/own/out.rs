//! Taking out one thing the person saved, or ticking a reminder, when their
//! own words ask for it.

use std::path::Path;

use june_agent::{ToolDef, ToolEffect, ToolResult};
use serde_json::{Value, json};

use super::change::{
    OUTS, Wish, about, named_note, narrow, none_open, nothing, one, shared, subject, told, told_at,
    wish,
};
use super::claims::is_in;
use super::notes::{asks_for, is_same, plain, telling};
use super::{Run, habits, iso, past_day, reminders, today, undo};
use crate::vault;

pub(super) const TAKE_OUT: &str = "take_out";

const ALSO: &str = "clear done drop forget mark mistake out scrap take tick";
const UNASKED: &str = "Nothing was taken out: they did not ask for that. Answer what they said.";
const CHANGE: &str = "Nothing was taken out: they want it changed. Call save_habit with the new \
     value, or save_note or set_reminder for those. It takes the old one's place.";
const ONE_AT_A_TIME: &str = "June takes out one thing at a time. Say so, and ask which one goes \
     first.";

pub(super) fn tool() -> (ToolDef, Run) {
    let out = super::tool(
        TAKE_OUT,
        "Take out one thing the person saved: a habit entry, a reminder or a note. Only when they \
         ask to delete, remove or cancel it, or say that a reminder is done.",
        ToolEffect::Write,
        json!({
            "what": {"type": "string", "description": "What to take out, in a few words, such as walk, dentist reminder or boiler note"},
            "day": {"type": "string", "description": "The day of a habit entry in their own word, such as yesterday. Leave out if they named none"},
        }),
        &["what"],
    );
    (out, |root, said, call| {
        take_out(root, said, &call.arguments, today())
    })
}

fn take_out(root: &Path, said: &str, asked: &Value, today: Option<i64>) -> ToolResult {
    let what = asked["what"].as_str().unwrap_or_default();
    let words = plain(said);
    let says = |list: &str| words.split(' ').any(|word| is_in(word, list));
    if wish(said, true) == Some(Wish::Change) {
        return ToolResult::error(CHANGE);
    }
    if !asks_for(said, OUTS) && !says(ALSO) && !picks(&words) {
        return ToolResult::error(UNASKED);
    }
    if says("all every everything") {
        return nothing(ONE_AT_A_TIME);
    }
    let both = plain(&format!("{what} {said}"));
    let names = |list: &str| both.split(' ').any(|word| is_in(word, list));
    if names("alarm reminder reminders") {
        return take_reminder(root, what, said).unwrap_or_else(|open| nothing(&open));
    }
    if names("note notes") {
        return take_note(root, what, said);
    }
    match take_habit(root, what, said, asked["day"].as_str(), today) {
        Some(taken) => taken,
        None => match take_reminder(root, what, said) {
            Ok(taken) => taken,
            Err(_) => take_note(root, what, said),
        },
    }
}

/// Whether the plain `words` only answer June's question which of several
/// goes: "the one about Piet".
fn picks(words: &str) -> bool {
    let words: Vec<&str> = words.split(' ').collect();
    matches!(words[..], ["the" | "that", "one", by, ..] if words.len() < 8
        && is_in(by, "about at called for from in named of on with"))
}

/// Takes out an entry of the habit that `what` names; none if none fits.
fn take_habit(
    root: &Path,
    what: &str,
    said: &str,
    day: Option<&str>,
    today: Option<i64>,
) -> Option<ToolResult> {
    let mut fits = match habits::lines(root) {
        Ok((lines, _)) => lines,
        Err(error) => return Some(nothing(&format!("June cannot read the habits: {error}."))),
    };
    let named = plain(what);
    let named: Vec<&str> = named.split(' ').collect();
    let words = subject(what);
    let is_it = |entry: &habits::Entry| {
        let habit = plain(&entry.habit);
        let name = |word: &str| {
            named
                .iter()
                .any(|named| *named == word || is_same(named, word))
        };
        habit.split(' ').all(name) || shared(&telling(&entry.detail), &words) > 0
    };
    fits.retain(|(_, entry)| is_it(entry));
    let newest = fits.iter().map(|(_, entry)| entry.day).max()?;
    let day = match day.map(str::trim).filter(|day| !day.is_empty()) {
        None => newest,
        Some(day) => match past_day(day, today) {
            Ok(day) => day,
            Err(why) => return Some(nothing(&why)),
        },
    };
    fits.retain(|(_, entry)| entry.day == day);
    if fits.is_empty() {
        return Some(nothing(&format!(
            "No such entry is saved for {}. The newest is for {}. Tell them.",
            iso(day),
            iso(newest)
        )));
    }
    narrow(&mut fits, said, None);
    let ((file, line), entry) = match one(fits, |(_, entry)| entry.to_string()) {
        Ok(one) => one,
        Err(which) => return Some(nothing(&which)),
    };
    let taken = undo::change_line(root, &file, &line, None);
    let content = format!("Taken out of the habits file: {entry}");
    Some(told(taken, &content, format!("took out {entry}")))
}

/// Takes out the open reminder that `what` or else `said` tells of, or ticks
/// it when it is done; else why it did not.
fn take_reminder(root: &Path, what: &str, said: &str) -> Result<ToolResult, String> {
    let _guard = reminders::LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let open = || {
        let open = reminders::open(root);
        open.map(|(open, _)| open)
            .map_err(|error| format!("June cannot read its reminders: {error}."))
    };
    let mut fits = about(open()?, what);
    if fits.is_empty() {
        fits = about(open()?, said);
    }
    if fits.is_empty() {
        let all: Vec<_> = open()?.into_iter().map(|(_, reminder)| reminder).collect();
        return Err(none_open(&all));
    }
    let (place, reminder) = match one(fits, |(_, reminder)| told_at(reminder)) {
        Ok(one) => one,
        Err(which) => return Ok(nothing(&which)),
    };
    let file = vault::relative_path(root, &place.path);
    let set = told_at(&reminder);
    let is_done = |word: &str| is_in(word, "did done tick");
    if plain(said).split(' ').any(is_done) {
        let line = place.line.replacen("[ ]", "[x]", 1);
        let ticked = undo::change_line(root, &file, &place.line, Some((&file, "", &line)));
        let content = format!("Reminder ticked as done: {set}");
        return Ok(told(ticked, &content, content.clone()));
    }
    let taken = undo::change_line(root, &file, &place.line, None);
    let content = format!("Reminder taken out: {set}");
    Ok(told(taken, &content, content.clone()))
}

fn take_note(root: &Path, what: &str, said: &str) -> ToolResult {
    let note = match named_note(root, what, said) {
        Ok(note) => note,
        Err(why) => return nothing(&why),
    };
    let taken = undo::change_note(root, &note.file, &note.text, None);
    let content = format!("Note taken out: {}", note.file);
    told(taken, &content, format!("took out {}", note.file))
}
