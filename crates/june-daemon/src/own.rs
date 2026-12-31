//! June's own tools: what June does itself, as code in the daemon.
//!
//! A tool has MCP's shape: a name in lower case and `_`, a description that
//! says when to call it, and a flat JSON Schema for its arguments. Its data
//! are Markdown files in the vault that any editor opens. A family has two
//! tools, one that writes and one that reads, and a need in
//! [`readiness`](crate::readiness); one tool takes out of them all. What a call did is told by its result
//! and shown to the person in words from here, never from the model.

use std::collections::BTreeSet;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::PoisonError;

use june_agent::{Call, Doubt, Entry, Refute, ToolDef, ToolEffect, ToolResult};
use june_core::{civil_date, parse_date};
use june_llm::{Part, ToolSpec};
use june_runtime::rights;
use serde_json::{Value, json};

use crate::clock::{self, weekday};
use crate::disk;
use crate::need::{Level, Need};

mod about;
pub(crate) mod answers;
pub(crate) mod asks;
mod change;
mod claims;
pub(crate) mod day;
pub(crate) mod habits;
pub(crate) mod heard;
pub(crate) mod me;
pub(crate) mod notes;
#[cfg(test)]
mod odd;
mod out;
mod programs;
mod refusals;
pub(crate) mod reminders;
pub(crate) mod skills;
mod undo;
pub(crate) mod web;
mod when;

pub(crate) use about::{Moment, refused};
pub(crate) use refusals::Hold;
pub(crate) use undo::take_back;

/// What performs a call on the vault at a folder, for the message that the
/// person sent.
pub(crate) type Run = fn(&Path, &str, &Call) -> ToolResult;

/// Every tool June ships for the person's things. The core June writes into a
/// new vault allows these names, [`about_june`] and [`read_skill`], and a test holds the two
/// together.
pub(crate) fn tools() -> Vec<(ToolDef, Run)> {
    let families = [habits::tools(), notes::tools(), reminders::tools()];
    families
        .into_iter()
        .flatten()
        .chain([out::tool()])
        .collect()
}

/// The tool in which June tells of itself, and what performs a call to it.
pub(crate) fn about_june() -> (ToolDef, fn(&Moment, &Call) -> ToolResult) {
    (about::def(), about::tell)
}

/// The tool that sets how long June's answers are, and what performs its calls.
pub(crate) fn set_answers() -> (ToolDef, fn(&Moment, &Call) -> ToolResult) {
    (answers::def(), answers::set)
}

/// The tool that opens a skill of the person's, and what performs its calls.
pub(crate) fn read_skill() -> (ToolDef, fn(&Moment, &Call) -> ToolResult) {
    (skills::def(), skills::tell)
}

/// The tool that reads what a search of the web brought, and what performs its
/// calls.
pub(crate) fn read_search() -> (ToolDef, fn(&Moment, &Call) -> ToolResult) {
    (web::read(), web::tell)
}

/// The tool that searches the web once the person has said yes.
pub(crate) fn search_web() -> ToolDef {
    web::search()
}

/// The calls June's own code makes before the model reads the message of `now`:
/// into June itself for a question about June, or else into the skill it asks
/// for, a program of the person's and the notes that may answer it. A small model
/// says that it does not know, and offers to look, where it should look. A
/// model elsewhere gets a note only when it asks for one.
pub(crate) async fn first_look(now: &Moment) -> Vec<Call> {
    let offers = |name: &str| offers(&now.offered, name);
    if offers(answers::SET)
        && let Some(change) = answers::first_look(&now.said)
    {
        return vec![change];
    }
    if let Some(search) = web::first_look(now) {
        return vec![search];
    }
    if let Some(call) = now.again.as_ref().filter(|call| offers(&call.name)) {
        return vec![call.clone()];
    }
    if now.route.leaves_device {
        return Vec::new();
    }
    if offers(about::ABOUT)
        && let Some(look) = about::first_look(&now.said, &now.refused)
    {
        return vec![look];
    }
    if offers(habits::SAVE) {
        let (root, message) = (now.root.clone(), now.said.clone());
        let look = move || change::first_look(&root, &message);
        if let Some(call) = tokio::task::spawn_blocking(look).await.ok().flatten() {
            return vec![call];
        }
    }
    let skill = offers(skills::READ).then(|| skills::first_look(&now.said, &now.skills));
    let skill = skill.flatten().into_iter();
    let skill = skill.chain(programs::first_look(&now.said, &now.offered));
    if !offers(notes::FIND) {
        return skill.collect();
    }
    let (root, message) = (now.root.clone(), now.said.clone());
    let look = move || notes::first_look(&root, &message, &habits::names(&root));
    let note = tokio::task::spawn_blocking(look).await.ok().flatten();
    skill.chain(note).collect()
}

/// What doubts a reply to `message`: it says that June saved something, and
/// no tool among those `offered` did; or it refuses, and none was tried; or
/// it has no words, and no tool changed anything either.
pub(crate) fn refute(offered: &[ToolDef], message: &str) -> Refute {
    let write = offered.iter().filter(|def| !def.read_only());
    let write: BTreeSet<String> = write.map(|def| def.spec().name.clone()).collect();
    let untrue = claims::refute(message, write.clone());
    Box::new(move |entries| {
        let text = untrue.as_ref().and_then(|untrue| untrue(entries));
        let refused = || refusals::refused(entries).then_some(Doubt::Refused);
        let silent = || is_silent(entries, &write).then_some(Doubt::Silent);
        text.map(Doubt::Untrue).or_else(refused).or_else(silent)
    })
}

/// Whether the run's last reply is empty and the person has nothing else to
/// look at: after a change, its card says what happened.
fn is_silent(entries: &[Entry], write: &BTreeSet<String>) -> bool {
    let words = |part: &Part| matches!(part, Part::Text(text) if !text.trim().is_empty());
    let Some((Entry::Assistant { parts, .. }, before)) = entries.split_last() else {
        return false;
    };
    let did = |entry: &Entry| {
        matches!(entry, Entry::Result { name, result, .. }
            if !result.is_error && write.contains(name))
    };
    !parts.iter().any(words) && !before.iter().any(did)
}

/// Whether a task offered these tools may save what the person said.
pub(crate) fn may_save(offered: &[ToolDef]) -> bool {
    offers(offered, notes::SAVE)
}

/// Whether the tool `name` is among those `offered`.
pub(crate) fn offers(offered: &[ToolDef], name: &str) -> bool {
    offered.iter().any(|def| def.spec().name == name)
}

/// Shortens what June said of its own saves in an earlier exchange, for the
/// model that reads it again, and leaves out the pages that June read there.
pub(crate) fn quiet(mut entries: Vec<Entry>) -> Vec<Entry> {
    claims::quiet(&mut entries);
    web::put_away(&mut entries);
    entries
}

/// The tool `name`, with its arguments as JSON Schema properties.
fn tool(
    name: &str,
    description: &str,
    effect: ToolEffect,
    properties: Value,
    required: &[&str],
) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: description.into(),
        parameters: json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        }),
    };
    ToolDef::new(spec, vec![effect]).expect("June's own schemas compile")
}

/// `text` on one line, or an error once it has more than `most` letters.
fn line(text: &str, most: usize) -> Result<String, String> {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() > most {
        return Err(format!("`{line}` is too long; use at most {most} letters."));
    }
    Ok(line)
}

/// Adds `line` to the file `name` in the vault at `root`, which begins with
/// `head` when it is new.
fn add_line(root: &Path, name: &str, head: &str, line: &str) -> io::Result<()> {
    let _guard = undo::FILES.lock().unwrap_or_else(PoisonError::into_inner);
    put_line(root, name, head, line)
}

/// The same for who holds the lock of the files.
fn put_line(root: &Path, name: &str, head: &str, line: &str) -> io::Result<()> {
    let path = root.join(name);
    let folder = path.parent().unwrap_or(root);
    rights::make_folder(folder)?;
    let mut file = rights::options()
        .create(true)
        .read(true)
        .append(true)
        .open(&path)?;
    let mut text = String::new();
    if file.seek(SeekFrom::End(0))? == 0 {
        if !head.is_empty() {
            text = format!("{head}\n\n");
        }
    } else {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        if last != *b"\n" {
            text.push('\n');
        }
    }
    text.push_str(line);
    text.push('\n');
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    disk::sync_dir_now(folder);
    undo::is_held(std::fs::read(&path)?.ends_with(text.as_bytes()))
}

/// The Markdown files in the `folder` of the vault at `root`, as the person
/// has left them: also in another encoding, so they come as bytes. What a
/// system hides there is not theirs.
pub(crate) fn files(root: &Path, folder: &str) -> io::Result<Vec<(PathBuf, Vec<u8>)>> {
    let entries = match std::fs::read_dir(root.join(folder)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let is_markdown = path.extension().is_some_and(|kind| kind == "md");
        let is_hidden = entry.file_name().to_string_lossy().starts_with('.');
        if is_markdown && !is_hidden && path.is_file() {
            let bytes = std::fs::read(&path)?;
            files.push((path, bytes));
        }
    }
    Ok(files)
}

/// Does `work` on files that June saves in, while nothing else changes one.
pub(crate) fn alone<T>(work: impl FnOnce() -> T) -> T {
    let _reminders = reminders::LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let _files = undo::FILES.lock().unwrap_or_else(PoisonError::into_inner);
    work()
}

/// The need `id`: that June can write in the `file` of today, if there is
/// one, or else it cannot `act`.
fn can_add(id: &'static str, act: &str, root: &Path, file: fn(i64) -> String) -> Need {
    let Some(today) = today() else {
        // The date is a need of its own.
        return Need::met(id);
    };
    let path = root.join(file(today));
    match std::fs::OpenOptions::new().append(true).open(&path) {
        Ok(_) => Need::met(id),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Need::met(id),
        Err(error) => Need::unmet(
            id,
            Level::Limited,
            format!(
                "I cannot {act}: I cannot write in {}: {error}. I can still answer.",
                path.display()
            ),
            "Can you allow yourself to write in that file?",
        ),
    }
}

/// The local day, in days from 1970-01-01.
fn today() -> Option<i64> {
    Some(local_ms()?.div_euclid(86_400_000))
}

/// What the wall clock here shows. The unit tests have one of their own: noon
/// on 2026-12-24, also where June does not know the time zone.
fn local_ms() -> Option<i64> {
    if cfg!(test) {
        return Some(1_798_113_600_000);
    }
    clock::local_ms()
}

fn iso(day: i64) -> String {
    let (year, month, day) = civil_date(day);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The day that `text` names, looking back from `today`: a date, `today`,
/// `yesterday`, the day before it, or a weekday, which is the last one. A small
/// model gets the date of a weekday wrong, so it hands over the person's word.
fn past_day(text: &str, today: Option<i64>) -> Result<i64, String> {
    let text = text.trim();
    let whole = text.to_lowercase();
    let word = whole.strip_prefix("last ").unwrap_or(&whole);
    // On a Tuesday, last Tuesday is not today.
    let least = i64::from(word != whole);
    if let Some(day) = parse_date(word).or_else(|| when::written_day(&whole, today)) {
        return Ok(day);
    }
    let before = ["day before yesterday", "the day before yesterday"].contains(&word);
    if let Some(today) = today.filter(|_| before) {
        return Ok(today - 2);
    }
    let ago = |ago: &i64| {
        let named = today.is_some_and(|today| weekday(today - ago).to_lowercase() == word);
        named || ["today", "yesterday"].get(*ago as usize) == Some(&word)
    };
    let Some(ago) = (least..least + 7).find(ago) else {
        return Err(format!(
            "`{text}` is no day. Write it as 2026-12-21, yesterday or Sunday."
        ));
    };
    let today = today.ok_or("June does not know today's date. Ask which date it was.")?;
    Ok(today - ago)
}

/// The first and the last day that `text` names: a day, or this or last week,
/// month or year up to `today`. A week starts on Monday.
fn past_days(text: &str, today: Option<i64>) -> Result<(i64, i64), String> {
    let words = text.trim().to_lowercase();
    let start = |day: i64| {
        let (year, _, date) = civil_date(day);
        match words.split_once(' ')?.1 {
            // 1970-01-01 was a Thursday.
            "week" => Some(day - (day + 3).rem_euclid(7)),
            "month" => Some(day - (date - 1)),
            "year" => parse_date(&format!("{year:04}-01-01")),
            _ => None,
        }
    };
    if let Some(today) = today
        && let Some(first) = start(today)
    {
        if words.starts_with("this ") {
            return Ok((first, today));
        }
        if words.starts_with("last ")
            && let Some(earlier) = start(first - 1)
        {
            return Ok((earlier, first - 1));
        }
    }
    past_day(text, today).map(|day| (day, day))
}

/// A result that also tells the person, in `said`, what June's code did.
fn done(content: &str, said: String) -> ToolResult {
    ToolResult {
        details: Some(json!({ "said": said })),
        ..ToolResult::ok(content)
    }
}

/// The result of a call that saved something, which `undo` can take back.
fn kept(content: &str, said: String, undo: Value) -> ToolResult {
    ToolResult {
        details: Some(json!({ "said": said, "undo": undo })),
        ..ToolResult::ok(content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty vault, gone at the end of its test.
    pub(super) struct Vault(pub(super) std::path::PathBuf);

    impl Vault {
        pub(super) fn new() -> Self {
            let name = format!("june-own-{}", crate::random::hex::<8>());
            let root = std::env::temp_dir().join(name);
            std::fs::create_dir(&root).unwrap();
            Self(root)
        }
    }

    /// What a task runs with that is offered every tool, those of the habits
    /// first.
    pub(super) fn moment(root: &Path, said: &str, route: crate::route::Route) -> Moment {
        let offered = tools().into_iter().map(|(def, _)| def);
        Moment {
            root: root.to_owned(),
            config_dir: root.to_owned(),
            said: said.to_owned(),
            route,
            model: "qwen3:8b".to_owned(),
            context: Some(36_864),
            reads: Vec::new(),
            offered: offered.chain([about::def()]).collect(),
            skills: Vec::new(),
            refused: Vec::new(),
            searches: false,
            found: None,
            again: None,
            way: None,
        }
    }

    impl Drop for Vault {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_persons_word_for_a_day_is_the_last_such_day() {
        let tuesday = parse_date("2026-12-22");
        for (word, date) in [
            ("2026-11-30", "2026-11-30"),
            ("today", "2026-12-22"),
            ("Tuesday", "2026-12-22"),
            ("yesterday", "2026-12-21"),
            ("last Sunday", "2026-12-20"),
            ("last Tuesday", "2026-12-15"),
            (" wednesday ", "2026-12-16"),
            // As a small model writes the date that June told it.
            ("Monday, 21 December 2026", "2026-12-21"),
            ("December 21st, 2026", "2026-12-21"),
            ("the 3rd of Nov 2026", "2026-11-03"),
            ("20 December", "2026-12-20"),
            ("24 December", "2025-12-24"),
        ] {
            assert_eq!(past_day(word, tuesday).ok(), parse_date(date), "{word}");
        }
        assert!(
            past_day("someday", tuesday)
                .unwrap_err()
                .contains("is no day")
        );
        for word in [
            "Friday, 21 December 2026",
            "31 November 2026",
            "December 2026",
            "21 2026",
            "21 22 December 2026",
            "a run on 21 December 2026",
        ] {
            assert!(past_day(word, tuesday).is_err(), "{word}");
        }
        for word in ["today", "yesterday", "Sunday", "20 December"] {
            assert!(past_day(word, None).is_err(), "{word}");
        }
    }

    #[test]
    fn who_wants_something_changed_or_out_gets_no_further_line_when_nothing_fits() {
        let vault = Vault::new();
        let run = |said: &str, name: &str, asked: Value| {
            let (_, run) = tools()
                .into_iter()
                .find(|(def, _)| def.spec().name == name)
                .unwrap();
            let call = Call {
                id: "c1".into(),
                name: name.into(),
                arguments: asked,
            };
            run(&vault.0, said, &call)
        };
        let walk = |said: &str, day: &str| {
            run(
                said,
                habits::SAVE,
                json!({"habit": "walk", "amount": 45, "unit": "minutes", "day": day}),
            )
        };
        let note = |said: &str| {
            run(
                said,
                notes::SAVE,
                json!({"title": "lock", "text": "delete it"}),
            )
        };
        for said in [
            "Change my walk today to 45 minutes.",
            "Can you correct the walk? It was 45 minutes.",
            "I made a mistake, I did not walk today. Take it out.",
            "Please delete today's walk.",
            "No, take that out again",
            "I want to change my walk to 45 minutes",
        ] {
            // Also before June asks which day it was.
            let told = walk(said, "someday");
            assert!(told.is_error, "{said}: {}", told.content);
            assert!(told.content.starts_with("Nothing was"), "{}", told.content);
        }
        assert!(!vault.0.join(habits::FOLDER).exists());
        // Words for a change inside a sentence: June asks, and guesses nothing.
        for said in [
            "I helped replace the tyre and walked 45 minutes",
            "By mistake I walked 45",
        ] {
            assert!(
                walk(said, "").content.contains("another one saved?"),
                "{said}"
            );
        }
        for said in [
            "Delete the note about the bike lock.",
            "Could you remove my note on it?",
        ] {
            assert!(note(said).is_error, "{said}");
        }
        for said in [
            "I walked 45 minutes to change the bulb",
            "Correct, I walked 45 minutes.",
            "Update: walked 45 minutes",
            "I changed my shoes and walked 45 minutes",
        ] {
            assert!(!walk(said, "2026-12-22").is_error, "{said}");
        }
        for said in [
            "Note that I must delete the old photos.",
            "Remember to change the filter in May.",
            "Save this: I made a mistake in the tax form.",
        ] {
            assert!(!note(said).is_error, "{said}");
        }
    }

    #[test]
    fn a_period_runs_from_its_first_day_to_its_last_or_today() {
        let tuesday = parse_date("2026-12-22");
        for (words, first, last) in [
            ("this week", "2026-12-21", "2026-12-22"),
            ("Last week", "2026-12-14", "2026-12-20"),
            ("this month", "2026-12-01", "2026-12-22"),
            ("last month", "2026-11-01", "2026-11-30"),
            ("this year", "2026-01-01", "2026-12-22"),
            ("last year", "2025-01-01", "2025-12-31"),
            ("last Sunday", "2026-12-20", "2026-12-20"),
        ] {
            let days = (parse_date(first).unwrap(), parse_date(last).unwrap());
            assert_eq!(past_days(words, tuesday), Ok(days), "{words}");
        }
        for words in ["some week", "last decade", "this"] {
            assert!(past_days(words, tuesday).is_err(), "{words}");
        }
        assert!(past_days("this month", None).is_err());
    }

    #[tokio::test]
    async fn only_a_model_on_this_computer_gets_a_note_it_did_not_ask_for() {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join("notes")).unwrap();
        std::fs::write(vault.0.join("notes/Boiler.md"), "E4").unwrap();
        for preset in crate::providers::presets(None) {
            let away = preset.route.leaves_device;
            let mut now = moment(&vault.0, "What is the boiler code?", preset.route);
            let look = first_look(&now).await.pop();
            assert_eq!(
                look.map(|call| call.name),
                (!away).then(|| notes::FIND.into())
            );
            now.said = "Where do you keep my notes?".to_owned();
            let look = first_look(&now).await.pop();
            assert_eq!(
                look.map(|call| call.name),
                (!away).then(|| about::ABOUT.into())
            );
            // Without a tool among those offered, nobody looks.
            now.offered.truncate(2);
            assert!(first_look(&now).await.is_empty());
        }
    }

    #[test]
    fn a_new_vaults_core_allows_every_tool_june_ships_and_no_other() {
        let core: Value = serde_json::from_str(crate::console::CORE[1].1).unwrap();
        let mut names: Vec<String> = Vec::new();
        let shipped = tools().into_iter().map(|(def, _)| def);
        for def in shipped.chain([about::def(), answers::def(), skills::def()]) {
            let name = &def.spec().name;
            assert!(name.bytes().all(|b| b == b'_' || b.is_ascii_lowercase()));
            assert!(!def.acts_outside(), "{name}");
            names.push(name.clone());
        }
        names.sort();
        assert_eq!(core["tools"]["allow"], json!(names));
    }
}
