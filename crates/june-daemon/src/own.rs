//! June's own tools: what June does itself, as code in the daemon.
//!
//! A tool has MCP's shape: a name in lower case and `_`, a description that
//! says when to call it, and a flat JSON Schema for its arguments. Its data
//! are Markdown files in the vault that any editor opens. A family has two
//! tools, one that writes and one that reads, and a need in
//! [`readiness`](crate::readiness). What a call did is told by its result
//! and shown to the person in words from here, never from the model.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::PoisonError;

use june_agent::{Call, Entry, Refute, ToolDef, ToolEffect, ToolResult};
use june_core::{civil_date, parse_date};
use june_llm::ToolSpec;
use serde_json::{Value, json};

use crate::clock::{self, weekday};
use crate::readiness::{Level, Need};
use crate::vault;

mod about;
mod claims;
pub(crate) mod habits;
pub(crate) mod notes;
pub(crate) mod reminders;
mod undo;
mod when;

pub(crate) use about::{Moment, refused};
pub(crate) use undo::take_back;

/// What performs a call on the vault at a folder, for the message that the
/// person sent.
pub(crate) type Run = fn(&Path, &str, &Call) -> ToolResult;

/// Every tool June ships for the person's things. The core June writes into a
/// new vault allows these names and [`about_june`], and a test holds the two
/// together.
pub(crate) fn tools() -> Vec<(ToolDef, Run)> {
    let families = [habits::tools(), notes::tools(), reminders::tools()];
    families.into_iter().flatten().collect()
}

/// The tool in which June tells of itself, and what performs a call to it.
pub(crate) fn about_june() -> (ToolDef, fn(&Moment, &Call) -> ToolResult) {
    (about::def(), about::tell)
}

/// The call June's own code makes before the model reads the message of `now`,
/// if that is a question about June or one the notes may answer. A small model
/// says that it does not know, and offers to look, where it should look. A
/// model elsewhere gets a note only when it asks for one.
pub(crate) async fn first_look(now: &Moment) -> Option<Call> {
    let offers = |name: &str| now.offered.iter().any(|def| def.spec().name == name);
    if now.route.leaves_device {
        return None;
    }
    if offers(about::ABOUT)
        && let Some(look) = about::first_look(&now.said, &now.refused)
    {
        return Some(look);
    }
    if !offers(notes::FIND) {
        return None;
    }
    let (root, message) = (now.root.clone(), now.said.clone());
    let look = move || notes::first_look(&root, &message, &habits::names(&root));
    tokio::task::spawn_blocking(look).await.ok().flatten()
}

/// What finds a reply to `message` untrue: it says that June saved something,
/// and no tool among those `offered` did.
pub(crate) fn refute(offered: &[ToolDef], message: &str) -> Option<Refute> {
    let write = offered.iter().filter(|def| !def.read_only());
    claims::refute(message, write.map(|def| def.spec().name.clone()).collect())
}

/// Shortens what June said of its own saves in an earlier exchange, for the
/// model that reads it again.
pub(crate) fn quiet(mut entries: Vec<Entry>) -> Vec<Entry> {
    claims::quiet(&mut entries);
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
    let path = root.join(name);
    let folder = path.parent().unwrap_or(root);
    std::fs::create_dir_all(folder)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(&path)?;
    let mut text = String::new();
    if file.seek(SeekFrom::End(0))? == 0 {
        text = format!("{head}\n\n");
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
    vault::sync_dir_now(folder);
    Ok(())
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
    Some(clock::local_ms()?.div_euclid(86_400_000))
}

fn iso(day: i64) -> String {
    let (year, month, day) = civil_date(day);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The day that `text` names, looking back from `today`: an ISO date,
/// `today`, `yesterday` or a weekday, which is the last one. A small model
/// gets the date of a weekday wrong, so it hands over the person's word.
fn past_day(text: &str, today: Option<i64>) -> Result<i64, String> {
    let word = text.trim().to_lowercase();
    let word = word.strip_prefix("last ").unwrap_or(&word);
    if let Some(day) = parse_date(word) {
        return Ok(day);
    }
    let ago = |ago: &i64| {
        let named = today.is_some_and(|today| weekday(today - ago).to_lowercase() == word);
        named || ["today", "yesterday"].get(*ago as usize) == Some(&word)
    };
    let Some(ago) = (0..7).find(ago) else {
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
    pub(super) fn moment(root: &Path, said: &str, route: crate::providers::Route) -> Moment {
        let offered = tools().into_iter().map(|(def, _)| def);
        Moment {
            root: root.to_owned(),
            said: said.to_owned(),
            route,
            model: "qwen3:8b".to_owned(),
            context: Some(36_864),
            offered: offered.chain([about::def()]).collect(),
            refused: Vec::new(),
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
            (" wednesday ", "2026-12-16"),
        ] {
            assert_eq!(past_day(word, tuesday).ok(), parse_date(date), "{word}");
        }
        assert!(
            past_day("someday", tuesday)
                .unwrap_err()
                .contains("is no day")
        );
        for word in ["today", "yesterday", "Sunday"] {
            assert!(past_day(word, None).is_err(), "{word}");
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
            let look = first_look(&now).await;
            assert_eq!(
                look.map(|call| call.name),
                (!away).then(|| notes::FIND.into())
            );
            now.said = "Where do you keep my notes?".to_owned();
            let look = first_look(&now).await;
            assert_eq!(
                look.map(|call| call.name),
                (!away).then(|| about::ABOUT.into())
            );
            // Without a tool among those offered, nobody looks.
            now.offered.truncate(2);
            assert!(first_look(&now).await.is_none());
        }
    }

    #[test]
    fn a_new_vaults_core_allows_every_tool_june_ships_and_no_other() {
        let core: Value = serde_json::from_str(crate::console::CORE[1].1).unwrap();
        let mut names: Vec<String> = Vec::new();
        let shipped = tools().into_iter().map(|(def, _)| def);
        for def in shipped.chain([about::def()]) {
            let name = &def.spec().name;
            assert!(name.bytes().all(|b| b == b'_' || b.is_ascii_lowercase()));
            assert!(!def.acts_outside(), "{name}");
            names.push(name.clone());
        }
        names.sort();
        assert_eq!(core["tools"]["allow"], json!(names));
    }
}
