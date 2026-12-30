//! Reminders: what the person asked to be told at a time. Each year is one
//! file, `reminders/2026.md`, with a task for each reminder:
//!
//! ```text
//! - [ ] 2026-12-24 09:00 call my mother
//! ```
//!
//! The times are the computer's own, wherever it is. June tells a reminder
//! once, at its time or as soon after as it can, and shows it until the
//! person has ticked it, in June's window or in the file. A line that is
//! ticked, changed or deleted before its time does not ring.
//!
//! `rung.json` holds which open reminders June has told and when, so that a
//! restart tells none twice.

use std::collections::BTreeMap;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use june_agent::{ToolDef, ToolEffect, ToolResult};
use june_core::{civil_date, parse_date};
use serde_json::{Value, json};

use super::claims::is_in;
use super::notes::{asks_for, is_same, plain, telling};
use super::when::{DAY, Minute, as_said, names_time, time, when};
use super::{Run, add_line, can_add, change, files, iso, kept, line, tool, undo};
use crate::clock::weekday;
use crate::disk;
use crate::need::Need;

pub(crate) const SET: &str = "set_reminder";
pub(super) const LIST: &str = "list_reminders";
pub(crate) const FOLDER: &str = "reminders";
pub(crate) const RUNG: &str = "rung.json";
/// The most letters of a reminder.
const LONG: usize = 200;
/// The most reminders one answer lists.
const LISTED: usize = 30;
/// Told later than this, a reminder says that it is late.
const ON_TIME: Minute = 5;

/// Words that ask for a reminder.
const ASKING: &str = "alarm alert forget notify nudge ping remember remind reminder reminders ring \
     set tell wake warn";
/// First words that agree to what June offered.
const AGREES: &str = "yes yeah yep yup sure ok okay";
/// What the model reads when it sets a reminder that nobody asked for.
const UNASKED: &str = "No reminder was set: they told you this and did not ask to be reminded. \
     Answer what they said, and ask in one short question whether to remind them, and when.";

/// What it reads when it made the time up.
const NO_TIME: &str = "No reminder was set: they gave no day and no time. Do not pick one. Ask in \
     one short question when to remind them.";

const WHILE_OPEN: &str = "June tells it while its window is open, or else when it opens next.";

/// Held across each change of the files.
pub(super) static LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Reminder {
    pub(super) at: Minute,
    pub(super) text: String,
}

/// One line of a file, as far as it is a task.
enum Task {
    /// Still to come, or told and not ticked.
    Open(Reminder),
    Done,
    Unread,
}

pub(super) fn tools() -> [(ToolDef, Run); 2] {
    let set = tool(
        SET,
        "Remind the person of something at a time. Call it when they ask to be reminded and gave \
         a day or a time. If they gave neither, ask when, and do not call it. When they ask to \
         move or change a reminder, call it with its text and the new time.",
        ToolEffect::Write,
        json!({
            "text": {"type": "string", "description": "What to remind them of, short"},
            "at": {"type": "string", "description": "The day and time in the person's own words, such as tomorrow 9:00, Sunday 18:30 or in two hours. Do not work out the date. Leave out if they gave none"},
        }),
        &["text"],
    );
    let list = tool(
        LIST,
        "List the person's reminders still to come. The only way to know what is set. Call it \
         first when they ask what is coming up or whether something is set.",
        ToolEffect::Read,
        json!({
            "about": {"type": "string", "description": "Only reminders about this. Leave out for all"},
        }),
        &[],
    );
    [
        (set, |root, said, call| {
            set_reminder(root, said, &call.arguments, now())
        }),
        (list, |root, _, call| {
            list_reminders(root, &call.arguments, now())
        }),
    ]
}

/// Whether June can write in this year's file, if there is one.
pub(crate) fn need(root: &Path) -> Need {
    can_add("reminders", "set reminders", root, file)
}

fn now() -> Option<Minute> {
    Some(super::local_ms()?.div_euclid(60_000))
}

/// The file of the year in which `day` falls.
pub(super) fn file(day: i64) -> String {
    format!("{FOLDER}/{:04}.md", civil_date(day).0)
}

fn set_reminder(root: &Path, said: &str, asked: &Value, now: Option<Minute>) -> ToolResult {
    let refused = |why: &str| ToolResult::error(&format!("No reminder was set. {why}"));
    let Some(now) = now else {
        return refused("June does not know what time it is here. Say so.");
    };
    let text = match line(asked["text"].as_str().unwrap_or_default(), LONG) {
        Ok(text) if text.is_empty() => return refused("Say what to remind them of, in `text`."),
        Ok(text) => text,
        Err(why) => return refused(&why),
    };
    let to = as_said(asked["at"].as_str().unwrap_or_default(), said, now);
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    match change::wish(said, false) {
        Some(change::Wish::Out) => return ToolResult::error(change::CALL_OUT),
        Some(_) => {
            if let Some(changed) = change::reminder(root, said, &text, &to, now) {
                return changed;
            }
        }
        None => {}
    }
    // What June asked for may be a time alone, for a thing they said before.
    let is_told = || !telling(&text).is_disjoint(&telling(said));
    if !asks_for(said, ASKING) && is_told() {
        return ToolResult::error(UNASKED);
    }
    if is_new_wish(said) && is_told() && !names_time(said) {
        return ToolResult::error(NO_TIME);
    }
    let at = match when(&to, now) {
        Ok(at) => at,
        Err(why) => return refused(&why),
    };
    let reminder = Reminder { at, text };
    let set = open(root).and_then(|(open, _)| {
        if open.iter().any(|(_, told)| *told == reminder) {
            return Ok(None);
        }
        let first = !root.join(FOLDER).exists();
        append(root, &reminder)?;
        Ok(Some(first))
    });
    let told = format!("{}: {}", on(at), reminder.text);
    match set {
        Ok(Some(first)) => {
            let set = format!("Reminder set for {told}. {WHILE_OPEN}");
            let undo = undo::of_line(&file(at.div_euclid(DAY)), &reminder.line());
            let mut result = kept(&set, set.clone(), undo);
            // Each keeps its time only while June runs, so the window asks
            // once whether June may go on without it.
            if first && let Some(details) = &mut result.details {
                details["offer"] = json!("background");
            }
            result
        }
        Ok(None) => ToolResult::ok(&format!("This one is set already, for {told}")),
        Err(error) => refused(&format!("June cannot write its reminders: {error}")),
    }
}

/// `at` as the person reads it: "Thursday 2026-12-24 at 09:00".
pub(super) fn on(at: Minute) -> String {
    let day = at.div_euclid(DAY);
    format!("{} {} at {}", weekday(day), iso(day), time(at))
}

/// Whether `said` itself asks for a reminder, and takes up no offer: June may
/// have named the time in that.
fn is_new_wish(said: &str) -> bool {
    let words = plain(said);
    let mut words = words.split(' ').peekable();
    let takes = words.peek().is_some_and(|first| is_in(first, AGREES));
    !takes && words.any(|word| is_in(word, ASKING))
}

fn append(root: &Path, reminder: &Reminder) -> io::Result<()> {
    let day = reminder.at.div_euclid(DAY);
    add_line(root, &file(day), &head(day), &reminder.line())
}

/// How the file of `day`'s year begins.
pub(super) fn head(day: i64) -> String {
    format!(
        "# Reminders {}\n\nOne line for each reminder, `[ ]` still to come and `[x]` done. \
         Correct, add, tick or delete any line: June reads this file each time.",
        civil_date(day).0
    )
}

fn list_reminders(root: &Path, asked: &Value, now: Option<Minute>) -> ToolResult {
    let (mut found, unread) = match open(root) {
        Ok(found) => found,
        Err(error) => {
            return ToolResult::error(&format!("June cannot read its reminders: {error}"));
        }
    };
    let about = telling(asked["about"].as_str().unwrap_or_default());
    let fits = |reminder: &Reminder| {
        let words = telling(&reminder.text);
        about
            .iter()
            .any(|word| words.iter().any(|of| is_same(of, word)))
    };
    // Better all of them than none for a word they did not use.
    if found.iter().any(|(_, reminder)| fits(reminder)) {
        found.retain(|(_, reminder)| fits(reminder));
    }
    found.sort_by_key(|(_, reminder)| reminder.at);
    let mut lines = Vec::new();
    for (_, reminder) in found.iter().take(LISTED) {
        let passed = now.is_some_and(|now| reminder.at <= now);
        let passed = if passed {
            " (told, not ticked yet)"
        } else {
            ""
        };
        lines.push(format!("- {}: {}{passed}", on(reminder.at), reminder.text));
    }
    if lines.is_empty() {
        lines.push("No reminder is set.".to_owned());
    } else {
        lines.push(format!(
            "They can ask June to change one or take it out, tick it in the window, or correct its \
             line in the folder {FOLDER} of the vault."
        ));
    }
    if found.len() > LISTED {
        lines.push(format!("{} later ones are left out.", found.len() - LISTED));
    }
    if unread > 0 {
        lines.push(format!("{unread} lines in the files are no reminders."));
    }
    ToolResult::ok(&lines.join("\n"))
}

impl Reminder {
    /// What names it: its line without the box. The same one set twice is
    /// one reminder.
    fn key(&self) -> String {
        format!(
            "{} {} {}",
            iso(self.at.div_euclid(DAY)),
            time(self.at),
            self.text
        )
    }

    /// Its line in the file, still to come.
    pub(super) fn line(&self) -> String {
        format!("- [ ] {}", self.key())
    }

    fn parse(line: &str) -> Option<Self> {
        let (date, rest) = line.split_once(' ')?;
        let (clock, text) = rest.trim_start().split_once(' ')?;
        let (hour, minute) = clock.split_once(':')?;
        let figures = |text: &str, below: i64| {
            let digits = text.len() == 2 && text.bytes().all(|byte| byte.is_ascii_digit());
            let number = digits.then(|| text.parse::<i64>().ok())??;
            (number < below).then_some(number)
        };
        let at = parse_date(date)? * DAY + figures(hour, 24)? * 60 + figures(minute, 60)?;
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        (!text.is_empty()).then_some(Self { at, text })
    }
}

/// The task in `line`, if it is an item of a list.
fn task(line: &str) -> Option<Task> {
    let item = line.trim_start().strip_prefix(['-', '*'])?.trim_start();
    let Some(rest) = item.strip_prefix("[ ]") else {
        let ticked = item.starts_with("[x]") || item.starts_with("[X]");
        return Some(if ticked { Task::Done } else { Task::Unread });
    };
    Some(Reminder::parse(rest.trim()).map_or(Task::Unread, Task::Open))
}

/// Where a box stands.
pub(super) struct Place {
    pub(super) path: PathBuf,
    /// The byte between the brackets.
    byte: u64,
    /// The whole line, without its end.
    pub(super) line: String,
}

/// Every reminder that is not ticked, and how many list lines are none.
pub(super) fn open(root: &Path) -> io::Result<(Vec<(Place, Reminder)>, usize)> {
    let (mut open, mut unread) = (Vec::new(), 0);
    for (path, bytes) in files(root, FOLDER)? {
        let mut start = 0;
        for line in bytes.split_inclusive(|byte| *byte == b'\n') {
            let whole = String::from_utf8_lossy(line);
            match task(&whole) {
                Some(Task::Open(reminder)) => {
                    let byte = line.windows(3).position(|box_of| box_of == b"[ ]");
                    let byte = start + byte.unwrap_or_default() + 1;
                    let place = Place {
                        path: path.clone(),
                        byte: byte as u64,
                        line: whole.trim_end_matches(['\r', '\n']).to_owned(),
                    };
                    open.push((place, reminder));
                }
                Some(Task::Unread) => unread += 1,
                Some(Task::Done) | None => {}
            }
            start += line.len();
        }
    }
    Ok((open, unread))
}

/// Tells every open reminder whose time has come by `now` and that June has
/// not told. Returns whether what June has told changed, which it also does
/// when the person ticks one, and when the next one is due.
pub(crate) fn ring(root: &Path, now: Minute) -> io::Result<(bool, Option<Minute>)> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let (open, _) = open(root)?;
    let next = open.iter().map(|(_, reminder)| reminder.at);
    let next = next.filter(|at| *at > now).min();
    let before = rung(root)?;
    let mut told = BTreeMap::new();
    for (_, reminder) in &open {
        let key = reminder.key();
        if let Some(at) = before.get(&key) {
            told.insert(key, *at);
        } else if reminder.at <= now {
            told.insert(key, now);
        }
    }
    if told == before {
        return Ok((false, next));
    }
    let text = json!({ "version": 1, "rung": told }).to_string();
    disk::replace(&root.join(RUNG), text.as_bytes())?;
    Ok((true, next))
}

/// Each reminder June has told and the person has not ticked, the last told
/// first, as the window shows it.
pub(crate) fn told(root: &Path) -> io::Result<Vec<Value>> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let rung = rung(root)?;
    if rung.is_empty() {
        return Ok(Vec::new());
    }
    let mut told = Vec::new();
    for (_, reminder) in open(root)?.0 {
        let key = reminder.key();
        if let Some(at) = rung.get(&key) {
            let title = said(&reminder, *at);
            told.push((
                (*at, reminder.at),
                json!({ "reminder": key, "title": title, "told": true }),
            ));
        }
    }
    told.sort_by(|(a, _), (b, _)| b.cmp(a));
    Ok(told.into_iter().map(|(_, item)| item).collect())
}

/// `reminder` in June's words, told at the minute `told`.
fn said(reminder: &Reminder, told: Minute) -> String {
    let Reminder { at, text } = reminder;
    if told - at <= ON_TIME {
        return format!("{} {text}", time(*at));
    }
    let late = told.div_euclid(DAY) - at.div_euclid(DAY);
    let day = match late {
        0 => String::new(),
        1 => "yesterday ".to_owned(),
        2..7 => format!("{} ", weekday(at.div_euclid(DAY))),
        _ => format!("{} ", iso(at.div_euclid(DAY))),
    };
    format!("Late, for {day}{}: {text}", time(*at))
}

/// Ticks the reminder that `key` names. False if none is open.
pub(crate) fn tick(root: &Path, key: &str) -> io::Result<bool> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut ticked = false;
    for (place, reminder) in open(root)?.0 {
        if reminder.key() == key {
            // One byte changes, so nothing else in their file can be lost.
            let mut file = std::fs::OpenOptions::new().write(true).open(place.path)?;
            file.seek(SeekFrom::Start(place.byte))?;
            file.write_all(b"x")?;
            file.sync_all()?;
            ticked = true;
        }
    }
    Ok(ticked)
}

/// What `rung.json` holds once the open ones among `lines`, which come from
/// another vault, count as told where their time has passed; none if nothing
/// changes in it.
pub(crate) fn count_as_told(root: &Path, lines: &[String]) -> io::Result<Option<Vec<u8>>> {
    let mut rung = rung(root)?;
    let before = rung.len();
    let now = now().unwrap_or(Minute::MIN);
    for line in lines {
        if let Some(Task::Open(reminder)) = task(line)
            && reminder.at <= now
        {
            rung.entry(reminder.key()).or_insert(now);
        }
    }
    let text = || json!({ "version": 1, "rung": rung }).to_string();
    Ok((rung.len() > before).then(|| text().into_bytes()))
}

/// When June told each open reminder. A file that cannot be read is as none:
/// a reminder told twice is better than one not told.
fn rung(root: &Path) -> io::Result<BTreeMap<String, Minute>> {
    let bytes = match std::fs::read(root.join(RUNG)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        bytes => bytes?,
    };
    let read = serde_json::from_slice::<Value>(&bytes).ok();
    let rung = read.filter(|read| read["version"] == 1).and_then(|read| {
        let rung = read["rung"].as_object()?;
        let entry = |(key, at): (&String, &Value)| Some((key.clone(), at.as_i64()?));
        rung.iter().map(entry).collect()
    });
    Ok(rung.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::super::tests::Vault;
    use super::*;

    fn at(text: &str) -> Minute {
        Reminder::parse(&format!("{text} x")).unwrap().at
    }

    fn set(vault: &Vault, text: &str, when: &str, now: &str) -> ToolResult {
        let asked = json!({ "text": text, "at": when });
        set_reminder(&vault.0, "Remind me", &asked, Some(at(now)))
    }

    fn titles(vault: &Vault) -> Vec<String> {
        let told = told(&vault.0).unwrap();
        let title = |item: &Value| item["title"].as_str().unwrap().to_owned();
        told.iter().map(title).collect()
    }

    #[test]
    fn a_reminder_is_a_line_that_the_person_can_tick_change_or_delete() {
        let vault = Vault::new();
        let result = set(
            &vault,
            "call my mother",
            "tomorrow at 9",
            "2026-12-23 14:05",
        );
        let told =
            format!("Reminder set for Thursday 2026-12-24 at 09:00: call my mother. {WHILE_OPEN}");
        assert_eq!(result.content, told);
        let details = result.details.unwrap();
        assert_eq!(details["said"], told);
        assert_eq!(details["offer"], "background", "at the first one");
        let path = vault.0.join("reminders/2026.md");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("# Reminders 2026\n\n"), "{text}");
        assert!(text.ends_with("\n\n- [ ] 2026-12-24 09:00 call my mother\n"));

        // Twice the same is one.
        let again = set(
            &vault,
            "call my mother",
            "in 1135 minutes",
            "2026-12-23 14:05",
        );
        assert!(again.content.starts_with("This one is set already"));
        assert!(again.details.is_none());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);

        // Theirs: one moved, one ticked, one of their own, one line of prose.
        let edited = "- [ ] 2026-12-24 10:00 call my mother\n- [x] 2026-12-24 08:00 bread\n\
                      * [ ]  2026-12-24  08:30 büro anrufen\n- not a task\n";
        std::fs::write(&path, edited).unwrap();
        assert_eq!(
            ring(&vault.0, at("2026-12-24 08:29")).unwrap(),
            (false, Some(at("2026-12-24 08:30")))
        );
        assert_eq!(
            ring(&vault.0, at("2026-12-24 08:30")).unwrap(),
            (true, Some(at("2026-12-24 10:00")))
        );
        assert_eq!(titles(&vault), ["08:30 büro anrufen"]);
        let further = set(&vault, "tea", "at 15:00", "2026-12-23 14:05");
        assert!(further.details.unwrap()["offer"].is_null());
        std::fs::write(&path, edited).unwrap();
        assert!(tick(&vault.0, "2026-12-24 08:30 büro anrufen").unwrap());
        assert!(!tick(&vault.0, "2026-12-24 08:30 büro anrufen").unwrap());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            edited.replace("* [ ]", "* [x]")
        );
        assert!(titles(&vault).is_empty());
    }

    #[test]
    fn each_is_told_once_through_a_restart_and_a_late_one_says_so() {
        let vault = Vault::new();
        let now = "2026-12-23 14:05";
        for (text, when) in [
            ("tea", "at 15:00"),
            ("bins", "tonight at 11"),
            ("call", "tomorrow at 9"),
        ] {
            assert!(!set(&vault, text, when, now).is_error);
        }
        assert!(!ring(&vault.0, at("2026-12-23 14:59")).unwrap().0);
        assert!(ring(&vault.0, at("2026-12-23 15:00")).unwrap().0);
        assert_eq!(titles(&vault), ["15:00 tea"]);
        // Nothing but the files lasts from one look to the next.
        assert!(!ring(&vault.0, at("2026-12-23 15:01")).unwrap().0);

        // Asleep from then to the next morning.
        assert_eq!(
            ring(&vault.0, at("2026-12-24 08:00")).unwrap(),
            (true, Some(at("2026-12-24 09:00")))
        );
        assert_eq!(
            titles(&vault),
            ["Late, for yesterday 23:00: bins", "15:00 tea"]
        );
        assert!(!ring(&vault.0, at("2026-12-24 08:01")).unwrap().0);
        assert_eq!(titles(&vault).len(), 2);

        // Ticked in the file, it goes from the window at the next look.
        let path = vault.0.join("reminders/2026.md");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(
            &path,
            text.replace("[ ] 2026-12-23 23", "[x] 2026-12-23 23"),
        )
        .unwrap();
        assert!(ring(&vault.0, at("2026-12-24 08:02")).unwrap().0);
        assert_eq!(titles(&vault), ["15:00 tea"]);

        // What was told is lost: better twice than never.
        std::fs::write(vault.0.join(RUNG), "{").unwrap();
        assert!(ring(&vault.0, at("2026-12-24 08:03")).unwrap().0);
        assert_eq!(titles(&vault), ["Late, for yesterday 15:00: tea"]);
    }

    /// Such as those an older editor leaves, or macOS on a disk of another
    /// kind. Each would otherwise keep every reminder from being told.
    #[test]
    fn a_file_that_is_no_plain_text_stops_no_reminder() {
        let vault = Vault::new();
        let folder = vault.0.join(FOLDER);
        std::fs::create_dir_all(folder.join("old.md")).unwrap();
        std::fs::write(
            folder.join("._2026.md"),
            b"\0\x05\x16\xff- [ ] 2026-12-23 14:00 x\n",
        )
        .unwrap();
        // "café" as an older editor writes it, before the box to tick.
        let theirs =
            b"caf\xe9\n- [ ] 2026-12-23 15:00 caf\xe9 with Ana\n- [ ] 2026-12-23 15:00 tea\n";
        let path = folder.join("2026.md");
        std::fs::write(&path, theirs).unwrap();
        assert!(ring(&vault.0, at("2026-12-23 15:00")).unwrap().0);
        assert_eq!(titles(&vault).len(), 2);
        assert!(tick(&vault.0, "2026-12-23 15:00 tea").unwrap());
        let ticked = std::fs::read(&path).unwrap();
        assert!(ticked.ends_with(b"- [x] 2026-12-23 15:00 tea\n"));
        assert!(ticked.starts_with(b"caf\xe9\n- [ ] 2026-12-23 15:00 caf\xe9 "));
    }

    #[test]
    fn a_reminder_is_set_only_when_they_ask_for_one() {
        let now = Some(at("2026-12-23 14:05"));
        let set = |said: &str, text: &str| {
            let asked = json!({"text": text, "at": "tomorrow at 7"});
            set_reminder(&Vault::new().0, said, &asked, now)
        };
        for (said, text) in [
            ("My train leaves tomorrow at 7.", "train leaves"),
            ("Ana has a concert tomorrow at 7", "Ana's concert"),
        ] {
            let result = set(said, text);
            assert!(result.is_error, "{said}");
            assert!(result.content.contains("did not ask to be reminded"));
        }
        for (said, text) in [
            ("Remind me tomorrow at 7 to call Ana.", "call Ana"),
            ("Don't let me forget the train, tomorrow at 7", "train"),
            ("Wake me tomorrow at 7", "wake up"),
            // Answers to what June asked.
            ("Tomorrow at 7 in the morning, please.", "buy stamps"),
            ("Yes, the train tomorrow at 7", "train"),
            ("Train, bitte", "train"),
        ] {
            assert!(!set(said, text).is_error, "{said}");
        }
    }

    /// A small model once made "this morning at 9", said at night, into
    /// tomorrow.
    #[test]
    fn a_day_that_they_called_today_stays_today() {
        let set = |said: &str, when: &str, now: &str| {
            let asked = json!({"text": "order the chair", "at": when});
            set_reminder(&Vault::new().0, said, &asked, Some(at(now)))
        };
        for (said, when, now, on) in [
            (
                "Remind me this morning at 9 to order the chair.",
                "tomorrow 9:00",
                "01:29",
                "09:00",
            ),
            (
                "Remind me this morning at 9 to order the chair.",
                "Saturday 9:00",
                "01:29",
                "09:00",
            ),
            (
                "Remind me today at 9 to order the chair.",
                "2026-12-26 09:00",
                "01:29",
                "09:00",
            ),
            (
                "Remind me tonight at 8 to order the chair.",
                "tomorrow 8:00",
                "01:29",
                "20:00",
            ),
            (
                "Remind me this evening to order the chair.",
                "tomorrow evening",
                "14:05",
                "20:00",
            ),
            (
                "Remind me this morning at 9 to order the chair.",
                "9:00",
                "01:29",
                "09:00",
            ),
        ] {
            let result = set(said, when, &format!("2026-12-25 {now}"));
            let told = format!("Reminder set for Friday 2026-12-25 at {on}: order the chair.");
            assert!(
                result.content.starts_with(&told),
                "{said}: {}",
                result.content
            );
        }
        // It has passed, so June asks.
        let late = set(
            "Remind me this morning at 9 to order the chair.",
            "tomorrow 9:00",
            "2026-12-25 14:05",
        );
        assert!(
            late.is_error && late.content.contains("has passed"),
            "{}",
            late.content
        );
        // They named another day too, so what June heard stands.
        for said in [
            "It broke this morning. Remind me tomorrow at 9 to order the chair.",
            "I forgot it today, remind me on Saturday at 9 to order the chair.",
            "Remind me in a day, not today, to order the chair at 9.",
        ] {
            let result = set(said, "Saturday 9:00", "2026-12-25 01:29");
            assert!(
                result.content.contains("Saturday 2026-12-26 at 09:00"),
                "{said}: {}",
                result.content
            );
        }
    }

    #[test]
    fn a_time_that_nobody_said_sets_nothing() {
        let now = Some(at("2026-12-23 14:05"));
        let set = |said: &str, text: &str| {
            let asked = json!({"text": text, "at": "tomorrow 10:00"});
            set_reminder(&Vault::new().0, said, &asked, now)
        };
        for (said, text) in [
            ("Remind me to buy milk.", "buy milk"),
            ("Can you remind me about the batteries later?", "batteries"),
            ("Don't let me forget the parcel.", "parcel"),
            ("Please remind me to buy milk", "buy milk"),
        ] {
            let result = set(said, text);
            assert!(result.is_error, "{said}");
            assert!(result.content.contains("Do not pick one"), "{said}");
        }
        for (said, text) in [
            ("Remind me tomorrow to buy milk.", "buy milk"),
            ("Remind me to buy milk at ten.", "buy milk"),
            ("Remind me to buy milk on Sat", "buy milk"),
            ("Remind me to buy milk on 3 January", "buy milk"),
            ("Remind me to buy milk in an hour", "buy milk"),
            ("Remind me to buy milk this evening", "buy milk"),
            // They take up what June offered, or name what came before.
            ("Yes, remind me to buy milk", "buy milk"),
            ("Please set a reminder for that", "buy milk"),
        ] {
            assert!(!set(said, text).is_error, "{said}");
        }
    }

    #[test]
    fn how_late_is_said_by_the_day() {
        let told = at("2026-12-24 09:06");
        for (time, title) in [
            ("2026-12-24 09:01", "09:01 x"),
            ("2026-12-24 09:00", "Late, for 09:00: x"),
            ("2026-12-23 09:00", "Late, for yesterday 09:00: x"),
            ("2026-12-20 09:00", "Late, for Sunday 09:00: x"),
            ("2026-12-01 09:00", "Late, for 2026-12-01 09:00: x"),
        ] {
            let reminder = Reminder::parse(&format!("{time} x")).unwrap();
            assert_eq!(said(&reminder, told), title);
        }
    }

    #[test]
    fn without_a_time_nothing_is_set_and_june_asks() {
        let vault = Vault::new();
        for (asked, why) in [
            (json!({"text": "tea"}), "Ask at what time"),
            (json!({"text": "tea", "at": "tomorrow"}), "Ask at what time"),
            (
                json!({"text": "tea", "at": "every day at 9"}),
                "cannot repeat",
            ),
            (json!({"at": "tomorrow at 9"}), "what to remind them of"),
        ] {
            let result = set_reminder(&vault.0, "Remind me", &asked, Some(at("2026-12-23 14:05")));
            assert!(result.is_error && result.content.starts_with("No reminder was set."));
            assert!(result.content.contains(why), "{}", result.content);
        }
        let blind = json!({"text": "tea", "at": "in an hour"});
        assert!(set_reminder(&vault.0, "Remind me", &blind, None).is_error);
        assert!(!vault.0.join("reminders").exists());
    }

    #[test]
    fn the_list_is_in_the_order_of_time_and_can_be_about_one_thing() {
        let vault = Vault::new();
        let now = "2026-12-23 14:05";
        for (text, when) in [
            ("call the dentist", "Sunday 18:30"),
            ("water plants", "at 15:00"),
        ] {
            assert!(!set(&vault, text, when, now).is_error);
        }
        let list =
            |about: Value| list_reminders(&vault.0, &about, Some(at("2026-12-23 16:00"))).content;
        let all = list(json!({}));
        let lines: Vec<&str> = all.lines().collect();
        assert_eq!(
            lines[0],
            "- Wednesday 2026-12-23 at 15:00: water plants (told, not ticked yet)"
        );
        assert_eq!(lines[1], "- Sunday 2026-12-27 at 18:30: call the dentist");
        assert!(lines[2].contains("ask June to change one or take it out"));
        assert!(!list(json!({"about": "dentist"})).contains("plants"));
        assert!(list(json!({"about": "taxes"})).contains("plants"));
        let empty = list_reminders(&Vault::new().0, &json!({}), None).content;
        assert_eq!(empty, "No reminder is set.");
    }
}
