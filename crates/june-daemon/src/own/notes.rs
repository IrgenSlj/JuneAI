//! Notes: what the person asked June to keep. Each note is one Markdown
//! file, `notes/2026-12-22-boiler-code.md`, with its title as the heading:
//!
//! ```text
//! # Boiler code
//!
//! The boiler code is E4.
//! ```
//!
//! The person may edit, rename, move into folders or delete them, and add
//! their own; June reads the files anew for each search. A repeated save makes
//! a second note; June writes over one only when they ask to change it.

use std::collections::BTreeSet;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_runtime::rights;
use serde_json::{Value, json};

use super::claims::{TAKES, is_in};
use super::{Run, change, done, iso, kept, line, today, tool, undo};
use crate::disk;
use crate::need::{Level, Need};
use crate::vault;

pub(super) const FOLDER: &str = "notes";
pub(super) const SAVE: &str = "save_note";
pub(super) const FIND: &str = "find_notes";
/// The most letters of a title, of a file's name and of a note.
const TITLE: usize = 100;
const NAME: usize = 50;
const TEXT: usize = 20_000;
/// The most letters of a note in the window's row for the call.
const ROW: usize = 100;
/// The most notes one search shows, the letters it shows of each, and the
/// most titles it names when no note fits.
const SHOWN: usize = 5;
const EXCERPT: usize = 800;
const NAMED: usize = 20;
/// Told where no note fits. A small model took "no note" for "nobody told me",
/// though the conversation held the answer.
const ALSO_LOOK: &str = "What the person told you in this conversation counts too, saved or \
    not: if the answer is there, give it.";
/// Without this a small model answers every question from the note it got.
const MAY_NOT_MATTER: &str = "Notes are found by their words, so they may not matter. If they do \
     not answer the question, answer as if they were not here, and call another tool if that fits.\n\n";

/// The most telling words of a note that is about each of them.
const SHORT: usize = 8;

/// How a question begins, for one without its mark.
pub(super) const ASKING: &str = "how what whats when whens where wheres which who whos whose";
/// First words that ask for a search with no question in them.
const LOOKING: &str = "find look search";
/// Words of four letters or more that say nothing of a note's subject, and
/// two short ones that look like names.
const COMMON: &str = "about after again also been before best call came cant come could does doing \
     done dont down even ever every find from gave give good have hear help here into ive ill just \
     keep know last like long look made make many mean more most much must need next note noted \
     notes only other over please remember said same save saved should show some still such sure \
     tell than thank thanks that their them then there these they thing think this time today told \
     tomorrow very want wanted well were what whats when whens where wheres which while whose will \
     with work would write wrote year yesterday your";

/// Words that ask to keep something.
const KEEPING: &str = "add forget jot keep list log lose memo note noted notes put record remember \
     remind reminder save store write";
/// What the model reads when it makes a note that nobody asked for.
const UNASKED: &str = "Nothing was saved: they told you this and did not ask for a note. Answer \
     what they said, and ask in one short question whether to keep it as a note.";

pub(super) fn tools() -> [(ToolDef, Run); 2] {
    let save = tool(
        SAVE,
        "Save a note the person can open later. Only when they ask you to note, write down, keep, \
         remember or not lose something, such as \"remember that…\". You remember nothing after \
         this conversation unless you call it. Not for what they merely tell you, not for habits, \
         and not for reminders with a time. When they ask to change a note, call it with its title \
         and the whole new text.",
        ToolEffect::Write,
        json!({
            "title": {"type": "string", "description": "A few words that name the note"},
            "text": {"type": "string", "description": "The note, in the person's own words"},
        }),
        &["title", "text"],
    );
    let find = tool(
        FIND,
        "Search the person's notes. The only way to know what they noted or told you earlier. \
         Call it first when they ask where, what or whether they wrote, said or kept something, \
         and when they ask for something of their own that you do not know, such as a code, a \
         number, a password, a name or a place.",
        ToolEffect::Read,
        json!({
            "words": {"type": "string", "description": "Words the note may hold"},
        }),
        &["words"],
    );
    [
        (save, |root, said, call| {
            save_note(root, said, &call.arguments, today())
        }),
        (find, |root, _, call| find_notes(root, &call.arguments)),
    ]
}

/// Whether June can add a file to the notes, if there is a folder of them.
pub(crate) fn need(root: &Path) -> Need {
    let folder = root.join(FOLDER);
    let wrong = match std::fs::metadata(&folder) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Need::met("notes"),
        Err(error) => error.to_string(),
        Ok(found) if !found.is_dir() => "it is not a folder".to_owned(),
        Ok(found) if found.permissions().readonly() => "it is read-only".to_owned(),
        Ok(_) => return Need::met("notes"),
    };
    Need::unmet(
        "notes",
        Level::Limited,
        format!(
            "I cannot save notes: I cannot write in {}: {wrong}. I can still answer.",
            folder.display()
        ),
        "Can you make it a folder where you may write?",
    )
}

fn save_note(root: &Path, said: &str, asked: &Value, today: Option<i64>) -> ToolResult {
    let wish = change::wish(said, false);
    if wish == Some(change::Wish::Out) {
        return ToolResult::error(change::CALL_OUT);
    }
    if wish.is_none() && !asks_for(said, KEEPING) {
        return ToolResult::error(UNASKED);
    }
    let text = asked["text"].as_str().unwrap_or_default().trim();
    let title = match line(asked["title"].as_str().unwrap_or_default(), TITLE) {
        Ok(title) => title,
        Err(why) => return ToolResult::error(&format!("Nothing was saved. {why}")),
    };
    if title.is_empty() || text.is_empty() {
        return ToolResult::error("Nothing was saved. A note needs a title and a text.");
    }
    if text.chars().count() > TEXT {
        return ToolResult::error("Nothing was saved. The note is too long; save it in parts.");
    }
    if change::adds(said) {
        return change::add(root, said, &title, text);
    }
    if wish.is_some() {
        return change::note(root, said, &title, text);
    }
    match write(root, &title, text, today) {
        Ok(file) => kept(
            &format!("Saved in the vault as {file}: {text}"),
            format!("saved {file}: {}", start(text)),
            undo::of_note(&file, &whole(&title, text)),
        ),
        Err(error) => ToolResult::error(&format!(
            "Nothing was saved: June cannot write in {FOLDER}: {error}. Tell the person."
        )),
    }
}

/// Whether the person asks for something in `said`, with one of the words
/// `asking`, or answers a question about it. Three words or fewer are such an
/// answer in any language, so nobody is asked twice. A small model makes a
/// note of any plain statement after a few real ones.
pub(super) fn asks_for(said: &str, asking: &str) -> bool {
    let words = plain(said);
    let words: Vec<&str> = words.split(' ').collect();
    let first = words.first().is_some_and(|word| is_in(word, TAKES));
    first || words.len() < 4 || words.iter().any(|word| is_in(word, asking))
}

/// The first line of `text`, cut for one row of the window.
pub(super) fn start(text: &str) -> String {
    let line = text.lines().next().unwrap_or_default();
    let shown: String = line.chars().take(ROW).collect();
    let more = if shown.len() < text.len() { "…" } else { "" };
    format!("{shown}{more}")
}

/// Writes the note as a new file, returned from the vault's folder, once it
/// is on the disk.
fn write(root: &Path, title: &str, text: &str, today: Option<i64>) -> io::Result<String> {
    let folder = root.join(FOLDER);
    rights::make_folder(&folder)?;
    let day = today
        .map(|day| format!("{}-", iso(day)))
        .unwrap_or_default();
    let name = format!("{day}{}", slug(title));
    let mut copy = 1;
    loop {
        let name = match copy {
            1 => format!("{name}.md"),
            _ => format!("{name}-{copy}.md"),
        };
        let path = folder.join(&name);
        let new = rights::options().write(true).create_new(true).open(&path);
        let mut file = match new {
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                copy += 1;
                continue;
            }
            file => file?,
        };
        let written = file
            .write_all(whole(title, text).as_bytes())
            .and_then(|()| file.sync_all())
            .and_then(|()| undo::is_held(std::fs::read(&path)? == whole(title, text).as_bytes()));
        if let Err(error) = written {
            // Half a note must not be found later as a whole one.
            let _ = std::fs::remove_file(&path);
            return Err(error);
        }
        disk::sync_dir_now(&folder);
        return Ok(format!("{FOLDER}/{name}"));
    }
}

/// A note's file.
fn whole(title: &str, text: &str) -> String {
    format!("# {title}\n\n{text}\n")
}

/// `title` as a file's name: its letters and digits, in any script, with a
/// hyphen for all between.
fn slug(title: &str) -> String {
    let title = title.to_lowercase().replace(['\'', '’'], "");
    let parts = title.split(|c: char| !c.is_alphanumeric());
    let mut slug = String::new();
    for part in parts.filter(|part| !part.is_empty()) {
        if slug.chars().count() + part.chars().count() >= NAME {
            break;
        }
        if !slug.is_empty() {
            slug.push('-');
        }
        slug.push_str(part);
    }
    if slug.is_empty() {
        slug.push_str("note");
    }
    slug
}

fn find_notes(root: &Path, asked: &Value) -> ToolResult {
    let mut notes = match read(root) {
        Ok(notes) => notes,
        Err(error) => {
            return ToolResult::error(&format!(
                "June cannot read the notes: {error}. Tell the person."
            ));
        }
    };
    if notes.is_empty() {
        let none = format!("There is no note yet. {ALSO_LOOK}");
        return done(&none, "found no note".to_owned());
    }
    // The newest first, also among notes that fit as well.
    notes.sort_by(|a, b| (b.changed, &b.file).cmp(&(a.changed, &a.file)));
    let words = plain(asked["words"].as_str().unwrap_or_default());
    let words: BTreeSet<&str> = words.split_whitespace().collect();
    let mut found = rank(&notes, &words);
    let count = found.len();
    found.truncate(SHOWN);
    if found.is_empty() {
        let files: Vec<&str> = notes.iter().map(|note| &note.file[..]).collect();
        let named = files[..files.len().min(NAMED)].join(", ");
        return done(
            &format!(
                "No note holds these words. The newest notes: {named}. If one of them may be it, \
                 search again with a word of its name. {ALSO_LOOK}"
            ),
            "found no note".to_owned(),
        );
    }
    let mut told = MAY_NOT_MATTER.to_owned();
    told.push_str(&match count {
        1 => "One note fits:".to_owned(),
        _ if count > SHOWN => format!("{count} notes fit. The best {SHOWN}:"),
        _ => format!("{count} notes fit, the best first:"),
    });
    for note in &found {
        told.push_str(&format!("\n\n{}:\n{}", note.file, excerpt(note, &words)));
    }
    let noun = if count == 1 { "note" } else { "notes" };
    done(&told, format!("found {count} {noun}"))
}

/// `text` as the search compares it: lower case, words apart by one space,
/// and "Wi-Fi" the same as "wifi".
pub(super) fn plain(text: &str) -> String {
    let text = text.to_lowercase().replace(['-', '\'', '’'], "");
    let words = text.split(|c: char| !c.is_alphanumeric());
    let words: Vec<&str> = words.filter(|word| !word.is_empty()).collect();
    words.join(" ")
}

/// Whether plain `text` holds `word`, also inside a longer word unless it is
/// so short that it would be in almost any.
fn holds(text: &str, word: &str) -> bool {
    if word.chars().count() < 3 {
        return text.split(' ').any(|other| other == word);
    }
    text.contains(word)
}

/// The notes that hold one of `words` or more, the best first. A word counts
/// for less the more notes hold it, so "the" decides nothing.
fn rank<'a>(notes: &'a [Note], words: &BTreeSet<&str>) -> Vec<&'a Note> {
    let mut scores = vec![0.0; notes.len()];
    for word in words {
        let fits: Vec<bool> = notes.iter().map(|note| holds(&note.plain, word)).collect();
        let holders = fits.iter().filter(|fits| **fits).count();
        for (score, _) in scores.iter_mut().zip(fits).filter(|(_, fits)| *fits) {
            *score += 1.0 / holders as f64;
        }
    }
    let mut fits: Vec<(f64, &Note)> = scores.into_iter().zip(notes).collect();
    fits.retain(|(score, _)| *score > 0.0);
    fits.sort_by(|a, b| b.0.total_cmp(&a.0));
    fits.into_iter().map(|(_, note)| note).collect()
}

/// The note's text, or the lines from just before the first of `words` when
/// it is long.
fn excerpt(note: &Note, words: &BTreeSet<&str>) -> String {
    let text = note.text.trim();
    if text.chars().count() <= EXCERPT {
        return text.to_owned();
    }
    let fits = |line: &str| {
        let line = plain(line);
        words.iter().any(|word| holds(&line, word))
    };
    let first = text.lines().position(fits).unwrap_or(0).saturating_sub(1);
    let from = text.lines().skip(first).collect::<Vec<_>>().join("\n");
    let shown: String = from.chars().take(EXCERPT).collect();
    format!("{shown}… (this is a part of a longer note)")
}

/// The search that may answer `message`, if it is a question. A note fits
/// when its title shares one telling word with it, or its text shares two;
/// one is enough in a short text for a question that begins with "where" or
/// the like. A question about one of `habits` is not for the notes.
pub(super) fn first_look(root: &Path, message: &str, habits: &BTreeSet<String>) -> Option<Call> {
    let start = plain(message.split_whitespace().next()?);
    let open = is_in(&start, ASKING);
    let asks = open || is_in(&start, LOOKING);
    if !message.contains(['?', '？', '؟']) && !asks {
        return None;
    }
    let asked = telling(message);
    let mut words = BTreeSet::new();
    for note in read(root).ok()? {
        let shared = |text: &str| -> BTreeSet<String> {
            let text = plain(text);
            let told = text.split(' ').filter(|word| !is_common(word));
            let shared = told.filter(|word| asked.iter().any(|asked| is_same(asked, word)));
            shared.map(str::to_owned).collect()
        };
        let title = shared(&note.title());
        if title.is_empty() {
            let text = shared(&note.text);
            if text.len() > 1 || (open && telling(&note.text).len() <= SHORT) {
                words.extend(text);
            }
        } else {
            words.extend(title);
        }
    }
    let habits: Vec<String> = habits.iter().map(|habit| plain(habit)).collect();
    let is_habit = |word: &String| {
        let mut names = habits.iter().flat_map(|habit| habit.split(' '));
        names.any(|name| is_same(name, word))
    };
    if words.iter().all(is_habit) {
        return None;
    }
    let words = Vec::from_iter(words).join(" ");
    Some(Call {
        id: String::new(),
        name: FIND.to_owned(),
        arguments: json!({ "words": words }),
    })
}

/// The words of `message` that may name a subject: those of four letters or
/// more that are not common, and shorter ones written as a name.
pub(super) fn telling(message: &str) -> BTreeSet<String> {
    let mut words = BTreeSet::new();
    let mut begins = true;
    for word in message.split_whitespace() {
        let name = !begins && word.starts_with(char::is_uppercase);
        begins = word.ends_with(['.', '!', '?', ':']);
        let least = if name { 3 } else { 4 };
        let word = plain(word);
        let long = word.split(' ').filter(|word| word.chars().count() >= least);
        words.extend(long.filter(|word| !is_common(word)).map(str::to_owned));
    }
    words
}

pub(super) fn is_common(word: &str) -> bool {
    COMMON.split(' ').any(|common| common == word)
}

/// Whether two plain words are one but for a short ending, as "code" and
/// "codes" or "Tom" and "Tom's".
pub(super) fn is_same(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let letters = short.chars().count();
    letters > 2 && long.starts_with(short) && long.chars().count() - letters < 3
}

pub(super) struct Note {
    /// From the vault's folder, with `/` between folders.
    pub(super) file: String,
    pub(super) text: String,
    /// The name and the text, to search in.
    plain: String,
    changed: SystemTime,
}

impl Note {
    /// The file's name and the first heading in the text.
    pub(super) fn title(&self) -> String {
        let name = self.file.rsplit('/').next().unwrap_or_default();
        let name = name.trim_end_matches(".md").replace('-', " ");
        let heading = self.text.lines().find_map(|line| line.strip_prefix('#'));
        format!("{name} {}", heading.unwrap_or_default())
    }
}

/// Every Markdown file in the notes and the folders in them. A hidden file
/// is no note, and a link is not followed.
pub(super) fn read(root: &Path) -> io::Result<Vec<Note>> {
    let mut notes = Vec::new();
    let mut folders: Vec<PathBuf> = vec![root.join(FOLDER)];
    while let Some(folder) = folders.pop() {
        let files = match std::fs::read_dir(&folder) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            files => files?,
        };
        for entry in files {
            let entry = entry?;
            let (path, kind) = (entry.path(), entry.file_type()?);
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if kind.is_dir() {
                folders.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|kind| kind == "md") {
                let text = String::from_utf8_lossy(&std::fs::read(&path)?).into_owned();
                let file = vault::relative_path(root, &path);
                notes.push(Note {
                    plain: plain(&format!("{}\n{text}", file.replace('-', " "))),
                    changed: entry.metadata()?.modified()?,
                    file,
                    text,
                });
            }
        }
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use june_core::parse_date;

    use super::super::tests::Vault;
    use super::*;

    fn save(vault: &Vault, title: &str, text: &str) -> ToolResult {
        let asked = json!({"title": title, "text": text});
        save_note(&vault.0, "", &asked, parse_date("2026-12-22"))
    }

    fn find(vault: &Vault, words: &str) -> String {
        let result = find_notes(&vault.0, &json!({ "words": words }));
        assert!(!result.is_error, "{}", result.content);
        result.content
    }

    #[test]
    fn a_note_is_a_file_of_its_own_and_none_is_written_over() {
        let vault = Vault::new();
        let saved = save(&vault, "Boiler code", "The boiler code is E4.");
        assert_eq!(
            saved.details.unwrap()["said"],
            "saved notes/2026-12-22-boiler-code.md: The boiler code is E4."
        );
        save(&vault, "Boiler code", "It is E5 now.");
        let read = |file: &str| std::fs::read_to_string(vault.0.join("notes").join(file)).unwrap();
        assert_eq!(
            read("2026-12-22-boiler-code.md"),
            "# Boiler code\n\nThe boiler code is E4.\n"
        );
        assert_eq!(
            read("2026-12-22-boiler-code-2.md"),
            "# Boiler code\n\nIt is E5 now.\n"
        );
    }

    #[test]
    fn a_title_names_a_file_in_the_folder_whatever_it_holds() {
        let long = "word ".repeat(19);
        for (title, name) in [
            ("../../core/node.json", "core-node-json"),
            ("Où est la clé?", "où-est-la-clé"),
            ("Код от двери", "код-от-двери"),
            ("Tom's birthday", "toms-birthday"),
            ("?!", "note"),
            (&long, "word-word-word-word-word-word-word-word-word-word"),
        ] {
            assert_eq!(slug(title), name);
        }
    }

    #[test]
    fn a_note_with_nothing_in_it_is_refused() {
        let vault = Vault::new();
        for (title, text) in [("", "E4"), ("Code", " "), (&"a".repeat(101), "E4")] {
            let refused = save(&vault, title, text);
            assert!(refused.is_error && refused.content.starts_with("Nothing was saved."));
        }
        assert!(!vault.0.join("notes").exists());
        assert!(find(&vault, "code").starts_with("There is no note yet."));
    }

    #[test]
    fn a_note_is_found_by_a_word_in_it_wherever_the_person_put_it() {
        let vault = Vault::new();
        save(
            &vault,
            "Home network",
            "The Wi-Fi password is on the fridge.",
        );
        save(&vault, "Locker", "The locker at the gym is number 41.");
        let own = vault.0.join("notes/Travel/Lisbon plans.md");
        std::fs::create_dir_all(own.parent().unwrap()).unwrap();
        std::fs::write(&own, "Ask Ana about the tram.\n").unwrap();
        std::fs::write(vault.0.join("notes/.draft.md"), "tram").unwrap();
        std::fs::write(vault.0.join("notes/photo.png"), "tram").unwrap();

        let tram = find(&vault, "TRAM");
        let fits = "One note fits:\n\nnotes/Travel/Lisbon plans.md:\nAsk Ana about the tram.";
        assert_eq!(tram, format!("{MAY_NOT_MATTER}{fits}"));
        assert!(find(&vault, "lisbon").contains("Ask Ana"));
        assert!(find(&vault, "wifi").contains("on the fridge"));
        // The word that fewer notes hold decides, not "the" or "number".
        let best = find(&vault, "the locker number");
        let first = "3 notes fit, the best first:\n\nnotes/2026-12-22-locker.md";
        assert!(
            best.starts_with(&format!("{MAY_NOT_MATTER}{first}")),
            "{best}"
        );
        let none = find(&vault, "passport");
        assert!(none.starts_with("No note holds these words."), "{none}");
        assert!(none.contains("notes/2026-12-22-locker.md"), "{none}");
        assert!(none.ends_with(ALSO_LOOK), "{none}");
        assert!(find(&Vault::new(), "passport").ends_with(ALSO_LOOK));
    }

    #[test]
    fn a_long_note_shows_the_part_that_holds_the_word() {
        let vault = Vault::new();
        let text = format!(
            "{}The spare key is with Tom.\nEnd.",
            "Nothing here.\n".repeat(200)
        );
        save(&vault, "House", &text);
        let found = find(&vault, "spare key");
        assert!(found.contains("The spare key is with Tom."), "{found}");
        assert!(!found.contains("End.\nNothing"), "{found}");
        assert!(found.len() < 400, "{}", found.len());
    }

    #[test]
    fn june_looks_first_only_when_a_note_may_answer_a_question() {
        let vault = Vault::new();
        for (title, text) in [
            ("Boiler code", "The boiler code is E4."),
            ("Tom's birthday idea", "A telescope."),
            ("Home", "The Wi-Fi password is on the fridge."),
            ("Good walk", "Along the river, with Ana."),
        ] {
            save(&vault, title, text);
        }
        let habits = BTreeSet::from(["walk".to_owned()]);
        for (message, words) in [
            ("What was the boiler code?", Some("boiler code")),
            ("what were the boiler codes", Some("boiler code")),
            ("What did I want to give Tom?", Some("toms")),
            ("Where's the wifi password?", Some("password wifi")),
            ("Look up the boiler code.", Some("boiler code")),
            // One word of a text is too little, a statement asks nothing,
            // and the habits answer for a habit.
            ("Is Ana well?", None),
            ("Did you change the password?", None),
            ("The boiler code changed.", None),
            ("How long did I walk today?", None),
            ("What can you do with that?", None),
        ] {
            let call = first_look(&vault.0, message, &habits);
            let asked = call.map(|call| call.arguments["words"].as_str().unwrap().to_owned());
            assert_eq!(asked.as_deref(), words, "{message}");
        }
    }
    /// Asked where to put the fern, June once said that she could not know,
    /// with the note of it saved a minute before.
    #[test]
    fn one_word_of_a_short_note_is_enough_for_an_open_question() {
        let vault = Vault::new();
        save(&vault, "Plant care", "The fern likes shade.");
        let long = "Bring the tent, stove, lamp, ropes, boots, matches, water, bread, cheese, \
                    apples, blankets and the ticket.";
        save(&vault, "Trip", long);
        let words = |message: &str| {
            let call = first_look(&vault.0, message, &BTreeSet::new())?;
            Some(call.arguments["words"].as_str().unwrap().to_owned())
        };
        let both = "Where should I put the fern, and what do I have to do tomorrow?";
        assert_eq!(words(both).as_deref(), Some("fern"));
        assert_eq!(words("what does a fern need").as_deref(), Some("fern"));
        assert_eq!(words("Is the fern big?"), None, "no open question");
        assert_eq!(words("How do I make cheese?"), None, "a long note");
    }

    #[test]
    fn a_note_is_kept_only_when_they_ask_for_one() {
        for said in [
            "Note that the boiler code is E4.",
            "Remember: the spare key is under the pot",
            "Idea for Tom's birthday: a telescope. Don't let me lose it.",
            "Can you jot down the plate number, 44-XY-12?",
            "Yes, please do that for me",
            "Sim, por favor",
        ] {
            assert!(asks_for(said, KEEPING), "{said}");
        }
        for said in [
            "My sister has a new job.",
            "It rained all morning.",
            "Tom is turning forty this year.",
        ] {
            assert!(!asks_for(said, KEEPING), "{said}");
        }
        let vault = Vault::new();
        let asked = json!({"title": "New job", "text": "My sister has a new job."});
        let result = save_note(&vault.0, "My sister has a new job.", &asked, None);
        assert!(result.is_error && result.content.starts_with("Nothing was saved"));
        assert!(!vault.0.join(FOLDER).exists());
    }
}
