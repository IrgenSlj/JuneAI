//! What June knows of its person: one line a fact in `me/`, with their own
//! words, the day and the conversation. The files are theirs, and an edit
//! corrects June.
//!
//! Each fact is shown as it is made. `heard/{conversation}` holds those the
//! person has not answered yet, and goes with the conversation: a light fact
//! is filed already, and a close one waits there for their Keep.

use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use june_core::is_thread_id;
use june_runtime::rights;
use serde_json::{Value, json};

use super::claims::is_in;
use super::heard::{Fact, holds_any, words};
use super::{add_line, asks, files, iso, line, undo};
use crate::disk;
use crate::vault;

pub(crate) const FOLDER: &str = "me";
pub(crate) const HEARD: &str = "heard";
/// How a fact ends that came in a `.june` file: not the person's own word yet.
pub(crate) const FROM_FILE: &str = " (from file)";
const MOST: usize = 200;
/// The most facts of one file that a request carries.
const KNOWN: usize = 15;

/// Held across each change in `heard/`.
static LOCK: Mutex<()> = Mutex::new(());

/// Never filed from talk, whatever kind the model names: the person may ask
/// June to note such a thing.
const SENSITIVE: &str = "ill illness sick disease cancer diabetes diabetic asthma allergic allergy \
    allergies depressed depression anxiety therapy therapist psychiatrist counsellor counselor medication medicine pills pregnant \
    disabled disability wheelchair deaf surgery diagnosed adhd autism autistic \
    dementia epilepsy hiv addicted alcoholic salary debt debts loan mortgage bankrupt \
    income christian muslim jewish hindu buddhist catholic atheist shabbat sabbath ramadan confession \
    pray vote voted voter gay lesbian bisexual \
    trans transgender queer sexuality divorce divorced prison arrested";
const TASTES: &str = "love loves like likes enjoy enjoys play plays hobby hobbies favourite \
    favorite fan collect collects hate hates learning prefer prefers interested interest sing \
    sings paint paints garden gardening";

/// Where `fact` is filed, and whether it waits for the person's word. None if
/// it is of a kind that June files only when asked to.
fn home(fact: &Fact) -> Option<(&'static str, bool)> {
    let said = [words(&fact.words), words(&fact.fact)].concat();
    if said.iter().any(|word| is_in(word, SENSITIVE)) {
        return None;
    }
    if fact.about != "me" {
        return Some(("me/people.md", true));
    }
    let who = [
        "name",
        "called",
        "call me",
        "years old",
        "born",
        "birthday",
        "age",
    ];
    // A number may be an age, however it is said.
    let is_close = holds_any(&said, &who) || said.iter().any(|word| word.parse::<u32>().is_ok());
    let is_taste = said.iter().any(|word| is_in(word, TASTES));
    Some(match (is_close, is_taste) {
        (true, _) => ("me/about.md", true),
        (_, true) => ("me/interests.md", false),
        _ => ("me/about.md", false),
    })
}

fn head(file: &str) -> &'static str {
    match file {
        "me/people.md" => "# People in your life",
        "me/interests.md" => "# What you like and do",
        _ => "# About you",
    }
}

/// Files the light ones of `facts`, which the person said in conversation
/// `id` on `day`, and has all that are new shown. Returns whether any is.
pub(super) fn hear(root: &Path, id: &str, day: i64, facts: Vec<Fact>) -> io::Result<bool> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // An erasure takes the journal first, then what is shown.
    if !vault::journal_path(root, id).exists() {
        return Ok(false);
    }
    let mut shown = read(root, id)?;
    let before = shown.len();
    for fact in facts {
        let Some((file, waits)) = home(&fact) else {
            continue;
        };
        let (Ok(said), Ok(fact)) = (line(&fact.words, MOST), line(&fact.fact, MOST)) else {
            continue;
        };
        if is_known(root, &fact)? {
            continue;
        }
        let row = format!("- {fact} “{said}” ({}, {id})", iso(day));
        if !waits {
            add_line(root, file, head(file), &row)?;
        }
        let item =
            json!({ "fact": fact, "words": said, "file": file, "line": row, "waits": waits });
        shown.push(item);
    }
    if shown.len() == before {
        return Ok(false);
    }
    write(root, id, &shown)?;
    Ok(true)
}

/// What June tells the model it knows of the person: the newest facts of each
/// file, without their words and dates. A line the person wrote counts too,
/// and one from a `.june` file does not.
pub(crate) fn known(root: &Path) -> Vec<String> {
    let mut known = Vec::new();
    let mut held = files(root, FOLDER).unwrap_or_default();
    held.sort();
    for (_, bytes) in held {
        let text = String::from_utf8_lossy(&bytes);
        let lines = text
            .lines()
            .rev()
            .filter(|line| !line.trim_end().ends_with(FROM_FILE))
            .filter_map(|line| line.strip_prefix("- "));
        let facts = lines.map(|line| line.split(" “").next().unwrap_or(line).trim());
        let mut facts: Vec<_> = facts.filter_map(|fact| line(fact, MOST).ok()).collect();
        facts.retain(|fact| !fact.is_empty());
        facts.truncate(KNOWN);
        known.extend(facts.into_iter().rev());
    }
    known
}

/// Shows no longer what is filed from conversation `id`: the person has read
/// on. What waits for their word stays.
pub(crate) fn pass(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut shown = read(root, id)?;
    let before = shown.len();
    shown.retain(|item| item["waits"] == true);
    if shown.len() == before {
        return Ok(());
    }
    write(root, id, &shown)
}

/// Whether `fact` is filed or waits already.
fn is_known(root: &Path, fact: &str) -> io::Result<bool> {
    let start = format!("- {fact} ").to_lowercase();
    for (_, bytes) in files(root, FOLDER)? {
        let text = String::from_utf8_lossy(&bytes).to_lowercase();
        let mut own = text
            .lines()
            .filter(|line| !line.trim_end().ends_with(FROM_FILE));
        if own.any(|line| line.starts_with(&start)) {
            return Ok(true);
        }
    }
    let same = |item: &Value| {
        item["fact"]
            .as_str()
            .is_some_and(|it| it.eq_ignore_ascii_case(fact))
    };
    Ok(shown(root)?.iter().any(same))
}

/// The facts the person has not answered yet, oldest conversation first,
/// each with its `heard`, the conversation.
pub(crate) fn shown(root: &Path) -> io::Result<Vec<Value>> {
    let entries = match std::fs::read_dir(root.join(HEARD)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let mut ids = Vec::new();
    for entry in entries {
        ids.extend(entry?.file_name().into_string().ok());
    }
    ids.retain(|id| is_thread_id(id));
    ids.sort();
    let mut all = Vec::new();
    for id in ids {
        for mut item in read(root, &id)? {
            item["heard"] = id.as_str().into();
            item["told"] = true.into();
            all.push(item);
        }
    }
    Ok(all)
}

/// The person's word on a fact.
#[derive(Clone, Debug)]
pub(crate) enum Word {
    Keep,
    Forget,
    /// It is kept as they write it, a line of [`fixed`].
    Fix(String),
}

/// What the person wrote in place of a fact, as one line.
pub(crate) fn fixed(text: &str) -> Result<String, String> {
    // A quote with these marks would read as the words it was told in.
    let line = line(&text.replace(['“', '”'], "\""), MOST)?;
    match line.is_empty() {
        true => Err("a fact needs words; Forget takes it away".into()),
        false => Ok(line),
    }
}

/// `line` with the fact `text` in the person's own words of now. The day and
/// the conversation stay.
fn reworded(line: &str, text: &str) -> String {
    let from = line.rfind(" (").map_or("", |at| &line[at..]);
    format!("- {text} “{text}”{from}")
}

/// The person's `word` on the fact that `line` tells, heard in conversation
/// `id`: it stays, stays as they wrote it, or no trace of it does in `me/`.
/// False if none is shown.
pub(crate) fn decide(root: &Path, id: &str, line: &str, word: &Word) -> io::Result<bool> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut shown = read(root, id)?;
    let Some(at) = shown.iter().position(|item| item["line"] == line) else {
        return Ok(false);
    };
    let item = shown.remove(at);
    let file = item["file"].as_str().unwrap_or("me/about.md");
    match (word, item["waits"] == true) {
        (Word::Keep, true) => add_line(root, file, head(file), line)?,
        (Word::Keep, false) | (Word::Forget, true) => {}
        // One they edited or took out by hand is theirs.
        (Word::Forget, false) => _ = undo::change_line(root, file, line, None)?,
        (Word::Fix(text), waits) => {
            let (head, new) = (head(file), reworded(line, text));
            let to = Some((file, head, new.as_str()));
            if waits || undo::change_line(root, file, line, to)?.is_none() {
                add_line(root, file, head, &new)?;
            }
        }
    }
    write(root, id, &shown)?;
    // What June would ask is about the fact as she heard it.
    if !matches!(word, Word::Keep) {
        asks::erase(root, id)?;
    }
    Ok(true)
}

/// Nothing said in conversation `id` is shown any more. What is filed stays:
/// it goes at Forget, or by an edit of its file.
pub(crate) fn erase(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    asks::erase(root, id)?;
    write(root, id, &[])
}

fn read(root: &Path, id: &str) -> io::Result<Vec<Value>> {
    match std::fs::read(root.join(HEARD).join(id)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        bytes => Ok(serde_json::from_slice(&bytes?).unwrap_or_default()),
    }
}

fn write(root: &Path, id: &str, shown: &[Value]) -> io::Result<()> {
    let folder = root.join(HEARD);
    let path = folder.join(id);
    if shown.is_empty() {
        match std::fs::remove_file(&path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => disk::sync_dir_now(&folder),
        }
        return Ok(());
    }
    rights::make_folder(&folder)?;
    disk::replace(&path, serde_json::to_string(shown)?.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::super::tests::Vault;
    use super::*;

    const ID: &str = "th_01JD3K9V2Q8XN4M6P0R7S5T1WB";
    const DAY: i64 = 20_811;

    fn fact(words: &str, fact: &str, about: &str) -> Fact {
        let (words, fact) = (words.to_owned(), fact.to_owned());
        Fact {
            words,
            fact,
            about: about.to_owned(),
        }
    }

    /// A vault in which the conversation is held.
    fn talked() -> Vault {
        let vault = Vault::new();
        std::fs::create_dir(vault.0.join("journals")).unwrap();
        std::fs::write(vault::journal_path(&vault.0, ID), "").unwrap();
        vault
    }

    fn held(vault: &Vault, file: &str) -> String {
        std::fs::read_to_string(vault.0.as_path().join(file)).unwrap_or_default()
    }

    #[test]
    fn a_light_fact_is_filed_at_once_and_forget_leaves_no_trace() {
        let vault = talked();
        let root = vault.0.as_path();
        let plays = || vec![fact("I play chess", "The person plays chess.", "me")];
        assert!(hear(root, ID, DAY, plays()).unwrap());
        assert!(!hear(root, ID, DAY, plays()).unwrap(), "known already");
        let text = held(&vault, "me/interests.md");
        assert_eq!(text.matches("chess").count(), 2, "{text}");
        assert!(
            text.contains("“I play chess”") && text.contains(ID),
            "{text}"
        );

        let item = shown(root).unwrap().remove(0);
        assert_eq!(
            (&item["heard"], &item["waits"]),
            (&json!(ID), &json!(false))
        );
        let row = item["line"].as_str().unwrap();
        assert!(decide(root, ID, row, &Word::Forget).unwrap());
        assert!(!held(&vault, "me/interests.md").contains("chess"));
        assert!(shown(root).unwrap().is_empty());
        assert!(!root.join(HEARD).join(ID).exists());
        assert!(
            !decide(root, ID, row, &Word::Keep).unwrap(),
            "answered once"
        );
        assert!(!held(&vault, "me/interests.md").contains("chess"));
    }

    #[test]
    fn a_close_fact_waits_for_keep() {
        for (words, said, about, file) in [
            (
                "My sister Eva is a vet",
                "Their sister Eva is a vet.",
                "family",
                "me/people.md",
            ),
            (
                "Call me Sam",
                "The person's name is Sam.",
                "me",
                "me/about.md",
            ),
            ("I'm 24", "The person is 24.", "me", "me/about.md"),
        ] {
            for keep in [true, false] {
                let vault = talked();
                let root = vault.0.as_path();
                assert!(hear(root, ID, DAY, vec![fact(words, said, about)]).unwrap());
                assert!(!root.join(FOLDER).exists(), "{words}");
                let item = shown(root).unwrap().remove(0);
                let word = if keep { Word::Keep } else { Word::Forget };
                assert!(decide(root, ID, item["line"].as_str().unwrap(), &word).unwrap());
                assert_eq!(held(&vault, file).contains(words), keep, "{words}");
                assert!(shown(root).unwrap().is_empty());
            }
        }
    }

    #[test]
    fn a_fact_the_person_fixes_is_filed_in_their_words_alone() {
        let play = fact("I play chess", "The person plays chess.", "me");
        let sister = fact(
            "My sister Eva is a vet",
            "Their sister Eva is a vet.",
            "family",
        );
        for (heard, file, by_hand) in [
            (&play, "me/interests.md", false),
            (&play, "me/interests.md", true),
            (&sister, "me/people.md", false),
        ] {
            let vault = talked();
            let root = vault.0.as_path();
            let heard = fact(&heard.words, &heard.fact, &heard.about);
            assert!(hear(root, ID, DAY, vec![heard]).unwrap());
            if by_hand {
                std::fs::write(root.join(file), "# Mine\n").unwrap();
            }
            let item = shown(root).unwrap().remove(0);
            let new = fixed("  It is “go”,\n not that. ").unwrap();
            assert_eq!(new, "It is \"go\", not that.");
            let row = item["line"].as_str().unwrap();
            assert!(decide(root, ID, row, &Word::Fix(new.clone())).unwrap());
            let text = held(&vault, file);
            let rows: Vec<&str> = text.lines().filter(|line| line.starts_with("- ")).collect();
            let [row] = rows[..] else { panic!("{text}") };
            assert_eq!(row, format!("- {new} “{new}” ({}, {ID})", iso(DAY)));
            assert_eq!(known(root), [new]);
            assert!(shown(root).unwrap().is_empty());
        }
        assert!(fixed(" \n").is_err() && fixed(&"x".repeat(MOST + 1)).is_err());
    }

    #[test]
    fn a_plain_word_of_health_money_faith_politics_or_sexuality_is_never_filed() {
        let vault = talked();
        for (words, said) in [
            ("I'm diabetic", "The person is diabetic."),
            ("I owe a lot", "The person has debts."),
            ("I am a Christian", "The person is Christian."),
            ("I voted green", "The person voted green."),
            ("I'm gay", "The person is gay."),
            ("I see a counsellor", "The person sees a counsellor."),
            ("I light candles for Shabbat", "The person lights candles."),
        ] {
            let facts = vec![fact(words, said, "me")];
            assert!(!hear(vault.0.as_path(), ID, DAY, facts).unwrap(), "{words}");
        }
        assert!(
            !vault.0.as_path().join(FOLDER).exists() && !vault.0.as_path().join(HEARD).exists()
        );
    }

    #[test]
    fn a_filed_fact_is_shown_until_the_next_message_and_a_waiting_one_stays() {
        let vault = talked();
        let root = vault.0.as_path();
        let light = fact("I play chess", "The person plays chess.", "me");
        let close = fact("Call me Sam", "The person's name is Sam.", "me");
        hear(root, ID, DAY, vec![light, close]).unwrap();
        pass(root, ID).unwrap();
        let shown = shown(root).unwrap();
        assert_eq!(shown.len(), 1);
        assert_eq!(shown[0]["words"], "Call me Sam");
        assert!(held(&vault, "me/interests.md").contains("chess"));
    }

    #[test]
    fn the_model_hears_the_newest_facts_and_the_persons_own_lines() {
        let vault = talked();
        let root = vault.0.as_path();
        assert!(known(root).is_empty());
        hear(
            root,
            ID,
            DAY,
            vec![fact("I play chess", "The person plays chess.", "me")],
        )
        .unwrap();
        let file = root.join("me/interests.md");
        let text = std::fs::read_to_string(&file).unwrap() + "- I bake on Sundays\n\nNo fact.\n";
        std::fs::write(&file, text).unwrap();
        assert_eq!(
            known(root),
            ["The person plays chess.", "I bake on Sundays"]
        );
        let many: String = (0..40).map(|at| format!("- Fact {at}\n")).collect();
        std::fs::write(&file, many).unwrap();
        let held = known(root);
        assert_eq!(
            (held.len(), &held[0][..], &held[14][..]),
            (15, "Fact 25", "Fact 39")
        );
    }

    #[test]
    fn an_erased_conversation_shows_nothing_and_what_is_filed_stays() {
        let vault = talked();
        let root = vault.0.as_path();
        let plays = || vec![fact("I play chess", "The person plays chess.", "me")];
        assert!(hear(root, ID, DAY, plays()).unwrap());
        std::fs::remove_file(vault::journal_path(root, ID)).unwrap();
        erase(root, ID).unwrap();
        assert!(shown(root).unwrap().is_empty());
        assert!(held(&vault, "me/interests.md").contains("chess"));
        let late = vec![fact("I bake", "The person bakes.", "me")];
        assert!(
            !hear(root, ID, DAY, late).unwrap(),
            "the answer came too late"
        );
    }
}
