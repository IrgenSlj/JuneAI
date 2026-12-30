//! What June asks its person first: one hello in a new vault, then at most
//! one question a day, about a pastime they just told of. Code asks, never a
//! model, and only where each word they said is on the lists here: so no
//! question can touch health, money, faith, politics, sexuality or another
//! person. An answer is an ordinary message, which June listens to as to any.
//!
//! `asked.json` holds the day of the last one and the one that is open. One
//! that cannot be read keeps June from asking.

use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use serde_json::{Value, json};

use super::claims::is_in;
use super::heard::words;
use crate::disk;

const FILE: &str = "asked.json";

/// Held across each change of the file.
static LOCK: Mutex<()> = Mutex::new(());

/// Words that say nothing of their own beside a pastime.
const PLAIN: &str = "i m am my is a an the to and in it really also often sometimes always";
/// When they do it: June does not ask that again.
const TIMES: &str = "most every each day days daily morning mornings afternoon afternoons evening \
    evenings night nights week weekly weekend weekends month monthly year summer winter spring \
    autumn";
const DOES: &str = "play paint draw sing cook bake garden knit sew swim run cycle hike climb ski \
    dance";
/// What a person can do that is no pastime, unless they name one.
const NEEDS_ONE: &str = "play run draw";
const LIKES: &str = "love like enjoy hobby favourite favorite fan of learning playing painting \
    drawing singing cooking baking gardening knitting sewing swimming running cycling hiking \
    climbing skiing dancing reading collecting";
const PASTIMES: &str = "chess checkers bridge cards football soccer tennis badminton basketball \
    volleyball hockey golf guitar piano violin cello flute drums saxophone trumpet music jazz \
    songs landscapes portraits watercolours watercolors bread cakes vegetables flowers roses \
    tomatoes books novels poetry films photography pottery woodworking origami astronomy \
    birdwatching puzzles crosswords stamps coins records mountains forest sea hiking cycling \
    swimming running climbing skiing sailing dancing cooking baking gardening knitting sewing \
    painting drawing singing reading";

/// The question about what the person `said`, and the words an answer begins
/// with. None unless each word is known to be harmless.
fn question(said: &str) -> Option<(String, String)> {
    let said = said.trim_matches(|c: char| c.is_whitespace() || ".,!?".contains(c));
    let all = words(said);
    let any = |list: &str| all.iter().any(|word| is_in(word, list));
    let known = |word: &String| {
        [PLAIN, TIMES, DOES, LIKES, PASTIMES]
            .iter()
            .any(|list| is_in(word, list))
    };
    if !all.first().is_some_and(|word| is_in(word, "i my")) || !all.iter().all(known) {
        return None;
    }
    let (asks, begin) = if any("learning") {
        ("What made you start?", "because")
    } else if any(LIKES) && any(PASTIMES) {
        ("What do you like about it?", "because")
    } else if any(DOES) && (any(PASTIMES) || !any(NEEDS_ONE)) {
        if any(TIMES) {
            ("What do you like about it?", "because")
        } else {
            ("When do you do that most?", "mostly")
        }
    } else {
        return None;
    };
    Some((
        format!("You said “{said}”. {asks}"),
        format!("{said} {begin} "),
    ))
}

/// Has June say hello in the vault at `root`, if it is new: nothing was ever
/// said, noted or asked in it.
pub(crate) fn greet(root: &Path, day: Option<i64>) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    for held in ["journals", "threads", super::me::FOLDER] {
        match std::fs::read_dir(root.join(held)) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
            Ok(mut entries) => {
                if entries.next().is_some() {
                    return Ok(());
                }
            }
        }
    }
    match read(root)? {
        Some(_) => Ok(()),
        None => write(root, day, &json!({ "hello": true })),
    }
}

/// Asks about the first of what the person `told` on `day` in conversation
/// `id` that June may ask about, if it asked nothing that day and the person
/// is `free`. Returns whether it did.
pub(crate) fn ask(
    root: &Path,
    id: &str,
    day: i64,
    told: &[String],
    free: impl FnOnce() -> bool,
) -> io::Result<bool> {
    let Some((title, begin)) = told.iter().find_map(|said| question(said)) else {
        return Ok(false);
    };
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // A clock set back gives no second question.
    let asked = read(root)?.and_then(|asked| asked["day"].as_i64());
    if asked.is_some_and(|asked| day <= asked) || !free() {
        return Ok(false);
    }
    let open = json!({ "question": title, "begin": begin, "from": id });
    write(root, Some(day), &open)?;
    Ok(true)
}

/// What June asks now: `hello`, or a `question` and the words an answer to
/// it may `begin` with.
pub(crate) fn open(root: &Path) -> io::Result<Option<Value>> {
    let mut open = read(root)?.map_or(Value::Null, |mut asked| asked["open"].take());
    if !open.is_object() {
        return Ok(None);
    }
    open["told"] = true.into();
    Ok(Some(open))
}

/// What June asks is answered, or the person goes on without. Returns
/// whether it asked anything.
pub(crate) fn pass(root: &Path) -> io::Result<bool> {
    close(root, |_| true)
}

/// June asks no longer about what was said in conversation `id`.
pub(crate) fn erase(root: &Path, id: &str) -> io::Result<()> {
    close(root, |open| open["from"] == id).map(drop)
}

fn close(root: &Path, which: impl FnOnce(&Value) -> bool) -> io::Result<bool> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(asked) = read(root)?.filter(|it| it["open"].is_object() && which(&it["open"])) else {
        return Ok(false);
    };
    write(root, asked["day"].as_i64(), &Value::Null)?;
    Ok(true)
}

fn read(root: &Path) -> io::Result<Option<Value>> {
    let bytes = match std::fs::read(root.join(FILE)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        bytes => bytes?,
    };
    let asked = serde_json::from_slice::<Value>(&bytes).ok();
    let asked = asked.filter(|asked| asked["version"] == 1);
    let damaged = || io::Error::new(io::ErrorKind::InvalidData, format!("{FILE} is damaged"));
    asked.map(Some).ok_or_else(damaged)
}

fn write(root: &Path, day: Option<i64>, open: &Value) -> io::Result<()> {
    let asked = json!({ "version": 1, "day": day, "open": open });
    disk::replace(&root.join(FILE), asked.to_string().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::super::tests::Vault;
    use super::*;

    const ID: &str = "thr_0000000000000000000000000a";
    const DAY: i64 = 20_811;

    fn told(words: &str) -> Vec<String> {
        vec![words.to_owned()]
    }

    fn asks(vault: &Vault, day: i64) -> bool {
        ask(&vault.0, ID, day, &told("I play chess"), || true).unwrap()
    }

    #[test]
    fn a_new_vault_gets_one_hello_and_never_a_second() {
        let vault = Vault::new();
        greet(&vault.0, Some(DAY)).unwrap();
        assert_eq!(open(&vault.0).unwrap().unwrap()["hello"], true);
        assert!(pass(&vault.0).unwrap());
        for day in [DAY, DAY + 1, DAY + 400] {
            greet(&vault.0, Some(day)).unwrap();
            assert_eq!(open(&vault.0).unwrap(), None);
        }
        assert!(!pass(&vault.0).unwrap(), "nothing is asked");
    }

    #[test]
    fn a_vault_with_a_word_in_it_gets_no_hello() {
        for held in ["journals/a.jsonl", "threads/a.md", "me/about.md"] {
            let vault = Vault::new();
            let file = vault.0.join(held);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, "x").unwrap();
            greet(&vault.0, Some(DAY)).unwrap();
            assert_eq!(open(&vault.0).unwrap(), None, "{held}");
        }
    }

    #[test]
    fn a_day_has_one_question_at_most_and_the_hello_is_one() {
        let vault = Vault::new();
        greet(&vault.0, Some(DAY)).unwrap();
        assert!(!asks(&vault, DAY), "the hello was today");
        assert!(asks(&vault, DAY + 1));
        assert!(!asks(&vault, DAY + 1));
        pass(&vault.0).unwrap();
        assert!(!asks(&vault, DAY + 1), "answered, and still one a day");
        assert!(!asks(&vault, DAY), "the clock was set back");
        assert!(asks(&vault, DAY + 2));
    }

    #[test]
    fn a_question_waits_for_no_task_and_leaves_with_its_conversation() {
        let vault = Vault::new();
        let busy = ask(&vault.0, ID, DAY, &told("I play chess"), || false);
        assert!(!busy.unwrap(), "a task runs");
        assert!(asks(&vault, DAY), "and that one was not spent");
        erase(&vault.0, "thr_0000000000000000000000000b").unwrap();
        assert!(open(&vault.0).unwrap().is_some());
        erase(&vault.0, ID).unwrap();
        assert!(
            !std::fs::read_to_string(vault.0.join(FILE))
                .unwrap()
                .contains("chess")
        );
    }

    #[test]
    fn a_damaged_file_keeps_june_from_asking() {
        let vault = Vault::new();
        std::fs::write(vault.0.join(FILE), "{").unwrap();
        assert!(greet(&vault.0, Some(DAY)).is_err());
        assert!(ask(&vault.0, ID, DAY, &told("I play chess"), || true).is_err());
    }

    #[test]
    fn a_question_is_tied_to_the_words_they_said() {
        for (said, asks, begin) in [
            (
                "I play chess.",
                "When do you do that most?",
                "I play chess mostly ",
            ),
            (
                "I play chess most evenings",
                "What do you like about it?",
                "I play chess most evenings because ",
            ),
            (
                "I love hiking in the mountains",
                "What do you like about it?",
                "I love hiking in the mountains because ",
            ),
            (
                "My hobby is pottery",
                "What do you like about it?",
                "My hobby is pottery because ",
            ),
            (
                "I'm learning the cello",
                "What made you start?",
                "I'm learning the cello because ",
            ),
        ] {
            let (title, begins) = question(said).expect(said);
            let quoted = said.trim_end_matches('.');
            assert_eq!(title, format!("You said “{quoted}”. {asks}"));
            assert_eq!(begins, begin);
        }
    }

    #[test]
    fn no_question_touches_what_june_never_asks_about() {
        for said in [
            "I play chess with my husband",
            "I play chess at the clinic",
            "I sing in the church choir",
            "I love reading the Quran",
            "I like men",
            "I run for the Greens",
            "I run a business",
            "I like my therapist",
            "I am a fan of the president",
            "I love playing poker for money",
            "I am learning to walk",
            "I cook halal",
            "I bake because I am sad",
            "I don't like football",
            "I hate chess",
            "I am in debt",
            "I collect my benefits",
            "I play",
            "I am in love",
            "I run",
            "My sister plays chess",
            "Do you play chess",
            "",
        ] {
            assert_eq!(question(said), None, "{said}");
        }
    }
}
