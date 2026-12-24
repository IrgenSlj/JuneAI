//! What June changes in a file that it saved in, and taking that back at the
//! person's press: one line of a file, or a note's whole file, and only while
//! it reads as June left it. After each write June's code reads the file again.
//!
//! A result carries what its undo needs, in `details.undo`:
//!
//! - added: `{file, line}`, or `{file, sha256}` for a note;
//! - changed: the same of how it reads now, and `was`, how it read before;
//! - taken out: `was` alone.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use june_core::sha256_hex;
use june_runtime::rights;
use serde_json::{Value, json};

use super::{habits, me, notes, put_line, reminders};
use crate::vault;

/// Held while a file of June's changes, so none loses a line to another.
pub(super) static FILES: Mutex<()> = Mutex::new(());

/// What takes `line` out of `file` again.
pub(super) fn of_line(file: &str, line: &str) -> Value {
    json!({ "file": file, "line": line })
}

/// What takes the note `file` away again, which holds `text`.
pub(super) fn of_note(file: &str, text: &str) -> Value {
    json!({ "file": file, "sha256": sha256_hex(text) })
}

/// Takes back what `undo` tells. False when it is gone or reads otherwise by
/// now, and then nothing changes.
pub(crate) fn take_back(root: &Path, undo: &Value) -> io::Result<bool> {
    // First this one, as a reminder's own changes take them.
    let _reminders = reminders::LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let (now, was) = (undo, &undo["was"]);
    let text = |of: &Value, key: &str| of[key].as_str().map(str::to_owned);
    let file = |of: &Value| {
        let file = of["file"]
            .as_str()
            .filter(|file| place(root, file).is_some());
        file.map(str::to_owned).ok_or_else(unfit)
    };
    if let Some(sum) = text(now, "sha256") {
        let file = file(now)?;
        let Some((_, bytes)) = read(root, &file)? else {
            return Ok(false);
        };
        // June writes UTF-8, so a note in another encoding is changed.
        return match String::from_utf8(bytes) {
            Ok(held) if sha256_hex(&held) == sum => {
                let was = text(was, "text");
                Ok(change_note(root, &file, &held, was.as_deref())?.is_some())
            }
            _ => Ok(false),
        };
    }
    if let Some(line) = text(now, "line") {
        let to = match text(was, "line") {
            Some(before) => Some((file(was)?, before)),
            None => None,
        };
        let to = to.as_ref().map(|(file, line)| (&file[..], "", &line[..]));
        return Ok(change_line(root, &file(now)?, &line, to)?.is_some());
    }
    match (text(was, "line"), text(was, "text")) {
        (Some(line), _) => put_back(root, &file(was)?, &line, was),
        (_, Some(note)) => put_note_back(root, &file(was)?, &note),
        _ => Err(unfit()),
    }
}

fn unfit() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "this is nothing June saved")
}

/// Puts the line `to` (its file, that file's head and the line) where `line`
/// is in `file`, or takes `line` out. Returns the undo of that, or none when
/// no such line is there, and then nothing changes.
pub(super) fn change_line(
    root: &Path,
    file: &str,
    line: &str,
    to: Option<(&str, &str, &str)>,
) -> io::Result<Option<Value>> {
    let _files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((path, text)) = read(root, file)? else {
        return Ok(None);
    };
    // The last such line is the one that June added last.
    let Some((start, end)) = lines(&text).rfind(|at| bare(&text, *at) == line.as_bytes()) else {
        return Ok(None);
    };
    let was = json!({ "file": file, "line": line });
    let (before, after) = (&text[..start], &text[end..]);
    let Some((new_file, head, new)) = to else {
        write(&path, &[before, after].concat())?;
        let above = lines(before).next_back().map(|at| bare(before, at));
        let above = above.map(|line| String::from_utf8_lossy(line).into_owned());
        let left = count(&text, line) - 1;
        let was = json!({ "file": file, "line": line, "after": above, "left": left });
        return Ok(Some(json!({ "was": was })));
    };
    if new_file == file {
        let ending = &text[start + line.len()..end];
        write(&path, &[before, new.as_bytes(), ending, after].concat())?;
    } else {
        // Two lines for a moment are better than none.
        put_line(root, new_file, head, new)?;
        write(&path, &[before, after].concat())?;
    }
    Ok(Some(json!({ "file": new_file, "line": new, "was": was })))
}

/// Has the note `file`, which holds `text`, hold `to`, or takes it away.
/// Returns the undo of that, or none when it reads otherwise by now.
pub(super) fn change_note(
    root: &Path,
    file: &str,
    text: &str,
    to: Option<&str>,
) -> io::Result<Option<Value>> {
    let _files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((path, _)) = read(root, file)?.filter(|(_, held)| held == text.as_bytes()) else {
        return Ok(None);
    };
    let Some(to) = to else {
        std::fs::remove_file(&path)?;
        vault::sync_dir_now(path.parent().unwrap_or(root));
        return Ok(Some(json!({ "was": { "file": file, "text": text } })));
    };
    write(&path, to.as_bytes())?;
    let mut undo = of_note(file, to);
    undo["was"] = json!({ "text": text });
    Ok(Some(undo))
}

/// Puts the `line` that June took out of `file` back after the line above it,
/// or at the end when that is gone. Only once: not when there are more such
/// lines than June `left`.
fn put_back(root: &Path, file: &str, line: &str, was: &Value) -> io::Result<bool> {
    let _files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((path, text)) = read(root, file)? else {
        return Ok(false);
    };
    if was["left"].as_u64() != Some(count(&text, line) as u64) {
        return Ok(false);
    }
    let above = was["after"].as_str();
    let at = match above {
        None => Some(0),
        Some(above) => lines(&text)
            .rfind(|at| bare(&text, *at) == above.as_bytes())
            .map(|(_, end)| end),
    };
    // A last line without its end would run into this one.
    let Some(at) = at.filter(|at| *at == 0 || text[at - 1] == b'\n') else {
        put_line(root, file, "", line)?;
        return Ok(true);
    };
    let ending: &[u8] = if text[..at].ends_with(b"\r\n") {
        b"\r\n"
    } else {
        b"\n"
    };
    write(
        &path,
        &[&text[..at], line.as_bytes(), ending, &text[at..]].concat(),
    )?;
    Ok(true)
}

/// Makes the note `file` again that June took away, unless there is one.
fn put_note_back(root: &Path, file: &str, text: &str) -> io::Result<bool> {
    let _files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    let path = place(root, file).ok_or_else(unfit)?;
    if path.symlink_metadata().is_ok() {
        return Ok(false);
    }
    rights::make_folder(path.parent().unwrap_or(root))?;
    write(&path, text.as_bytes())?;
    Ok(true)
}

/// The bytes of `file`, since their own lines may be in an older encoding, and
/// where it is: through a link to the file itself, which the person may keep
/// elsewhere. None when there is no such file.
fn read(root: &Path, file: &str) -> io::Result<Option<(PathBuf, Vec<u8>)>> {
    let path = place(root, file).ok_or_else(unfit)?;
    let path = match path.canonicalize() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        path => path?,
    };
    // A file closed to writing stays as it is.
    drop(std::fs::OpenOptions::new().write(true).open(&path)?);
    let text = std::fs::read(&path)?;
    Ok(Some((path, text)))
}

/// Writes `text` as the file at `path`, and looks whether it holds that.
fn write(path: &Path, text: &[u8]) -> io::Result<()> {
    vault::replace(path, text)?;
    is_held(std::fs::read(path)? == text)
}

/// An error unless what June wrote was read back.
pub(super) fn is_held(held: bool) -> io::Result<()> {
    let other = || io::Error::other("the file does not hold what June wrote; look at it");
    held.then_some(()).ok_or_else(other)
}

/// Where each line of `text` starts and ends, its line end with it.
fn lines(text: &[u8]) -> std::vec::IntoIter<(usize, usize)> {
    let mut start = 0;
    let lines = text.split_inclusive(|byte| *byte == b'\n').map(|line| {
        let end = start + line.len();
        (std::mem::replace(&mut start, end), end)
    });
    lines.collect::<Vec<_>>().into_iter()
}

/// The line `at` this place of `text`, without its line end.
fn bare(text: &[u8], (start, end): (usize, usize)) -> &[u8] {
    let line = &text[start..end];
    let last = line.iter().rposition(|byte| !b"\r\n".contains(byte));
    &line[..last.map_or(0, |last| last + 1)]
}

fn count(text: &[u8], line: &str) -> usize {
    lines(text)
        .filter(|at| bare(text, *at) == line.as_bytes())
        .count()
}

/// Where `file` is, if it is one that June saves in.
fn place(root: &Path, file: &str) -> Option<PathBuf> {
    let (folder, name) = file.split_once('/')?;
    let is_junes = [habits::FOLDER, me::FOLDER, notes::FOLDER, reminders::FOLDER].contains(&folder);
    let is_plain = !name.starts_with('.') && !name.contains(['/', '\\', ':']);
    (is_junes && is_plain && name.ends_with(".md")).then(|| root.join(folder).join(name))
}

#[cfg(test)]
mod tests {
    use super::super::tests::Vault;
    use super::*;

    const LINE: &str = "- 2026-12-23 walk: 30 minutes";

    fn holding(text: &str) -> (Vault, PathBuf) {
        let vault = Vault::new();
        let file = vault.0.join("habits/2026.md");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, text).unwrap();
        (vault, file)
    }

    #[test]
    fn one_press_takes_one_line_and_every_other_byte_stays() {
        let mine = "# Habits\r\n\r\nmy own words, no line end";
        for (before, after) in [
            (format!("{LINE}\n{LINE}\nx\n"), format!("{LINE}\nx\n")),
            (
                format!("{LINE} \n{LINE}\r\n{mine}"),
                format!("{LINE} \n{mine}"),
            ),
            (format!("{mine}\n{LINE}"), format!("{mine}\n")),
        ] {
            let (vault, file) = holding(&before);
            let undo = of_line("habits/2026.md", LINE);
            assert!(take_back(&vault.0, &undo).unwrap());
            assert_eq!(std::fs::read_to_string(&file).unwrap(), after);
            let left = std::fs::read_dir(file.parent().unwrap()).unwrap().count();
            assert_eq!(left, 1, "no other file is left behind");
        }
    }

    #[test]
    fn a_file_in_an_older_encoding_keeps_its_bytes() {
        let (vault, file) = holding("");
        let theirs = b"caf\xe9\n- 2026-12-22 meal: caf\xe9\n";
        std::fs::write(&file, [&theirs[..], LINE.as_bytes(), b"\n"].concat()).unwrap();
        assert!(take_back(&vault.0, &of_line("habits/2026.md", LINE)).unwrap());
        assert_eq!(std::fs::read(&file).unwrap(), theirs);
    }

    #[test]
    fn what_the_person_changed_stays() {
        let (vault, file) = holding("- 2026-12-23 walk: 45 minutes\n");
        let undo = of_line("habits/2026.md", LINE);
        assert!(!take_back(&vault.0, &undo).unwrap());
        assert!(!take_back(&vault.0, &of_line("habits/2025.md", LINE)).unwrap());
        let text = std::fs::read_to_string(file).unwrap();
        assert_eq!(text, "- 2026-12-23 walk: 45 minutes\n");

        let note = vault.0.join("notes/a.md");
        std::fs::create_dir_all(note.parent().unwrap()).unwrap();
        std::fs::write(&note, "# A\n\nmine now\n").unwrap();
        assert!(!take_back(&vault.0, &of_note("notes/a.md", "# A\n\nJune's\n")).unwrap());
        assert!(note.exists());
        assert!(take_back(&vault.0, &of_note("notes/a.md", "# A\n\nmine now\n")).unwrap());
        assert!(!note.exists());
    }

    #[test]
    fn nothing_but_what_june_saves_in_can_be_named() {
        let (vault, _) = holding("");
        let core = vault.0.join("core.md");
        std::fs::write(&core, format!("{LINE}\n")).unwrap();
        for file in [
            "core.md",
            "notes/../core.md",
            "notes/..\\core.md",
            "habits/a/b.md",
            "habits/.a.md",
            "habits/2026.json",
            "skills/core.md",
        ] {
            let error = take_back(&vault.0, &of_line(file, LINE)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{file}");
        }
        let neither = json!({"file": "habits/2026.md"});
        assert!(take_back(&vault.0, &neither).is_err());
        assert_eq!(std::fs::read_to_string(core).unwrap(), format!("{LINE}\n"));
    }
}
