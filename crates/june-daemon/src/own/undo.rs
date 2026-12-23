//! Taking back what June saved, at the person's press: one line of a file, or
//! a note's whole file, and only while it reads as June wrote it. A result
//! carries what its undo needs, in `details.undo`: `{file, line}` for a line,
//! `{file, sha256}` for a note.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use june_core::sha256_hex;
use serde_json::{Value, json};

use super::{habits, notes, reminders};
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
    let unfit = || io::Error::new(io::ErrorKind::InvalidInput, "this is nothing June saved");
    let path = undo["file"].as_str().and_then(|file| place(root, file));
    let path = path.ok_or_else(unfit)?;
    // First this one, as a reminder's own changes take them.
    let _reminders = reminders::LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let _files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    // Through a link to the file itself, which the person may keep elsewhere.
    let path = match path.canonicalize() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        path => path?,
    };
    // A file closed to writing stays as it is.
    drop(std::fs::OpenOptions::new().write(true).open(&path)?);
    // As bytes: their own lines may be in an older encoding.
    let text = std::fs::read(&path)?;
    if let Some(sum) = undo["sha256"].as_str() {
        // June writes UTF-8, so a note in another encoding is changed.
        if std::str::from_utf8(&text).map(sha256_hex).as_deref() != Ok(sum) {
            return Ok(false);
        }
        std::fs::remove_file(&path)?;
        vault::sync_dir_now(path.parent().unwrap_or(root));
        return Ok(true);
    }
    let line = undo["line"].as_str().ok_or_else(unfit)?;
    let mut end = text.len();
    // The last such line is the one that June added last.
    for of in text.split_inclusive(|byte| *byte == b'\n').rev() {
        let start = end - of.len();
        let end_of = of.iter().rposition(|byte| !b"\r\n".contains(byte));
        if of[..end_of.map_or(0, |last| last + 1)] == *line.as_bytes() {
            vault::replace(&path, &[&text[..start], &text[end..]].concat())?;
            return Ok(true);
        }
        end = start;
    }
    Ok(false)
}

/// Where `file` is, if it is one that June saves in.
fn place(root: &Path, file: &str) -> Option<PathBuf> {
    let (folder, name) = file.split_once('/')?;
    let is_junes = [habits::FOLDER, notes::FOLDER, reminders::FOLDER].contains(&folder);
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
