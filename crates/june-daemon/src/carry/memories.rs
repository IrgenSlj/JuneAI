//! What June knows of the person, in a `.june` file: `me/`, `notes/`,
//! `habits/` and `reminders/`. A note is one file, and stands beside another
//! of its name; the rest are lists, of which each line is there once. A fact
//! of the person that came from a file says so, and June does not use it
//! until they take that mark away or say it again.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use super::changes::{Change, held};
use super::{Folder, MOST, Meets, beside, folder};
use crate::own::{self, me, reminders};

const NOTES: &str = "notes";
const LISTS: [&str; 3] = [me::FOLDER, "habits", reminders::FOLDER];

/// Whether `bytes` at `path` in a file is one of these.
pub(super) fn is_one(path: &str, bytes: &[u8]) -> bool {
    let of = path.split_once('/').map(|(folder, _)| folder);
    let is_list = || of.is_some_and(|of| LISTS.contains(&of)) && str::from_utf8(bytes).is_ok();
    path.ends_with(".md") && (of == Some(NOTES) || is_list())
}

/// The memories in the vault at `root`, by their path there, and what stays
/// out: a file that is no Markdown, or a list that is no plain text.
pub(super) fn of(root: &Path) -> Result<(Folder, Vec<String>), String> {
    let (mut memories, mut left_out) = (Folder::new(), Vec::new());
    for name in LISTS.into_iter().chain([NOTES]) {
        let at = root.join(name);
        if at.symlink_metadata().is_err() {
            continue;
        }
        for (path, bytes) in folder(&at)? {
            let path = format!("{name}/{path}");
            if is_one(&path, &bytes) {
                memories.insert(path, bytes);
            } else {
                left_out.push(path);
            }
        }
    }
    Ok((memories, left_out))
}

/// What `memories` would change in the vault at `root`.
pub(super) fn plan(memories: &Folder, root: &Path) -> io::Result<(Meets, Vec<Change>)> {
    let (mut meets, mut changes) = (Meets::default(), Vec::new());
    let mut known = BTreeSet::new();
    for name in LISTS {
        for (_, bytes) in own::files(root, name)? {
            known.extend(keys(name, &bytes));
        }
    }
    let mut due = Vec::new();
    let mut notes = Names::new();
    names(root, NOTES, &mut notes)?;
    for (path, bytes) in memories {
        let list = path.split('/').next().filter(|name| *name != NOTES);
        let change = match list {
            None => note(path, bytes, root, &notes, &changes, &mut meets)?,
            Some(list) => {
                let before = held(&root.join(path))?;
                known.extend(keys(list, before.as_deref().unwrap_or_default()));
                let added = added(list, bytes, before.is_some(), &known);
                known.extend(keys(list, bytes));
                if list == reminders::FOLDER {
                    due.extend(added.iter().map(|line| (*line).to_owned()));
                }
                put(path, list, before, &added, &mut meets)
            }
        };
        changes.extend(change);
    }
    // One whose time has passed was told where it comes from.
    if let Some(after) = reminders::count_as_told(root, &due)? {
        let path = reminders::RUNG.to_owned();
        let before = held(&root.join(&path))?;
        changes.push(Change {
            path,
            of: None,
            before,
            after,
        });
    }
    Ok((meets, changes))
}

/// Paths in the vault by the same without capitals: a system may hold "A"
/// and "a" as one file or as two.
type Names = BTreeMap<String, Vec<String>>;

/// Adds the paths of all files in the `folder` of the vault at `root`.
fn names(root: &Path, folder: &str, all: &mut Names) -> io::Result<()> {
    let entries = match std::fs::read_dir(root.join(folder)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        entries => entries?,
    };
    for entry in entries {
        let entry = entry?;
        let path = format!("{folder}/{}", entry.file_name().to_string_lossy());
        if entry.file_type()?.is_dir() {
            names(root, &path, all)?;
        } else {
            all.entry(path.to_lowercase()).or_default().push(path);
        }
    }
    Ok(())
}

fn note(
    path: &str,
    bytes: &[u8],
    root: &Path,
    notes: &Names,
    planned: &[Change],
    meets: &mut Meets,
) -> io::Result<Option<Change>> {
    let stem = path.strip_suffix(".md").unwrap_or(path);
    for turn in 1..=MOST {
        let to = format!("{}.md", beside(stem, turn));
        let name = to.to_lowercase();
        let planned = planned.iter().find(|one| one.path.to_lowercase() == name);
        let mut here: Vec<_> = planned.map(|one| one.after.clone()).into_iter().collect();
        for path in notes.get(&name).into_iter().flatten() {
            here.extend(held(&root.join(path))?);
        }
        if here.iter().any(|here| here == bytes) {
            meets.same.push(path.to_owned());
            return Ok(None);
        }
        let kind = match turn {
            _ if !here.is_empty() => continue,
            1 => &mut meets.new,
            _ => &mut meets.differ,
        };
        kind.push(path.to_owned());
        return Ok(Some(Change {
            path: to,
            of: None,
            before: None,
            after: bytes.to_owned(),
        }));
    }
    let many = format!("there are too many notes called {stem}");
    Err(io::Error::other(many))
}

/// The lines of `bytes`, a file of the folder `list`, that are not `known`.
/// One that is not here yet comes with its headings and as it was.
fn added<'a>(list: &str, bytes: &'a [u8], is_here: bool, known: &BTreeSet<String>) -> Vec<&'a str> {
    let text = str::from_utf8(bytes).unwrap_or_default();
    let mut once = BTreeSet::new();
    let mut is_added = |line: &&str| {
        if !is_item(line) {
            return !is_here;
        }
        let key = key(list, line);
        !known.contains(&key) && (once.insert(key) || !is_here)
    };
    let lines = text.split_inclusive('\n');
    lines.filter(|line| is_added(line)).collect()
}

/// Puts the lines `added` after what the list `path` held `before`.
fn put(
    path: &str,
    list: &str,
    before: Option<Vec<u8>>,
    added: &[&str],
    meets: &mut Meets,
) -> Option<Change> {
    let count = added.iter().filter(|line| is_item(line)).count();
    if count == 0 {
        meets.same.push(path.to_owned());
        return None;
    }
    let lines = if count == 1 { "line" } else { "lines" };
    meets.new.push(format!("{path} ({count} {lines})"));
    let mut after = before.clone().unwrap_or_default();
    if !after.is_empty() && !after.ends_with(b"\n") {
        after.push(b'\n');
    }
    for line in added {
        let bare = line.trim_end();
        if list == me::FOLDER && is_item(line) && !bare.ends_with(me::FROM_FILE) {
            after.extend([bare, me::FROM_FILE, "\n"].concat().bytes());
        } else {
            after.extend(line.bytes());
        }
    }
    Some(Change {
        path: path.to_owned(),
        of: None,
        before,
        after,
    })
}

/// Whether `line` says something: not a heading, and not empty.
fn is_item(line: &str) -> bool {
    !line.trim().is_empty() && !line.starts_with('#')
}

fn keys(list: &str, bytes: &[u8]) -> BTreeSet<String> {
    let text = String::from_utf8_lossy(bytes);
    let items = text.lines().filter(|line| is_item(line));
    items.map(|line| key(list, line)).collect()
}

/// What makes `line` the same as another in the folder `list`: a reminder is
/// one whether ticked or not, and a fact with its mark or without.
fn key(list: &str, line: &str) -> String {
    let line = line.trim();
    let line = line.strip_suffix(me::FROM_FILE).unwrap_or(line);
    let ticks = ["- [ ] ", "- [x] ", "- [X] "];
    let bare = ticks.iter().find_map(|tick| line.strip_prefix(tick));
    format!("{list} {}", bare.unwrap_or(line))
}
