//! Conversations in a `.june` file: a page in `threads/` and a journal in
//! `journals/`, or one of them. By its id, the same one is left alone and a
//! longer one replaces its own beginning. One that parted ways comes in
//! under another id, made from the place where it parted, so a second import
//! finds it. What was erased here stays erased, with all that grew from it.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use june_core::{
    IdKind, Role, Thread, format_id, id_time, is_thread_id, parse_thread, serialize_thread,
    thread_path,
};
use june_runtime::record;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::changes::{Change, held};
use super::{Folder, is_plain, private};
use crate::fence::Fence;
use crate::vault;

/// How the title of one ends that parted ways from the one here.
const FROM_FILE: &str = " (from file)";

pub(super) type Talks = BTreeMap<String, Talk>;

/// One conversation, by its files.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Talk {
    page: Option<Page>,
    journal: Option<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Page {
    path: String,
    bytes: Vec<u8>,
    thread: Thread,
}

/// Whether a file at `path` belongs to a conversation.
pub(super) fn is_one(path: &str) -> bool {
    path.starts_with("threads/") && path.ends_with(".md") || journal_of(path).is_some()
}

fn journal_of(path: &str) -> Option<&str> {
    let id = path.strip_prefix("journals/")?.strip_suffix(".jsonl")?;
    is_thread_id(id).then_some(id)
}

fn journal_at(id: &str) -> String {
    format!("journals/{id}.jsonl")
}

/// Puts the file at `path` with its conversation, or says that June could
/// not read it there.
pub(super) fn add(talks: &mut Talks, path: String, bytes: Vec<u8>) -> bool {
    if let Some(id) = journal_of(&path) {
        let lines = bytes.strip_suffix(b"\n");
        let reads = lines.is_some_and(|lines| {
            let mut lines = lines.split(|byte| *byte == b'\n');
            lines.all(|line| record::decode(line).is_ok())
        });
        if reads {
            talks.entry(id.to_owned()).or_default().journal = Some(bytes);
        }
        return reads;
    }
    let Some(thread) = str::from_utf8(&bytes)
        .ok()
        .and_then(|text| parse_thread(text).ok())
    else {
        return false;
    };
    // June finds a page by the end of its name.
    let id = thread.id.clone();
    if !is_thread_id(&id) || !path.to_lowercase().ends_with(&vault::tail_suffix(&id)) {
        return false;
    }
    let page = &mut talks.entry(id).or_default().page;
    let is_first = page.is_none();
    page.get_or_insert(Page {
        path,
        bytes,
        thread,
    });
    is_first
}

/// Every conversation in the vault at `root` that is not erased, and the
/// files that June cannot read as one.
fn all(root: &Path, fence: &Fence) -> io::Result<(Talks, Vec<String>)> {
    let (mut talks, mut left_out) = (Talks::new(), Vec::new());
    let mut put = |path: String, bytes: Vec<u8>| {
        if !add(&mut talks, path.clone(), bytes) {
            left_out.push(path);
        }
    };
    for path in vault::checked_thread_files(root)? {
        put(vault::relative_path(root, &path), std::fs::read(&path)?);
    }
    let journals = match std::fs::read_dir(root.join("journals")) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        journals => Some(journals?),
    };
    for entry in journals.into_iter().flatten() {
        let path = vault::relative_path(root, &entry?.path());
        if journal_of(&path).is_none() {
            continue;
        }
        let mut bytes = std::fs::read(root.join(&path))?;
        // June may be writing its last lines.
        let whole = bytes.iter().rposition(|byte| *byte == b'\n');
        bytes.truncate(whole.map_or(0, |end| end + 1));
        if !bytes.is_empty() {
            put(path, bytes);
        }
    }
    talks.retain(|id, _| !fence.contains(id));
    Ok((talks, left_out))
}

/// The conversations in the vault at `root`, by their files, how many they
/// are, and what stays out: a file that does not read, and a conversation
/// that holds a key or whose folder has a name not every computer can hold.
pub(super) fn of(root: &Path) -> Result<(Folder, usize, Vec<String>), String> {
    let unread = |error: io::Error| format!("June cannot read the conversations: {error}");
    let fence = Fence::load(root).map_err(unread)?;
    let (talks, mut left_out) = all(root, &fence).map_err(unread)?;
    let (mut files, mut count) = (Folder::new(), 0);
    for (id, talk) in talks {
        let mut own: Vec<(String, Vec<u8>)> = Vec::new();
        own.extend(talk.page.map(|page| (page.path, page.bytes)));
        own.extend(talk.journal.map(|journal| (journal_at(&id), journal)));
        let holds = own.iter().find_map(|(path, bytes)| {
            if !path.split('/').all(is_plain) {
                return Some(path.clone());
            }
            let (_, what) = private::found(&String::from_utf8_lossy(bytes), None)?;
            Some(format!("{path}, which holds {what}"))
        });
        if let Some(why) = holds {
            left_out.push(why);
            continue;
        }
        files.extend(own);
        count += 1;
    }
    Ok((files, count, left_out))
}

/// Keeps of each conversation its title and its days.
pub(super) fn compact(talks: &mut Talks) {
    for talk in talks.values_mut() {
        talk.journal = None;
        if let Some(page) = &mut talk.page {
            page.thread.turns.clear();
            page.thread.projected = None;
            page.bytes = serialize_thread(&page.thread).into_bytes();
        }
    }
    talks.retain(|_, talk| talk.page.is_some());
}

/// What becomes of each conversation in a file, by its id there.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Told {
    pub(super) new: Vec<String>,
    /// These go on where the one here ends.
    pub(super) longer: Vec<String>,
    /// These went another way than the one here, and come in beside it.
    pub(super) parted: Vec<String>,
    pub(super) same: Vec<String>,
    /// Erased here, or grown from one that was: left out.
    pub(super) erased: Vec<String>,
}

impl Told {
    /// How many arrive or go on.
    pub(super) fn count(&self) -> usize {
        self.new.len() + self.longer.len() + self.parted.len()
    }

    pub(super) fn told(&self) -> Value {
        json!({
            "new": self.new,
            "longer": self.longer,
            "parted": self.parted,
            "same": self.same,
            "erased": self.erased,
        })
    }
}

enum Meeting {
    /// Nothing in the file that is not here.
    Same,
    Longer,
    /// The number of the first part that differs, and that part in the file.
    Parted(usize, Vec<u8>),
}

fn compare<T: PartialEq>(here: &[T], file: &[T], part: impl Fn(&T) -> Vec<u8>) -> Meeting {
    let both = here.iter().zip(file).take_while(|(a, b)| a == b).count();
    match file.get(both) {
        None => Meeting::Same,
        Some(_) if both == here.len() => Meeting::Longer,
        Some(next) => Meeting::Parted(both, part(next)),
    }
}

impl Talk {
    /// Where a page came from that parted ways from another.
    fn origin(&self) -> Option<&str> {
        let origin = self.page.as_ref()?.thread.source_id.as_deref();
        origin.filter(|id| is_thread_id(id))
    }

    fn parent(&self) -> Option<&str> {
        let link = self.page.as_ref()?.thread.parent.as_deref()?;
        Some(link.split_once('#').map_or(link, |(parent, _)| parent))
    }

    /// What was said, as its page tells it.
    fn turns(&self) -> Vec<(&str, Role, &str)> {
        let turns = self.page.iter().flat_map(|page| &page.thread.turns);
        turns
            .map(|turn| (&turn.id[..], turn.role, &turn.text[..]))
            .collect()
    }

    /// How `file`, the same conversation in a file, meets this one. A page
    /// that the person changed here is no beginning of the file's.
    fn meets(&self, file: &Self) -> Meeting {
        let turns = compare(&self.turns(), &file.turns(), |(id, _, text)| {
            format!("{id} {text}").into_bytes()
        });
        match (&self.journal, &file.journal) {
            (Some(here), Some(file)) => match compare(&lines(here), &lines(file), |l| l.to_vec()) {
                Meeting::Longer if matches!(turns, Meeting::Parted(..)) => turns,
                met => met,
            },
            // The page alone is less than the page with its journal.
            (None, Some(_)) if self.turns().len() == file.turns().len() => match turns {
                Meeting::Same => Meeting::Longer,
                met => met,
            },
            // A page cannot go on where a journal ends.
            (Some(_), None) if matches!(turns, Meeting::Longer) => {
                Meeting::Parted(self.turns().len(), Vec::new())
            }
            _ => turns,
        }
    }
}

fn lines(journal: &[u8]) -> Vec<&[u8]> {
    journal.split_inclusive(|byte| *byte == b'\n').collect()
}

/// The id of the conversation `id` where it went another way at `part`.
fn parted_id(id: &str, at: usize, part: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(format!("{id} {at} "));
    digest.update(part);
    let digest = digest.finalize();
    let random = digest[..10]
        .iter()
        .fold(0_u128, |all, byte| all << 8 | u128::from(*byte));
    format_id(IdKind::Thread, id_time(id).unwrap_or_default(), random)
}

/// What the conversations of a file would change in the vault at `root`.
pub(super) fn plan(file: &Talks, root: &Path) -> io::Result<(Told, Vec<Change>)> {
    let fence = Fence::load(root)?;
    let (here, _) = all(root, &fence)?;
    let (mut now, mut told) = (here.clone(), Told::default());
    // Which one here each of the file is, and those that change.
    let (mut goes, mut touched) = (BTreeMap::new(), BTreeSet::new());
    // One that parted from another after that one.
    let mut order: Vec<_> = file.iter().collect();
    order.sort_by_key(|(_, talk)| talk.origin().is_some());
    for (id, talk) in order {
        if !here.contains_key(id) && is_erased(id, file, &here, &fence) {
            told.erased.push(id.clone());
            continue;
        }
        // One that parted from the one here may be what that one was there.
        let origin = talk.origin().filter(|_| !now.contains_key(id));
        let beside = origin.filter(|origin| {
            let met = now.get(*origin).map(|here| here.meets(talk));
            matches!(met, Some(Meeting::Same | Meeting::Longer))
        });
        let mut to = beside.unwrap_or(id).to_owned();
        let mut met = now.get(&to).map(|here| here.meets(talk));
        let mut has_parted = false;
        while let Some(Meeting::Parted(at, part)) = &met {
            to = parted_id(&to, *at, part);
            has_parted = true;
            met = now.get(&to).map(|here| here.meets(talk));
        }
        if fence.contains(&to) {
            told.erased.push(id.clone());
            continue;
        }
        let kind = match met {
            Some(Meeting::Longer) => &mut told.longer,
            Some(_) => &mut told.same,
            None if has_parted => &mut told.parted,
            None => &mut told.new,
        };
        kind.push(id.clone());
        goes.insert(id.clone(), to.clone());
        if matches!(met, None | Some(Meeting::Longer)) {
            let arrives = moved(talk, id, &to, now.get(&to));
            now.insert(to.clone(), arrives);
            touched.insert(to);
        }
    }
    let changes = touched
        .iter()
        .map(|id| changes(id, &mut now, &here, &goes, root));
    let changes: io::Result<Vec<_>> = changes.collect();
    Ok((told, changes?.into_iter().flatten().collect()))
}

/// Whether the conversation `id` of a file, or one it grew from, is erased.
fn is_erased(id: &str, file: &Talks, here: &Talks, fence: &Fence) -> bool {
    let (mut open, mut seen) = (vec![id], BTreeSet::new());
    while let Some(id) = open.pop() {
        if fence.contains(id) {
            return true;
        }
        if here.contains_key(id) || !seen.insert(id) {
            continue;
        }
        if let Some(talk) = file.get(id) {
            open.extend(talk.parent().into_iter().chain(talk.origin()));
        }
    }
    false
}

/// The conversation `talk`, `id` in its file, as `to` here, where `held` is
/// its beginning.
fn moved(talk: &Talk, id: &str, to: &str, held: Option<&Talk>) -> Talk {
    let mut talk = talk.clone();
    let held = held.and_then(|held| held.page.as_ref());
    if let Some(page) = &mut talk.page {
        if to != id {
            let thread = &mut page.thread;
            thread.id = to.to_owned();
            if let Some(held) = held {
                thread.source_id.clone_from(&held.thread.source_id);
                thread.title.clone_from(&held.thread.title);
            } else {
                thread.source_id = Some(id.to_owned());
                if !thread.title.ends_with(FROM_FILE) {
                    thread.title.push_str(FROM_FILE);
                }
            }
            page.path = thread_path(thread);
            page.bytes = serialize_thread(thread).into_bytes();
        }
        // It stays in its place, so that no id has two pages.
        if let Some(held) = held {
            page.path.clone_from(&held.path);
        }
    }
    talk
}

/// The files of the conversation `id` that differ from `here`, each branch
/// tied to where its parent `goes`.
fn changes(
    id: &str,
    now: &mut Talks,
    here: &Talks,
    goes: &BTreeMap<String, String>,
    root: &Path,
) -> io::Result<Vec<Change>> {
    let mut changes = Vec::new();
    let Some(mut talk) = now.get(id).cloned() else {
        return Ok(changes);
    };
    let before = here.get(id);
    let to = talk.parent().and_then(|parent| goes.get(parent)).cloned();
    if let Some(page) = &mut talk.page {
        let link = page.thread.parent.as_mut();
        if let Some((link, to)) = link.zip(to).filter(|(link, to)| !link.starts_with(&**to)) {
            let turn = link.find('#').map_or("", |at| &link[at..]);
            *link = format!("{to}{turn}");
            page.bytes = serialize_thread(&page.thread).into_bytes();
        }
        let held_page = before.and_then(|talk| talk.page.as_ref());
        if held_page.is_none() {
            page.path = free(&page.path, id, now, root);
        }
        changes.push(Change {
            path: page.path.clone(),
            of: Some(id.to_owned()),
            before: held_page.map(|page| page.bytes.clone()),
            after: page.bytes.clone(),
        });
    }
    if let Some(after) = talk.journal.clone() {
        let path = journal_at(id);
        let before = held(&root.join(&path))?;
        if before.as_ref() != Some(&after) {
            changes.push(Change {
                path,
                of: Some(id.to_owned()),
                before,
                after,
            });
        }
    }
    now.insert(id.to_owned(), talk);
    Ok(changes)
}

/// `path` for the page of conversation `id`, or one beside it where another
/// page has that place.
fn free(path: &str, id: &str, now: &Talks, root: &Path) -> String {
    let (front, tail) = path.split_at(path.len() - vault::tail_suffix(id).len());
    let taken = |path: &str| {
        let mut others = now.iter().filter(|(other, _)| *other != id);
        let is_it = |talk: &Talk| {
            let page = talk.page.as_ref();
            page.is_some_and(|page| page.path.eq_ignore_ascii_case(path))
        };
        others.any(|(_, talk)| is_it(talk)) || root.join(path).symlink_metadata().is_ok()
    };
    let mut to = path.to_owned();
    for turn in 2.. {
        if !taken(&to) {
            break;
        }
        to = format!("{front}-{turn}{tail}");
    }
    to
}
