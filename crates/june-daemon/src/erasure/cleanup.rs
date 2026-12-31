//! Erasure cleanup. Salts go first, so receipts unbind at once; then
//! journals, news and Markdown; then one content-free tombstone; then the job is marked
//! complete. Every step can repeat, so recovery on open reruns an interrupted
//! job from the start.

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};

use june_core::parse_thread;

use crate::disk;
use crate::fence::{FILE, Fence};
use crate::own::me;
use crate::{news, receipts, summaries, unheard, vault};

/// Folders with a file for each conversation. Atomic writes leave their
/// temporary copies beside the target.
const CONTENT: [&str; 7] = [
    "threads",
    "journals",
    "salts",
    news::DIR,
    me::HEARD,
    summaries::DIR,
    unheard::DIR,
];

/// Runs when this daemon takes the vault lock, before it serves the vault.
/// No write is in flight then, so every temporary copy is abandoned. Errors
/// are logged and the vault still opens: the fence keeps erased conversations
/// closed until a later open finishes the job.
pub(crate) async fn recover(root: &Path) {
    let swept = root.to_path_buf();
    let swept = tokio::task::spawn_blocking(move || sweep(&swept)).await;
    if let Err(error) = swept.map_err(io::Error::other).and_then(|swept| swept) {
        crate::note!("june: could not remove abandoned temporary files: {error}");
    }
    let fence = match Fence::read(root).await {
        Ok(fence) => fence,
        Err(error) => {
            crate::note!(
                "june: {FILE} could not be read ({error}). June opens and sends no conversation \
                 until it is restored from a backup or repaired."
            );
            return;
        }
    };
    for (job, conversations) in fence.pending() {
        erase(root, job, conversations).await;
    }
}

/// Remove every file of `conversations`, record the tombstone and complete
/// `job`, which is whether it returns true. The first error is logged and
/// leaves the job pending for the next open.
pub(crate) async fn erase(root: &Path, job: &str, conversations: &BTreeSet<String>) -> bool {
    let result = run(root, job, conversations).await;
    if let Err(error) = &result {
        crate::note!("june: an erasure is still pending and will resume on the next open: {error}");
    }
    result.is_ok()
}

async fn run(root: &Path, job: &str, conversations: &BTreeSet<String>) -> io::Result<()> {
    let (owned_root, owned) = (root.to_path_buf(), conversations.clone());
    tokio::task::spawn_blocking(move || remove(&owned_root, &owned))
        .await
        .map_err(io::Error::other)??;
    receipts::tombstone(root, conversations).await?;
    Fence::finish(root, job).await
}

fn remove(root: &Path, conversations: &BTreeSet<String>) -> io::Result<()> {
    let salts = root.join("salts");
    for id in conversations {
        remove_file(&salts.join(id))?;
    }
    disk::sync_dir_now(&salts);
    for id in conversations {
        remove_file(&vault::journal_path(root, id))?;
    }
    disk::sync_dir_now(&root.join("journals"));
    let news = root.join(news::DIR);
    for id in conversations {
        remove_file(&news.join(id))?;
        me::erase(root, id)?;
        summaries::erase(root, id)?;
        unheard::erase(root, id)?;
    }
    disk::sync_dir_now(&news);

    // Front matter owns the id, so every record is read.
    let mut touched = BTreeSet::new();
    for path in vault::thread_files(root) {
        if read_id(&path).is_some_and(|id| conversations.contains(&id)) {
            remove_file(&path)?;
            touched.insert(path.parent().map(Path::to_path_buf));
        }
    }
    for dir in touched.into_iter().flatten() {
        disk::sync_dir_now(&dir);
    }
    // A record that cannot be read may belong to the job, so the job stays
    // pending until every record reads as another conversation.
    for path in vault::checked_thread_files(root)? {
        if read_id(&path).is_none_or(|id| conversations.contains(&id)) {
            let message = format!(
                "{} cannot be read as a conversation; repair or remove it",
                vault::relative_path(root, &path)
            );
            return Err(io::Error::new(io::ErrorKind::InvalidData, message));
        }
    }
    Ok(())
}

fn read_id(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    parse_thread(&text).ok().map(|thread| thread.id)
}

/// Removes a file or a link, never what a link points to.
fn remove_file(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn sweep(root: &Path) -> io::Result<()> {
    let mut pending: Vec<PathBuf> = CONTENT.iter().map(|dir| root.join(dir)).collect();
    while let Some(dir) = pending.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() && is_temporary(&entry.file_name()) {
                remove_file(&entry.path())?;
            }
        }
    }
    Ok(())
}

/// The name `disk::write_bytes` gives a copy before renaming it.
fn is_temporary(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix(".june-"))
        .and_then(|name| name.strip_suffix(".tmp"))
        .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_copies_named_by_an_atomic_write_are_temporary() {
        let name = |name: &str| is_temporary(std::ffi::OsStr::new(name));
        assert!(name(".june-0123456789abcdef0123456789abcdef.tmp"));
        assert!(!name(".june-0123456789abcdef.tmp"));
        assert!(!name(".june-0123456789abcdef0123456789abcdeg.tmp"));
        assert!(!name("june-0123456789abcdef0123456789abcdef.tmp"));
        assert!(!name(".june-0123456789abcdef0123456789abcdef.md"));
    }
}
