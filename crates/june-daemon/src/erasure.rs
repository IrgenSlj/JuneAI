//! Scope of conversation erasure. Branches copy turns, so the preview
//! follows every parent link below the selected conversation.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};

use june_core::{is_thread_id, parse_thread};

use crate::{owner, vault, web::HttpError};

mod cleanup;
mod fence;
pub(crate) use cleanup::{erase, recover};
pub(crate) use fence::Fence;

pub(crate) async fn preview(root: PathBuf, id: String) -> Result<BTreeSet<String>, HttpError> {
    tokio::task::spawn_blocking(move || affected(&root, &id))
        .await
        .map_err(HttpError::internal)?
        .map_err(|error| {
            let message = if error.kind() == io::ErrorKind::InvalidData {
                "Repair unreadable or ambiguous thread records before erasing a conversation."
            } else {
                "June could not check all conversation files."
            };
            HttpError::new(409, message)
        })?
        .ok_or_else(|| HttpError::new(404, "no such conversation"))
}

fn affected(root: &Path, id: &str) -> io::Result<Option<BTreeSet<String>>> {
    let mut known = BTreeSet::new();
    let mut children = BTreeMap::<String, Vec<String>>::new();
    for path in vault::checked_thread_files(root)? {
        let thread = parse_thread(&std::fs::read_to_string(path)?)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if !is_thread_id(&thread.id) || !known.insert(thread.id.clone()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid or repeated id",
            ));
        }
        if let Some(link) = thread.parent {
            let parent = link
                .split_once('#')
                .map_or(link.as_str(), |(parent, _)| parent);
            if !is_thread_id(parent) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid parent id",
                ));
            }
            children
                .entry(parent.to_owned())
                .or_default()
                .push(thread.id);
        }
    }
    if !known.contains(id) && !children.contains_key(id) && !has_journal(root, id)? {
        return Ok(None);
    }
    let mut pending = vec![id.to_owned()];
    let mut affected = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if let Some(branches) = children.get(&id) {
            pending.extend(branches.iter().cloned());
        }
        if !affected.insert(id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cyclic branches",
            ));
        }
    }
    Ok(Some(affected))
}

fn has_journal(root: &Path, id: &str) -> io::Result<bool> {
    match std::fs::symlink_metadata(owner::journal_path(root, id)) {
        Ok(metadata) if metadata.is_file() => Ok(true),
        Ok(_) => Err(io::Error::other("journal must be a regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}
