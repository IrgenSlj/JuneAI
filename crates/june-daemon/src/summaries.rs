//! The summary June keeps of the older half of a long conversation, one file
//! for each in `summaries/`. It is made from the conversation and goes with it.

use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use june_harness::compaction::Summary;
use serde_json::{Value, json};

use crate::{disk, rights, vault};

pub(crate) const DIR: &str = "summaries";

/// Held across each change in `summaries/`.
static LOCK: Mutex<()> = Mutex::new(());

/// The summary of conversation `id`; none if there is none to read.
pub(crate) fn read(root: &Path, id: &str) -> Option<Summary> {
    let bytes = std::fs::read(root.join(DIR).join(id)).ok()?;
    let held: Value = serde_json::from_slice(&bytes).ok()?;
    Some(Summary {
        text: held["text"].as_str()?.to_owned(),
        covers: usize::try_from(held["covers"].as_u64()?).ok()?,
        mark: held["mark"].as_str()?.to_owned(),
    })
}

/// Keeps `summary` for conversation `id`, unless that was erased meanwhile.
pub(crate) fn write(root: &Path, id: &str, summary: &Summary) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // An erasure takes the journal first, then the summary.
    if !vault::journal_path(root, id).exists() {
        return Ok(());
    }
    let folder = root.join(DIR);
    rights::make_folder(&folder)?;
    let held = json!({
        "text": summary.text,
        "covers": summary.covers,
        "mark": summary.mark,
    });
    disk::replace(&folder.join(id), held.to_string().as_bytes())
}

pub(crate) fn erase(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let folder = root.join(DIR);
    match std::fs::remove_file(folder.join(id)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        gone => {
            gone?;
            disk::sync_dir_now(&folder);
        }
    }
    Ok(())
}
