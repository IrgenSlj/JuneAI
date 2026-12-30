//! Files of a vault that an import changes, all of them or none.

use std::io;
use std::path::Path;

use june_core::hex;
use june_runtime::rights;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{conversations, is_plain, memories};
use crate::disk;
use crate::own;

/// One file of the vault that changes: how it read, if it was there, and how
/// it will.
#[derive(Debug, PartialEq)]
pub(super) struct Change {
    pub(super) path: String,
    /// The conversation it belongs to: all of that changes or none.
    pub(super) of: Option<String>,
    pub(super) before: Option<Vec<u8>>,
    pub(super) after: Vec<u8>,
}

/// The bytes of the file at `path`, if there is one.
pub(super) fn held(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => bytes.map(Some),
    }
}

/// Makes `changes` in the vault at `root`, all or none.
pub(super) fn apply(root: &Path, changes: &[Change]) -> io::Result<()> {
    own::alone(|| {
        for (at, change) in changes.iter().enumerate() {
            if let Err(error) = change.make(root) {
                undo(root, &changes[..at]);
                return Err(error);
            }
        }
        Ok(())
    })
}

/// Takes `changes` back, which were made a moment ago.
pub(super) fn take_back(root: &Path, changes: &[Change]) {
    own::alone(|| undo(root, changes));
}

/// What [`undo_told`] needs to take `changes` back later. What June keeps for
/// herself beside them stays.
pub(super) fn told(changes: &[Change]) -> Value {
    let ours = changes.iter().filter(|change| is_ours(&change.path));
    let told = ours.map(|change| {
        let before = match &change.before {
            None => Value::Null,
            // One that is no text stays as it is.
            Some(before) => str::from_utf8(before).map_or(false.into(), Value::from),
        };
        let after = hex(&Sha256::digest(&change.after));
        json!({ "path": change.path, "of": change.of, "before": before, "after": after })
    });
    told.collect()
}

/// The conversations that `told` changed.
pub(super) fn conversations_in(told: &Value) -> Vec<String> {
    let told = told.as_array().into_iter().flatten();
    told.filter_map(|change| change["of"].as_str().map(str::to_owned))
        .collect()
}

/// Takes back what [`told`] tells. What was changed since stays, with all of
/// its conversation; returns the paths of that.
pub(super) fn undo_told(root: &Path, told: &Value) -> io::Result<Vec<String>> {
    let mut wanted = Vec::new();
    let mut left = Vec::new();
    for change in told.as_array().into_iter().flatten() {
        let (path, of) = (change["path"].as_str(), change["of"].as_str());
        let path = path.unwrap_or_default().to_owned();
        if !is_ours(&path) {
            continue;
        }
        let here = held(&root.join(&path))?;
        let is_same = here
            .as_ref()
            .is_some_and(|here| change["after"] == hex(&Sha256::digest(here)));
        let before = match &change["before"] {
            Value::Null => Some(None),
            Value::String(before) => Some(Some(before.as_bytes().to_owned())),
            _ => None,
        };
        match before.filter(|_| is_same) {
            Some(before) => wanted.push((path, of, here, before)),
            None => left.push((path, of)),
        }
    }
    let (stay, go): (Vec<_>, Vec<_>) = wanted
        .into_iter()
        .partition(|(_, of, ..)| of.is_some() && left.iter().any(|(_, other)| of == other));
    let mut left: Vec<String> = left.into_iter().map(|(path, _)| path).collect();
    left.extend(stay.into_iter().map(|(path, ..)| path));
    own::alone(|| {
        for (path, _, here, before) in go {
            let at = root.join(&path);
            if held(&at)? != here {
                left.push(path);
                continue;
            }
            match before {
                Some(before) => disk::replace(&at, &before)?,
                None => std::fs::remove_file(&at)?,
            }
        }
        Ok(left)
    })
}

/// Whether a file at `path` is one that a `.june` file may change.
fn is_ours(path: &str) -> bool {
    let is_one = memories::is_one(path, b"") || conversations::is_one(path);
    is_one && path.split('/').all(is_plain)
}

fn undo(root: &Path, changes: &[Change]) {
    for change in changes {
        let path = root.join(&change.path);
        let _ = match &change.before {
            Some(before) => disk::replace(&path, before),
            None => std::fs::remove_file(&path),
        };
    }
}

impl Change {
    fn make(&self, root: &Path) -> io::Result<()> {
        let path = root.join(&self.path);
        if held(&path)? != self.before {
            let changed = format!("{} was changed meanwhile", self.path);
            return Err(io::Error::other(changed));
        }
        rights::make_folder(path.parent().unwrap_or(root))?;
        disk::replace(&path, &self.after)
    }
}
