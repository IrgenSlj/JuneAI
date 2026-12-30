//! Files of a vault that an import changes, all of them or none.

use std::io;
use std::path::Path;

use june_runtime::rights;

use crate::disk;
use crate::own;

/// One file of the vault that changes: how it read, if it was there, and how
/// it will.
#[derive(Debug, PartialEq)]
pub(super) struct Change {
    pub(super) path: String,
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
