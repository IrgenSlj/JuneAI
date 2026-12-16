//! One writable daemon per vault. The daemon serving a vault holds an
//! exclusive OS lock on `.june/daemon.lock` inside it, so a second daemon is
//! refused. The OS frees the lock when the file closes, so a daemon that
//! exits or is killed leaves no stale lock behind.

use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};

/// Held while this daemon serves the vault; dropping it frees the vault.
#[derive(Debug)]
pub struct VaultLock {
    _file: File,
}

#[derive(Debug)]
pub enum LockError {
    /// Another daemon serves the vault at this path.
    Busy(PathBuf),
    /// The lock file could not be made, as when the vault is missing.
    Io(io::Error),
}

impl VaultLock {
    /// Locks the vault at `root`, which must exist; never waits.
    pub fn acquire(root: &Path) -> Result<Self, LockError> {
        let dir = root.join(".june");
        match std::fs::create_dir(&dir) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(LockError::Io(error)),
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.join("daemon.lock"))
            .map_err(LockError::Io)?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(LockError::Busy(root.to_path_buf())),
            Err(TryLockError::Error(error)) => Err(LockError::Io(error)),
        }
    }
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy(root) => write!(
                f,
                "another June is serving the vault at {}; stop it first, or open a different vault",
                root.display()
            ),
            Self::Io(error) => write!(f, "could not lock the vault: {error}"),
        }
    }
}
