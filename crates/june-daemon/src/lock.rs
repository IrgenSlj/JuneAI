//! One writable daemon per vault. The daemon serving a vault holds an
//! exclusive OS lock on `.june/daemon.lock` inside it, so a second daemon is
//! refused. The OS frees the lock when the file closes, so a daemon that
//! exits or is killed leaves no stale lock behind.

use std::fmt;
use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use june_runtime::rights;

/// How often a held lock is tried again, and how long after.
const TRIES: u32 = 20;
const PAUSE: Duration = Duration::from_millis(10);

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
    /// Locks the vault at `root`, which must exist. A lock that is held is
    /// tried again for a fifth of a second: a program that a June started as
    /// it ended holds a copy until it runs.
    pub fn acquire(root: &Path) -> Result<Self, LockError> {
        let dir = root.join(".june");
        // A missing vault is not made again here.
        std::fs::metadata(root).map_err(LockError::Io)?;
        rights::make_folder(&dir).map_err(LockError::Io)?;
        let file = rights::options()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.join("daemon.lock"))
            .map_err(LockError::Io)?;
        for _ in 0..TRIES {
            match file.try_lock() {
                Ok(()) => return Ok(Self { _file: file }),
                Err(TryLockError::WouldBlock) => std::thread::sleep(PAUSE),
                Err(TryLockError::Error(error)) => return Err(LockError::Io(error)),
            }
        }
        Err(LockError::Busy(root.to_path_buf()))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_that_a_starting_program_holds_for_a_moment_is_waited_for() {
        let name = format!("june-lock-{}", crate::random::hex::<8>());
        let root = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&root).unwrap();
        let held = VaultLock::acquire(&root).unwrap();
        assert!(matches!(
            VaultLock::acquire(&root),
            Err(LockError::Busy(at)) if at == root
        ));
        // A program that starts has a copy of the open file until it runs.
        let copy = held._file.try_clone().unwrap();
        drop(held);
        let starts = std::thread::spawn(move || {
            std::thread::sleep(PAUSE * 3);
            drop(copy);
        });
        assert!(VaultLock::acquire(&root).is_ok());
        starts.join().unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }
}
