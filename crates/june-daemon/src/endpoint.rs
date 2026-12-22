//! How a client on this machine finds the running daemon: a file with its
//! port and token, readable by its owner alone, beside a lock held for as
//! long as the daemon serves. The OS frees the lock however the daemon ends,
//! so a client that finds it free ignores the file.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use june_protocol::Endpoint;

/// A client that looks for the daemon holds the lock for an instant, so one
/// refusal does not mean that another daemon serves.
const TRIES: u32 = 20;
const PAUSE: Duration = Duration::from_millis(10);

/// Held while clients can find this daemon; dropping it takes the file away.
#[derive(Debug)]
pub struct Published {
    file: PathBuf,
    _lock: File,
}

impl Published {
    /// Writes `endpoint` in `dir`, which is made if missing. Refused while
    /// another daemon has published there.
    pub fn new(dir: &Path, endpoint: &Endpoint) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let lock = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.join(Endpoint::LOCK))?;
        hold(&lock)?;
        let file = dir.join(Endpoint::FILE);
        // From here the lock vouches for the file, so a killed daemon's goes.
        remove(&file)?;
        write_private(&file, &serde_json::to_vec(endpoint)?)?;
        Ok(Self { file, _lock: lock })
    }
}

impl Drop for Published {
    fn drop(&mut self) {
        // A file that stays is stale once the lock is free.
        let _ = std::fs::remove_file(&self.file);
    }
}

fn hold(lock: &File) -> io::Result<()> {
    for _ in 0..TRIES {
        match lock.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => std::thread::sleep(PAUSE),
            Err(TryLockError::Error(error)) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::WouldBlock,
        "another June already serves from this folder",
    ))
}

/// Removes `path` if it is there.
fn remove(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Replaces `path` whole with `bytes`, in a file only its owner can read.
fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let new = path.with_extension("tmp");
    // A file left by a daemon that was killed may have other permissions.
    remove(&new)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&new)?;
    file.write_all(bytes)?;
    drop(file);
    std::fs::rename(&new, path)
}
