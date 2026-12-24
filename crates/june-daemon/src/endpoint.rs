//! How a client on this machine finds the running daemon: a file with its
//! port and token, readable by its owner alone, beside a lock held from
//! before the daemon opens the vault until after it has closed it. The OS
//! frees the lock however the daemon ends, so a client that finds it free
//! ignores the file; one that finds it held with no file waits a moment.

use std::fs::{File, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use june_protocol::Endpoint;
use june_runtime::rights;

/// A client that looks for the daemon holds the lock for an instant, so one
/// refusal does not mean that another daemon serves.
const TRIES: u32 = 20;
const PAUSE: Duration = Duration::from_millis(10);

/// The daemon that serves from `dir`, if one does. Its file is believed only
/// while it holds the lock: another program may have taken a dead one's port.
pub fn find(dir: &Path) -> Option<Endpoint> {
    let lock = File::open(dir.join(Endpoint::LOCK)).ok()?;
    if !matches!(lock.try_lock_shared(), Err(TryLockError::WouldBlock)) {
        return None;
    }
    let text = std::fs::read(dir.join(Endpoint::FILE)).ok()?;
    serde_json::from_slice(&text).ok()
}

/// When the program that runs was last changed; see [`Endpoint::built`]. Asked
/// as it starts: an update puts another program in its place.
pub fn built() -> Option<u64> {
    let changed = std::env::current_exe().and_then(|june| june.metadata()?.modified());
    let since = changed.ok()?.duration_since(UNIX_EPOCH).ok()?;
    u64::try_from(since.as_millis()).ok()
}

/// The one place to serve from a folder. Take it before the vault opens and
/// drop it after the vault has closed: a daemon that waits for it then finds
/// the vault free.
#[derive(Debug)]
pub struct Place {
    file: PathBuf,
    _lock: File,
}

impl Place {
    /// Takes the place in `dir`, which is made if missing. Refused with
    /// [`io::ErrorKind::WouldBlock`] while another daemon has it.
    pub fn take(dir: &Path) -> io::Result<Self> {
        Self::new(dir, hold)
    }

    /// Takes the place once no other daemon has it, however long that is.
    /// The OS wakes this thread then; it costs nothing until.
    pub fn wait(dir: &Path) -> io::Result<Self> {
        Self::new(dir, File::lock)
    }

    fn new(dir: &Path, hold: fn(&File) -> io::Result<()>) -> io::Result<Self> {
        rights::make_folder(dir)?;
        let lock = rights::options()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.join(Endpoint::LOCK))?;
        hold(&lock)?;
        let file = dir.join(Endpoint::FILE);
        // From here the lock vouches for the file, so a killed daemon's goes.
        remove(&file)?;
        Ok(Self { file, _lock: lock })
    }

    /// Lets clients find this daemon at `endpoint`.
    pub fn publish(&self, endpoint: &Endpoint) -> io::Result<()> {
        write_private(&self.file, &serde_json::to_vec(endpoint)?)
    }

    /// Lets no new client find this daemon.
    pub fn withdraw(&self) {
        // A file that stays is stale once the lock is free.
        let _ = std::fs::remove_file(&self.file);
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        self.withdraw();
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
    let mut file = rights::options().write(true).create_new(true).open(&new)?;
    file.write_all(bytes)?;
    drop(file);
    std::fs::rename(&new, path)
}
