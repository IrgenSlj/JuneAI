//! The journal on disk: one JSON Lines file per conversation, its tasks one
//! after another, and one writer.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use june_harness::task::Record;

use crate::journal::Journal;
use crate::record;

/// A journal file. A commit writes its group in one write and makes it
/// durable with one `sync_data`, which on macOS is a full flush to the
/// drive. While the value lives a second writer cannot open the file;
/// readers can.
pub struct Disk {
    file: File,
    buffer: Vec<u8>,
}

/// A journal opened to continue it.
pub struct Opened {
    pub disk: Disk,
    pub records: Vec<Record>,
    /// Bytes cut from a torn tail: part of a group whose commit never
    /// returned.
    pub dropped: u64,
}

impl Disk {
    /// Creates the journal at `path`, which must not exist, and makes its
    /// directory entry durable. A missing folder is created first, one level
    /// deep, and its own entry made durable too.
    pub fn create(path: &Path) -> io::Result<Self> {
        match fs::create_dir(parent(path)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        // Another conversation may have just created the directory, or its
        // creator may have stopped before syncing the directory entry.
        sync_parent(parent(path))?;
        let file = writer(OpenOptions::new().create_new(true), path)?;
        sync_parent(path)?;
        Ok(Self::new(file))
    }

    /// Opens the journal at `path` and reads its records.
    ///
    /// A commit writes whole lines, so bytes after the last newline belong
    /// to a group whose commit never returned: they are cut, durably, before
    /// anything is appended. A complete line that does not read is damage,
    /// not a torn write: opening fails and the file stays as it was.
    pub fn open(path: &Path) -> io::Result<Opened> {
        let mut file = writer(&mut OpenOptions::new(), path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let kept = complete(&bytes);
        let records = decode_lines(&bytes[..kept], 0)?;
        let dropped = (bytes.len() - kept) as u64;
        if dropped > 0 {
            file.set_len(kept as u64)?;
            file.sync_data()?;
        }
        file.seek(SeekFrom::Start(kept as u64))?;
        Ok(Opened {
            disk: Self::new(file),
            records,
            dropped,
        })
    }

    fn new(file: File) -> Self {
        Self {
            file,
            buffer: Vec::new(),
        }
    }
}

/// Reads a journal that a writer may be appending to. It takes no lock and
/// never writes. Each read returns the records whose lines have ended since
/// the last; a line still being written waits for a later read.
pub struct Follow {
    file: File,
    /// Where the first line not yet returned starts.
    offset: u64,
    /// Lines returned so far.
    lines: usize,
    buffer: Vec<u8>,
}

impl Follow {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: File::open(path)?,
            offset: 0,
            lines: 0,
            buffer: Vec::new(),
        })
    }

    /// The records whose lines ended since the last read. Bytes after the
    /// last newline are read again next time, so a torn tail that a
    /// writer's open cuts and writes over is never returned.
    pub fn read(&mut self) -> io::Result<Vec<Record>> {
        self.file.seek(SeekFrom::Start(self.offset))?;
        self.buffer.clear();
        self.file.read_to_end(&mut self.buffer)?;
        let kept = complete(&self.buffer);
        let records = decode_lines(&self.buffer[..kept], self.lines)?;
        self.offset += kept as u64;
        self.lines += records.len();
        Ok(records)
    }
}

/// The length of `bytes` up to and including its last newline.
fn complete(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |index| index + 1)
}

/// Decodes whole lines; `before` lines precede them in the file.
fn decode_lines(bytes: &[u8], before: usize) -> io::Result<Vec<Record>> {
    bytes
        .split_inclusive(|byte| *byte == b'\n')
        .enumerate()
        .map(|(index, line)| {
            record::decode(&line[..line.len() - 1]).map_err(|error| {
                let line = before + index + 1;
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("journal line {line}: {error}"),
                )
            })
        })
        .collect()
}

impl Journal for Disk {
    fn commit(&mut self, records: &[Record]) -> io::Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        self.buffer.clear();
        for record in records {
            record::encode(record, &mut self.buffer);
        }
        self.file.write_all(&self.buffer)?;
        self.file.sync_data()
    }
}

/// Opens the journal to read and append, refusing a second writer while
/// this one is open; readers are let in.
#[cfg(not(windows))]
fn writer(options: &mut OpenOptions, path: &Path) -> io::Result<File> {
    let file = options.read(true).write(true).open(path)?;
    file.try_lock().map_err(|error| match error {
        fs::TryLockError::WouldBlock => held(),
        fs::TryLockError::Error(error) => error,
    })?;
    Ok(file)
}

/// Windows locks are mandatory, so a lock would stop readers too. A share
/// mode that admits readers and refuses writers does the lock's work.
#[cfg(windows)]
fn writer(options: &mut OpenOptions, path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_DELETE: u32 = 4;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    options
        .read(true)
        .write(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
        .open(path)
        .map_err(|error| match error.raw_os_error() {
            Some(ERROR_SHARING_VIOLATION) => held(),
            _ => error,
        })
}

fn held() -> io::Error {
    io::Error::new(
        io::ErrorKind::WouldBlock,
        "the journal is open in another writer",
    )
}

/// A new file's name is durable once its directory is synced. The standard
/// library cannot open a directory on Windows, so there the entry is left to
/// the file system.
#[cfg(unix)]
fn sync_parent(path: &Path) -> io::Result<()> {
    File::open(parent(path))?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent(_: &Path) -> io::Result<()> {
    Ok(())
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}
