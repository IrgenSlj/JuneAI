//! Files as June keeps them: written whole or not at all, and still there after a crash.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use june_runtime::rights;

pub async fn read_file(root: &Path, relative: &str) -> Option<String> {
    tokio::fs::read_to_string(join(root, relative)).await.ok()
}

/// Read raw bytes. `Ok(None)` means the file is absent; every other error
/// (permissions, I/O) is returned so a caller can fail closed instead of
/// treating an unreadable log as a missing one.
pub async fn read_bytes(root: &Path, relative: &str) -> io::Result<Option<Vec<u8>>> {
    match tokio::fs::read(join(root, relative)).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Atomic write: a sibling temporary file, fsync, rename, then best-effort
/// directory fsync. The temporary file is removed if any step fails.
pub async fn write_file(root: &Path, relative: &str, contents: &str) -> io::Result<()> {
    write_bytes(root, relative, contents.as_bytes()).await
}

/// The byte-level form of [`write_file`], for callers that must preserve bytes
/// a lossy UTF-8 conversion would destroy (a quarantined torn tail).
pub async fn write_bytes(root: &Path, relative: &str, contents: &[u8]) -> io::Result<()> {
    let (target, contents) = (join(root, relative), contents.to_vec());
    tokio::task::spawn_blocking(move || {
        rights::make_folder(target.parent().unwrap_or(&target))?;
        replace(&target, &contents)
    })
    .await?
}

/// Writes `contents` as the file at `target`, which holds the old or the new
/// ones whole at any time. It keeps the rights it had; a new one is its
/// owner's alone.
pub(crate) fn replace(target: &Path, contents: &[u8]) -> io::Result<()> {
    let parent = target.parent().unwrap_or(target);
    let temporary = parent.join(format!(".june-{}.tmp", crate::random::hex::<16>()));
    let kept = match std::fs::metadata(target) {
        Ok(there) => Some(there.permissions()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let written = rights::options()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .and_then(|mut file| {
            file.write_all(contents)?;
            kept.map_or(Ok(()), |kept| file.set_permissions(kept))?;
            file.sync_all()
        })
        .and_then(|()| std::fs::rename(&temporary, target));
    match written {
        Ok(()) => sync_dir_now(parent),
        Err(_) => _ = std::fs::remove_file(&temporary),
    }
    written
}

/// Append one receipt line, creating the month folder if needed. The file and
/// its directory are fsynced before returning so a reported receipt survives a
/// crash, including the directory entry of a month's first append.
pub async fn append_file(root: &Path, relative: &str, contents: &str) -> io::Result<()> {
    use tokio::io::AsyncWriteExt;
    let target = join(root, relative);
    let parent = target.parent().unwrap_or(root);
    rights::make_folder(parent)?;
    let mut file = tokio::fs::OpenOptions::from(rights::options())
        .create(true)
        .append(true)
        .open(&target)
        .await?;
    file.write_all(contents.as_bytes()).await?;
    file.sync_all().await?;
    drop(file);
    sync_dir(parent).await;
    Ok(())
}

async fn sync_dir(path: &Path) {
    let path = path.to_path_buf();
    let _ = tokio::task::spawn_blocking(move || sync_dir_now(&path)).await;
}

/// Make the entries of a directory durable, such as a removal. Only Unix
/// needs it; elsewhere it does nothing.
pub(crate) fn sync_dir_now(path: &Path) {
    #[cfg(unix)]
    {
        if let Ok(dir) = std::fs::File::open(path) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Join a vault-relative path without allowing `..` or absolute escapes.
fn join(root: &Path, relative: &str) -> PathBuf {
    let mut path = root.to_path_buf();
    for part in relative.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.contains('\\') {
            continue;
        }
        path.push(part);
    }
    path
}
