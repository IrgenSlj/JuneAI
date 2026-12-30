//! Whose files June's are: a folder June makes lets in nobody but its owner,
//! and a file June makes is its owner's alone. What is there already keeps the
//! rights it has; only the person's press has June close it ([`close`]).
//!
//! Elsewhere than on Unix nothing is looked at or changed: a folder there has
//! the rights of the one it lies in.

#[cfg(unix)]
use std::fs;
use std::fs::{DirBuilder, OpenOptions};
use std::io;
use std::path::Path;

/// Makes the folder at `path` and those it lies in, where they are missing.
pub fn make_folder(path: &Path) -> io::Result<()> {
    let mut folder = DirBuilder::new();
    folder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut folder, 0o700);
    folder.create(path)
}

/// Options for a file that is its owner's alone if it is made.
pub fn options() -> OpenOptions {
    #[cfg(unix)]
    {
        let mut options = OpenOptions::new();
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options
    }
    #[cfg(not(unix))]
    OpenOptions::new()
}

/// Whether another account on this computer can look into the folder at
/// `path`: it is open to them, and so is every folder it lies in.
#[cfg(unix)]
pub fn is_open(path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let path = fs::canonicalize(path)?;
    for (depth, folder) in path.ancestors().enumerate() {
        let told = fs::metadata(folder)?;
        // Many systems give each account a group of its own, by its number.
        let own_group = told.gid() == told.uid() && told.uid() != 0;
        let others = if own_group { 0o7 } else { 0o77 };
        // Its own folder is closed when they can neither list nor enter it;
        // one it lies in when they cannot pass.
        let needed = if depth == 0 { 0o55 } else { 0o11 };
        if told.mode() & others & needed == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(not(unix))]
pub fn is_open(_: &Path) -> io::Result<bool> {
    Ok(false)
}

/// Lets nobody but its owner into the folder at `path`. What lies in it keeps
/// its rights, and nobody else can reach it.
#[cfg(unix)]
pub fn close(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
pub fn close(_: &Path) -> io::Result<()> {
    Ok(())
}
