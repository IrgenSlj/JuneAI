//! Path helpers shared by the daemon. They mirror Node's `resolve`, `join`
//! and `homedir` closely enough for the vault and static file rules.

use std::path::{Component, Path, PathBuf};

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

/// Lexically remove `.` and `..` without touching the filesystem.
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(segment) => out.push(segment),
        }
    }
    out
}

pub fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        normalize(path)
    } else {
        normalize(&std::env::current_dir().unwrap_or_default().join(path))
    }
}

/// Node's `path === "~" ? home : path.startsWith("~/") ? join(home, path.slice(2)) : path`.
pub fn expand_home(home: &Path, raw: &str) -> PathBuf {
    if raw == "~" {
        home.to_path_buf()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        home.join(rest)
    } else {
        PathBuf::from(raw)
    }
}

/// The same folder the Mac app uses, so browser mode and the app share a bookmark.
pub fn default_config_dir(home: &Path) -> PathBuf {
    if cfg!(target_os = "macos") {
        home.join("Library")
            .join("Application Support")
            .join("ai.june.app")
    } else {
        home.join(".config").join("june")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_only_a_leading_home_shorthand() {
        let home = Path::new("/Users/ada");
        assert_eq!(expand_home(home, "~"), PathBuf::from("/Users/ada"));
        assert_eq!(
            expand_home(home, "~/June"),
            PathBuf::from("/Users/ada/June")
        );
        assert_eq!(expand_home(home, "/tmp/June"), PathBuf::from("/tmp/June"));
        assert_eq!(expand_home(home, "June"), PathBuf::from("June"));
        assert_eq!(
            expand_home(home, "~someone/June"),
            PathBuf::from("~someone/June")
        );
    }

    #[test]
    fn normalizes_without_touching_the_filesystem() {
        assert_eq!(normalize(Path::new("/a/./b/../c")), PathBuf::from("/a/c"));
        assert_eq!(normalize(Path::new("/../a")), PathBuf::from("/a"));
        assert_eq!(normalize(Path::new("/a/b/..")), PathBuf::from("/a"));
    }
}
