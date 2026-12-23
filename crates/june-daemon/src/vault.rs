//! Read-only view of the vault's threads, in the shape the UI expects.

use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use june_core::{Role, Thread, Turn, parse_thread, thread_path};
use june_runtime::rights;
use serde_json::{Map, Value, json};

use crate::lock::VaultLock;

/// The open vault, shared by the HTTP routes and the streaming turn tasks,
/// with the lock that makes this daemon its only writer.
#[derive(Default)]
pub struct VaultState {
    open: Mutex<Option<(PathBuf, VaultLock)>>,
}

impl VaultState {
    pub fn get(&self) -> Option<PathBuf> {
        self.slot().as_ref().map(|(root, _)| root.clone())
    }

    /// Serves `root` from now on; the vault served before is freed.
    pub fn set(&self, root: PathBuf, lock: VaultLock) {
        *self.slot() = Some((root, lock));
    }

    /// Frees the vault, for shutdown.
    pub fn close(&self) {
        *self.slot() = None;
    }

    fn slot(&self) -> MutexGuard<'_, Option<(PathBuf, VaultLock)>> {
        self.open
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub id: String,
    pub title: String,
    pub source: String,
    pub started: Option<String>,
    pub updated: Option<String>,
    pub parent: Option<String>,
    pub lane: Option<String>,
    pub turns: usize,
    pub activity: String,
}

/// The name of a conversation that nobody named.
pub(crate) const UNTITLED: &str = "New conversation";

pub fn thread_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let _ = collect(&root.join("threads"), &mut files, false);
    files.sort();
    files
}

/// Erasure needs the whole branch graph even when the ordinary view can
/// show a partial list. A symlink could hide files outside this vault.
pub(crate) fn checked_thread_files(root: &Path) -> io::Result<Vec<PathBuf>> {
    let dir = root.join("threads");
    let mut files = Vec::new();
    match std::fs::symlink_metadata(&dir) {
        Ok(metadata) if metadata.is_dir() => collect(&dir, &mut files, true)?,
        Ok(_) => {
            return Err(io::Error::other(
                "threads must be a directory in this vault",
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    files.sort();
    Ok(files)
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>, checked: bool) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry.and_then(|entry| Ok((entry.path(), entry.file_type()?)));
        let (path, file_type) = match entry {
            Ok(entry) => entry,
            Err(error) if checked => return Err(error),
            Err(_) => continue,
        };
        if file_type.is_dir() {
            let result = collect(&path, files, checked);
            if checked {
                result?;
            }
        } else if file_type.is_file() && path.extension().is_some_and(|ext| ext == "md") {
            files.push(path);
        } else if checked && file_type.is_symlink() {
            return Err(io::Error::other("symbolic link in the threads directory"));
        }
    }
    Ok(())
}

pub async fn read_threads(root: &Path) -> io::Result<Vec<Thread>> {
    let fence = crate::erasure::Fence::read(root).await?;
    let mut threads = Vec::new();
    for path in thread_files(root) {
        let text = match tokio::fs::read_to_string(&path).await {
            Ok(text) => text,
            Err(_) => continue,
        };
        if let Ok(thread) = parse_thread(&text)
            && !fence.contains(&thread.id)
        {
            threads.push(thread);
        }
    }
    Ok(threads)
}

fn tail_suffix(id: &str) -> String {
    let characters: Vec<char> = id.chars().collect();
    let tail: String = characters[characters.len().saturating_sub(5)..]
        .iter()
        .collect();
    format!("-{}.md", tail.to_lowercase())
}

/// Thread files end in the id's last five characters, so a lookup parses only
/// the few candidates.
pub async fn find_thread(root: &Path, id: &str) -> Option<Thread> {
    find_thread_file(root, id)
        .await
        .map(|(_, _, thread)| thread)
}

/// The thread, its vault-relative path and the exact bytes it was read from.
pub async fn find_thread_file(root: &Path, id: &str) -> Option<(String, String, Thread)> {
    crate::erasure::Fence::read(root)
        .await
        .ok()?
        .check(id)
        .ok()?;
    let tail = tail_suffix(id);
    for path in thread_files(root) {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("")
            .to_lowercase();
        if !name.ends_with(&tail) {
            continue;
        }
        let text = match tokio::fs::read_to_string(&path).await {
            Ok(text) => text,
            Err(_) => continue,
        };
        let thread = match parse_thread(&text) {
            Ok(thread) => thread,
            Err(_) => continue,
        };
        if thread.id == id {
            return Some((relative_path(root, &path), text, thread));
        }
    }
    None
}

/// A path under `root` as `threads/...`, with forward slashes.
pub fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .ok()
        .map(|path| {
            path.components()
                .filter_map(|component| match component {
                    Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/")
        })
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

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

/// The path a new June thread uses, for the duplicate check before writing.
pub fn path_for(thread: &Thread) -> String {
    thread_path(thread)
}

/// Files under `receipts/`, as vault-relative paths.
pub fn receipt_files(root: &Path) -> io::Result<Vec<String>> {
    let mut files = Vec::new();
    collect_named(&root.join("receipts"), root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_named(dir: &Path, root: &Path, files: &mut Vec<String>) -> io::Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_named(&path, root, files)?;
        } else if file_type.is_file() {
            let relative = relative_path(root, &path);
            if june_core::is_receipt_file(&relative) {
                files.push(relative);
            }
        }
    }
    Ok(())
}

pub fn summary(thread: &Thread) -> Summary {
    Summary {
        id: thread.id.clone(),
        title: thread.title.clone(),
        source: thread.source.clone(),
        started: thread.started.clone(),
        updated: thread.updated.clone(),
        parent: thread.parent.clone(),
        lane: thread.lane.clone(),
        turns: thread.turns.len(),
        activity: thread
            .turns
            .last()
            .and_then(|turn| turn.at.clone())
            .or_else(|| thread.updated.clone())
            .or_else(|| thread.started.clone())
            .unwrap_or_default(),
    }
}

/// Newest first, with the same `before` / `beforeId` cursor semantics as the index.
pub fn list(
    threads: &[Thread],
    limit: usize,
    before: Option<&str>,
    before_id: Option<&str>,
    lane: Option<&str>,
) -> Vec<Summary> {
    let mut items: Vec<Summary> = threads.iter().map(summary).collect();
    if let Some(lane) = lane {
        items.retain(|item| item.lane.as_deref() == Some(lane));
    }
    items.sort_by(|a, b| b.activity.cmp(&a.activity).then_with(|| b.id.cmp(&a.id)));
    if let Some(before) = before {
        let before_id = before_id.unwrap_or("");
        items.retain(|item| {
            item.activity.as_str() < before
                || (item.activity.as_str() == before && item.id.as_str() < before_id)
        });
    }
    items.truncate(limit);
    items
}

pub fn summary_json(summary: &Summary) -> Value {
    let mut object = summary_fields(summary);
    object.insert("activity".to_string(), json!(summary.activity));
    Value::Object(object)
}

/// The shape `POST /api/threads` and `POST /api/threads/:id/branch` return:
/// the summary without the list-only `activity`.
pub fn created_json(thread: &Thread) -> Value {
    Value::Object(summary_fields(&summary(thread)))
}

fn summary_fields(summary: &Summary) -> Map<String, Value> {
    let mut object = Map::new();
    object.insert("id".to_string(), json!(summary.id));
    object.insert("title".to_string(), json!(summary.title));
    object.insert("source".to_string(), json!(summary.source));
    if let Some(started) = &summary.started {
        object.insert("started".to_string(), json!(started));
    }
    if let Some(updated) = &summary.updated {
        object.insert("updated".to_string(), json!(updated));
    }
    if let Some(parent) = &summary.parent {
        object.insert("parent".to_string(), json!(parent));
    }
    if let Some(lane) = &summary.lane {
        object.insert("lane".to_string(), json!(lane));
    }
    object.insert("turns".to_string(), json!(summary.turns));
    object
}

pub fn detail_json(thread: &Thread) -> Value {
    let mut object = Map::new();
    object.insert("id".to_string(), json!(thread.id));
    object.insert("title".to_string(), json!(thread.title));
    object.insert("source".to_string(), json!(thread.source));
    if let Some(started) = &thread.started {
        object.insert("started".to_string(), json!(started));
    }
    if let Some(updated) = &thread.updated {
        object.insert("updated".to_string(), json!(updated));
    }
    if let Some(parent) = &thread.parent {
        object.insert("parent".to_string(), json!(parent));
    }
    if let Some(lane) = &thread.lane {
        object.insert("lane".to_string(), json!(lane));
    }
    object.insert(
        "turns".to_string(),
        Value::Array(thread.turns.iter().map(turn_json).collect()),
    );
    Value::Object(object)
}

fn turn_json(turn: &Turn) -> Value {
    let mut object = Map::new();
    object.insert("id".to_string(), json!(turn.id));
    object.insert("role".to_string(), json!(role_name(turn.role)));
    if let Some(at) = &turn.at {
        object.insert("at".to_string(), json!(at));
    }
    if let Some(model) = &turn.model {
        object.insert("model".to_string(), json!(model));
    }
    if let Some(meta) = &turn.meta {
        if let Some(route) = meta.get("route").and_then(Value::as_str) {
            object.insert("route".to_string(), json!(route));
        }
        for field in [
            "receipt",
            "inputTokens",
            "outputTokens",
            "cacheReadTokens",
            "cacheWriteTokens",
        ] {
            if let Some(value) = meta.get(field).filter(|value| value.is_number()) {
                object.insert(field.to_owned(), value.clone());
            }
        }
    }
    object.insert("text".to_string(), json!(turn.text));
    Value::Object(object)
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
        Role::Tool => "tool",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thread(id: &str, updated: Option<&str>, lane: Option<&str>) -> Thread {
        Thread {
            id: id.to_string(),
            title: id.to_string(),
            source: "test".to_string(),
            source_id: None,
            lane: lane.map(str::to_owned),
            started: None,
            updated: updated.map(str::to_owned),
            parent: None,
            projected: None,
            turns: Vec::new(),
        }
    }

    fn ids(items: Vec<Summary>) -> Vec<String> {
        items.into_iter().map(|item| item.id).collect()
    }

    #[test]
    fn newest_first_with_id_tiebreak() {
        let threads = vec![
            thread("th_a", Some("2026-01-01T00:00:00Z"), None),
            thread("th_b", Some("2026-02-01T00:00:00Z"), None),
            thread("th_c", Some("2026-02-01T00:00:00Z"), None),
        ];
        assert_eq!(
            ids(list(&threads, 10, None, None, None)),
            vec!["th_c", "th_b", "th_a"]
        );
        assert_eq!(
            ids(list(
                &threads,
                10,
                Some("2026-02-01T00:00:00Z"),
                Some("th_c"),
                None
            )),
            vec!["th_b", "th_a"]
        );
        assert_eq!(
            ids(list(&threads, 10, Some("2026-02-01T00:00:00Z"), None, None)),
            vec!["th_a"]
        );
        assert_eq!(list(&threads, 1, None, None, None).len(), 1);
    }

    #[test]
    fn lane_filters_before_the_cursor() {
        let threads = vec![
            thread("th_a", Some("2026-01-01T00:00:00Z"), Some("spring")),
            thread("th_b", Some("2026-01-02T00:00:00Z"), Some("summer")),
        ];
        let filtered = list(&threads, 10, None, None, Some("spring"));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "th_a");
    }

    #[test]
    fn activity_uses_the_last_turn_time_then_updated_then_started() {
        let mut with_turn = thread("th_a", Some("2026-01-01T00:00:00Z"), None);
        with_turn.turns.push(Turn {
            id: "m1".to_string(),
            role: Role::User,
            at: Some("2026-03-01T00:00:00Z".to_string()),
            model: None,
            meta: None,
            text: "hi".to_string(),
        });
        assert_eq!(summary(&with_turn).activity, "2026-03-01T00:00:00Z");

        let mut last_turn_without_time = thread("th_a", Some("2026-01-01T00:00:00Z"), None);
        last_turn_without_time.turns.push(Turn {
            id: "m1".to_string(),
            role: Role::User,
            at: None,
            model: None,
            meta: None,
            text: "hi".to_string(),
        });
        assert_eq!(
            summary(&last_turn_without_time).activity,
            "2026-01-01T00:00:00Z"
        );

        let mut started_only = thread("th_b", None, None);
        started_only.started = Some("2025-12-01T00:00:00Z".to_string());
        assert_eq!(summary(&started_only).activity, "2025-12-01T00:00:00Z");
    }
}
