//! What a chat needs before its first line: the vault's nodes and, to
//! resume, its last conversation and where that conversation's events end.

use std::io;
use std::path::Path;

use june_protocol::ThreadId;
use june_runtime::{Follow, Projection};

use super::NODE;
use crate::owner::journal_path;
use crate::vault;

/// A core that bounds every run, for a vault with no skills yet. Money is
/// estimated from the indicative price table, so a remote model without a
/// listed price is refused.
pub(crate) const CORE: [(&str, &str); 2] = [
    (
        "core/SKILL.md",
        "---\nname: core\ndescription: Who June is and the rules every run keeps.\n---\n\n\
         You are June, an assistant that runs on this person's own computer.\n\
         Reply in plain words. Say what you do not know.\n",
    ),
    (
        "core/node.json",
        r#"{
  "schema": 1,
  "kind": "core",
  "tools": {"allow": []},
  "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local", "remote"]},
  "budget": {"turns": 8, "tokens": 100000, "usd_micros": 1000000, "wall_s": 300}
}
"#,
    ),
];

/// The chat node, for a vault that lacks one.
pub(crate) const CHAT: [(&str, &str); 2] = [
    (
        "chat/SKILL.md",
        "---\nname: chat\ndescription: A conversation with the person.\n---\n\n\
         Talk with the person. Answer in a few sentences unless they ask for more.\n",
    ),
    (
        "chat/node.json",
        "{\"schema\": 1, \"kind\": \"task\", \"parents\": [\"core\"]}\n",
    ),
];

/// Writes the nodes the vault at `root` lacks: the core into a vault with no
/// skills, the chat node into one without it. Returns the folders written.
pub async fn seed(root: &Path) -> io::Result<Vec<&'static str>> {
    let skills = root.join("skills");
    let mut written = Vec::new();
    if !has_folders(&skills).await? {
        write(root, &CORE).await?;
        written.push("core");
    }
    if !tokio::fs::try_exists(skills.join(NODE)).await? {
        write(root, &CHAT).await?;
        written.push(NODE);
    }
    Ok(written)
}

async fn has_folders(dir: &Path) -> io::Result<bool> {
    let mut entries = match tokio::fs::read_dir(dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    while let Some(entry) = entries.next_entry().await? {
        if entry.file_type().await?.is_dir() {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn write(root: &Path, files: &[(&str, &str)]) -> io::Result<()> {
    for (path, text) in files {
        vault::write_bytes(root, &format!("skills/{path}"), text.as_bytes()).await?;
    }
    Ok(())
}

/// The conversation whose journal in the vault at `root` changed last, if
/// it has any; the later id breaks a tie.
pub async fn last_conversation(root: &Path) -> io::Result<Option<String>> {
    let mut entries = match tokio::fs::read_dir(root.join("journals")).await {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        entries => entries?,
    };
    let fence = crate::erasure::Fence::read(root).await?;
    let mut last = None;
    while let Some(entry) = entries.next_entry().await? {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".jsonl")) else {
            continue;
        };
        if !june_core::is_thread_id(id) || fence.contains(id) {
            continue;
        }
        let changed = entry.metadata().await?.modified()?;
        let key = (changed, id.to_owned());
        if last.as_ref().is_none_or(|last| key > *last) {
            last = Some(key);
        }
    }
    Ok(last.map(|(_, id)| id))
}

/// The seq of the last event of conversation `id` in the vault at `root`,
/// if it has any: a console resuming it shows only what comes later.
pub async fn last_seq(root: &Path, id: &str) -> io::Result<Option<u64>> {
    crate::erasure::Fence::read(root).await?.check(id)?;
    let path = journal_path(root, id);
    let records = tokio::task::spawn_blocking(move || Follow::open(&path)?.read())
        .await
        .map_err(io::Error::other)??;
    let mut projection = Projection::new(ThreadId(id.to_owned()));
    let mut events = Vec::new();
    for record in &records {
        projection.record(record, &mut events);
    }
    Ok(events.last().map(|event| event.seq.0))
}
