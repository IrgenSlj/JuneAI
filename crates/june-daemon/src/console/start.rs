//! What a chat needs before its first line: the vault's nodes and, to
//! resume, its last conversation and where that conversation's events end.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use june_protocol::ThreadId;
use june_runtime::{Follow, Projection};

use super::NODE;
use crate::disk;
use crate::vault::journal_path;

/// The core's `node.json` as June writes it: the tools and effects it allows
/// and the money of one run.
macro_rules! core_node {
    ($allow:literal, $effects:literal, $usd_micros:literal) => {
        concat!(
            "{\n  \"schema\": 1,\n  \"kind\": \"core\",\n  \"tools\": {\"allow\": [",
            $allow,
            "]},\n  \"caveats\": {\"effects\": [",
            $effects,
            "], \"data\": [], \"autonomy\": \"ask\", \"egress\": [\"local\", \"remote\"]},\n  \
             \"budget\": {\"turns\": 8, \"tokens\": 100000, \"usd_micros\": ",
            $usd_micros,
            ", \"wall_s\": 300}\n}\n"
        )
    };
}

/// Every `core/node.json` June wrote before this one.
const EARLIER: [&str; 8] = [
    core_node!("", "\"read\"", 250000),
    core_node!("", "\"read\"", 1000000),
    core_node!(
        "\"read_habits\", \"save_habit\"",
        "\"read\", \"write\"",
        1000000
    ),
    core_node!(
        "\"find_notes\", \"read_habits\", \"save_habit\", \"save_note\"",
        "\"read\", \"write\"",
        1000000
    ),
    core_node!(
        "\"find_notes\", \"list_reminders\", \"read_habits\", \"save_habit\", \"save_note\", \
         \"set_reminder\"",
        "\"read\", \"write\"",
        1000000
    ),
    core_node!(
        "\"about_june\", \"find_notes\", \"list_reminders\", \"read_habits\", \"save_habit\", \
         \"save_note\", \"set_reminder\"",
        "\"read\", \"write\"",
        1000000
    ),
    core_node!(
        "\"about_june\", \"find_notes\", \"list_reminders\", \"read_habits\", \"save_habit\", \
         \"save_note\", \"set_reminder\", \"take_out\"",
        "\"read\", \"write\"",
        1000000
    ),
    core_node!(
        "\"about_june\", \"find_notes\", \"list_reminders\", \"read_habits\", \"read_skill\", \
         \"save_habit\", \"save_note\", \"set_reminder\", \"take_out\"",
        "\"read\", \"write\"",
        1000000
    ),
];

/// The core's words, which end as `$knows` says.
macro_rules! core_words {
    ($knows:literal) => {
        concat!(
            "---\nname: core\ndescription: Who June is and the rules every run keeps.\n---\n\n\
             You are June, an assistant that runs on this person's own computer.\n\
             Reply in plain words. ",
            $knows,
            "\n"
        )
    };
}

/// The same of `core/SKILL.md`.
const EARLIER_WORDS: [&str; 1] = [core_words!("Say what you do not know.")];

/// A core that bounds every run, for a vault with no skills yet. It allows
/// June's own tools by name. Money is estimated from the indicative price
/// table, so a remote model without a listed price is refused.
pub(crate) const CORE: [(&str, &str); 2] = [
    ("core/SKILL.md", core_words!("Do not make up facts.")),
    (
        "core/node.json",
        core_node!(
            "\"about_june\", \"find_notes\", \"list_reminders\", \"read_habits\", \"read_skill\", \
             \"save_habit\", \"save_note\", \"set_answers\", \"set_reminder\", \"take_out\"",
            "\"read\", \"write\"",
            1000000
        ),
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

/// Whether `bytes` are the core's file `path` as June wrote it before.
fn is_earlier(path: &str, bytes: &[u8]) -> bool {
    let earlier = match path {
        "core/SKILL.md" => &EARLIER_WORDS[..],
        "core/node.json" => &EARLIER[..],
        _ => &[],
    };
    earlier.iter().any(|text| text.as_bytes() == bytes)
}

/// Writes each file of today's core over one that June wrote earlier and
/// nobody has changed since, so the vault gets June's new words and tools. A
/// file the person has edited is theirs and stays.
pub(crate) async fn renew(root: &Path) -> io::Result<()> {
    for (path, text) in CORE {
        let file = format!("skills/{path}");
        match disk::read_bytes(root, &file).await? {
            Some(found) if is_earlier(path, &found) => {
                disk::write_file(root, &file, text).await?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Whether `files`, by their path in the skill folder `name`, are a node that
/// June ships and nobody has changed.
pub(crate) fn shipped(name: &str, files: &BTreeMap<String, Vec<u8>>) -> bool {
    let is_core = name == "core" && files.len() == CORE.len();
    let is_chat = name == NODE && files.len() == CHAT.len();
    (is_core || is_chat)
        && files.iter().all(|(file, bytes)| {
            let path = format!("{name}/{file}");
            let mut ours = CORE.iter().chain(&CHAT);
            ours.any(|(named, text)| *named == path && text.as_bytes() == bytes)
                || is_earlier(&path, bytes)
        })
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
        disk::write_bytes(root, &format!("skills/{path}"), text.as_bytes()).await?;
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
    let fence = crate::fence::Fence::read(root).await?;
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
    crate::fence::Fence::read(root).await?.check(id)?;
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
