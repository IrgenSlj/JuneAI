//! The thread Markdown of a conversation's tasks: the readable record.
//!
//! The journal drives tasks; the thread file is what the person reads and
//! keeps. After each task the owner appends the person's messages and
//! June's replies that the thread lacks, in journal order. A turn names its
//! journal item in `meta.item`, so an append is idempotent: a thread left
//! behind by a crash catches up on the next task, and turns the person
//! edited keep their edits. A reply also names the hash of the receipt of
//! the request that made it, when this owner sent that request.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::path::Path;

use june_core::{Role, Thread, Turn, next_turn_id, serialize_thread, thread_path};
use june_harness::task::{Record, Task, history, text_history};
use june_protocol::{EventBody, ItemKind, ItemStatus, ThreadId};
use june_runtime::Projection;
use serde_json::{Map, Value, json};

use crate::{clock, console, vault};

/// One message or reply as the journal holds it.
#[derive(Debug, PartialEq)]
pub struct Said {
    /// The journal item, `n.k` for item `k` of record `n`.
    pub item: String,
    pub role: Role,
    pub text: String,
    pub status: ItemStatus,
}

/// The person's messages and June's replies in `records`, in order, each
/// in its last state.
pub fn said(thread: &str, records: &[Record]) -> Vec<Said> {
    project(&mut Projection::new(ThreadId(thread.to_owned())), records)
}

fn project(projection: &mut Projection, records: &[Record]) -> Vec<Said> {
    let mut events = Vec::new();
    for record in records {
        projection.record(record, &mut events);
    }
    let mut order = Vec::new();
    let mut last = HashMap::new();
    for event in events {
        let EventBody::Upsert { item } = event.body else {
            continue;
        };
        let (role, text) = match item.kind {
            ItemKind::UserText { text } => (Role::User, text),
            ItemKind::AssistantText { text } => (Role::Assistant, text),
            _ => continue,
        };
        let id = item.id.0;
        if !last.contains_key(&id) {
            order.push(id.clone());
        }
        let said = Said {
            item: id.clone(),
            role,
            text,
            status: item.status,
        };
        last.insert(id, said);
    }
    order
        .into_iter()
        .filter_map(|id| last.remove(&id))
        .collect()
}

/// The copied turns end at the branch point. Their item references belong
/// to the parent journal even when the branch reuses the same item numbers.
fn inherited_len(thread: &Thread) -> usize {
    thread
        .parent
        .as_deref()
        .and_then(|parent| parent.rsplit_once('#'))
        .and_then(|(_, turn_id)| thread.turns.iter().position(|turn| turn.id == turn_id))
        .map_or(0, |index| index + 1)
}

fn item_of(turn: &Turn) -> Option<&str> {
    turn.meta.as_ref()?.get("item")?.as_str()
}

/// Turns published before this conversation acquired a journal.
fn opening_turns(thread: &Thread) -> &[Turn] {
    if thread.source != "june" {
        return &[];
    }
    let inherited = inherited_len(thread);
    let additional = thread.turns[inherited..]
        .iter()
        .take_while(|turn| item_of(turn).is_none())
        .count();
    &thread.turns[..inherited + additional]
}

/// Reuse an edited exchange as visible text only. Its generated prompts,
/// reasoning, tool results and summaries may still contain the original.
/// A local edit does not authorise sending fresh text off the device.
pub(crate) fn continue_task(
    task: Task,
    thread: &Thread,
    records: &[Record],
    target: &str,
    local: bool,
) -> Task {
    let mut entries = if local && target == console::NODE {
        text_history(opening_turns(thread))
    } else {
        Vec::new()
    };
    let mut links = HashMap::new();
    for turn in &thread.turns[inherited_len(thread)..] {
        if let Some(item) = item_of(turn) {
            links
                .entry(item)
                .and_modify(|link| *link = None)
                .or_insert(Some(turn));
        }
    }

    let mut projection = Projection::new(ThreadId(thread.id.clone()));
    for exchange in records.chunk_by(|_, next| !matches!(next, Record::Started { .. })) {
        // Advance on every node so that branch-local item numbers stay exact.
        let items = project(&mut projection, exchange);
        if !matches!(exchange.first(), Some(Record::Started { target: node, .. }) if node == target)
        {
            continue;
        }
        match corrections(&items, &links) {
            Revision::Original => entries.extend(history(exchange, target)),
            Revision::Edited(turns) if local && thread.source == "june" => {
                entries.extend(text_history(turns))
            }
            Revision::Edited(_) | Revision::Ambiguous => {}
        }
    }
    task.continuing(entries)
}

enum Revision<'a> {
    Original,
    Edited(Vec<&'a Turn>),
    Ambiguous,
}

/// A duplicate link or changed speaker makes the whole exchange ambiguous.
/// A missing link alone can still mean a crash before the thread was written.
fn corrections<'a>(items: &[Said], links: &HashMap<&str, Option<&'a Turn>>) -> Revision<'a> {
    let mut edited = false;
    let mut turns = Vec::new();
    for item in items {
        match links.get(item.item.as_str()) {
            Some(Some(turn)) if turn.role == item.role => {
                edited |= turn.text != item.text;
                turns.push(*turn);
            }
            Some(_) => return Revision::Ambiguous,
            None => {}
        }
    }
    if edited {
        Revision::Edited(turns)
    } else {
        Revision::Original
    }
}

/// Appends to conversation `id`'s thread in the vault at `root` what it
/// lacks of `records`, creating the thread on first use. `sent` gives
/// replies their receipt hash by record number; `model` names the model.
pub async fn write(
    root: &Path,
    id: &str,
    records: &[Record],
    sent: &BTreeMap<u64, String>,
    model: &str,
) -> io::Result<()> {
    let now = clock::now_iso();
    let (path, mut thread) = match vault::find_thread_file(root, id).await {
        Some((path, _, thread)) => (path, thread),
        None => {
            let thread = Thread {
                id: id.to_owned(),
                title: "New conversation".to_owned(),
                source: "june".to_owned(),
                source_id: None,
                lane: None,
                started: Some(now.clone()),
                updated: None,
                parent: None,
                turns: Vec::new(),
            };
            (thread_path(&thread), thread)
        }
    };
    let held: BTreeSet<String> = thread.turns[inherited_len(&thread)..]
        .iter()
        .filter_map(item_of)
        .map(str::to_owned)
        .collect();
    let before = thread.turns.len();
    for said in said(id, records) {
        if held.contains(&said.item) {
            continue;
        }
        let mut meta = Map::new();
        if let Some(hash) = record_of(&said.item).and_then(|n| sent.get(&n)) {
            meta.insert("receiptHash".to_owned(), json!(hash));
        }
        if said.status != ItemStatus::Done {
            meta.insert("status".to_owned(), serde_json::to_value(said.status)?);
        }
        meta.insert("item".to_owned(), Value::String(said.item));
        let turn = Turn {
            id: next_turn_id(&thread),
            role: said.role,
            at: Some(now.clone()),
            model: (said.role == Role::Assistant).then(|| model.to_owned()),
            meta: Some(meta),
            text: said.text,
        };
        thread.turns.push(turn);
    }
    if thread.turns.len() == before {
        return Ok(());
    }
    thread.updated = Some(now);
    vault::write_file(root, &path, &serialize_thread(&thread)).await
}

/// The record number of item `n.k`.
fn record_of(item: &str) -> Option<u64> {
    item.split_once('.')?.0.parse().ok()
}
