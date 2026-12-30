//! The thread Markdown of a conversation's tasks: the readable record.
//!
//! The journal drives tasks; the thread file is what the person reads and
//! keeps. After each task the owner appends the person's messages and
//! June's replies that the thread lacks, in journal order. A turn names its
//! journal item in `meta.item`, so an append is idempotent: a thread left
//! behind by a crash catches up on the next task, and turns the person
//! edited keep their edits. A reply also names the hash of the receipt of
//! the request that made it, when this owner sent that request. The front
//! matter's `projected` counts the records the turns were written from, so a
//! turn the person removed stays removed and is never sent again.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::ops::Range;
use std::path::Path;

use june_agent::{Entry, Origin};
use june_core::{Role, Thread, Turn, next_turn_id, serialize_thread, thread_path};
use june_harness::task::{Open, Outcome, Record, Scope, decision, history, text_history};
use june_protocol::{EventBody, ItemKind, ItemStatus, ThreadId};
use june_runtime::Projection;
use serde_json::{Map, Value, json};

use crate::disk;
use crate::{clock, console, own, vault};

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
    let mut order: Vec<String> = Vec::new();
    let mut last: HashMap<String, Said> = HashMap::new();
    for event in events {
        let item = match event.body {
            EventBody::Upsert { item } => item,
            // June withdrew the reply, and the next one stands for it.
            EventBody::Remove { item } => {
                last.remove(&item.0);
                order.retain(|id| *id != item.0);
                continue;
            }
            _ => continue,
        };
        let (role, text) = match item.kind {
            ItemKind::UserText { text } => (Role::User, text),
            ItemKind::AssistantText { text } => (Role::Assistant, text),
            // The file must not keep an untrue reply without a word on it.
            ItemKind::Notice { code, text } if code == "refuted" => {
                if let Some(said) = order.last().and_then(|id| last.get_mut(id)) {
                    said.text.push_str(&format!("\n\n({text})"));
                }
                continue;
            }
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
pub(crate) fn opening_turns(thread: &Thread) -> &[Turn] {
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

/// The driver commits a prompt before admission. An unfinished exchange
/// with only an unpublished draft could have failed its receipt or save.
/// Keep the execution record, but never publish or send that draft later.
/// A decision on an earlier preview is an exchange of its own, in which
/// nobody speaks. Each comes with the numbers of its records.
fn exchanges<'a>(
    id: &str,
    records: &'a [Record],
    published: impl Fn(&str) -> bool,
) -> impl Iterator<Item = (Range<u64>, &'a [Record], Vec<Said>)> {
    let mut projection = Projection::new(ThreadId(id.to_owned()));
    records
        .chunk_by(|_, next| !matches!(next, Record::Started { .. } | Record::Reopened { .. }))
        .filter_map(move |exchange| {
            let first = projection.records() + 1;
            let items = project(&mut projection, exchange);
            let decides = matches!(exchange.first(), Some(Record::Reopened { .. }));
            let unfinished = match exchange.last() {
                Some(Record::End(outcome)) => matches!(outcome, Outcome::Open(Open::Interrupted)),
                _ => true,
            };
            if unfinished
                && !decides
                && items
                    .iter()
                    .all(|i| i.role == Role::User && !published(&i.item))
            {
                return None;
            }
            Some((first..projection.records() + 1, exchange, items))
        })
}

/// The records before the thread's `projected` count. A count past the
/// journal, which only grows, came from elsewhere and proves nothing.
fn projected(thread: &Thread, records: &[Record]) -> u64 {
    let total = u64::try_from(records.len()).expect("a journal fits u64");
    thread.projected.filter(|&n| n <= total).unwrap_or(0)
}

/// The scope an exchange ran under; none means on this device.
fn scope_of(exchange: &[Record]) -> Option<&Scope> {
    exchange.iter().find_map(|record| match record {
        Record::Scope(scope) => Some(scope),
        _ => None,
    })
}

/// The history a task on `target` under `scope` continues from, and how
/// many earlier exchanges it leaves out because they ran under another
/// scope: another route, key or profile. A remote task with no settled
/// account shares none. Reuse an
/// edited exchange as visible text only. Its generated prompts, reasoning,
/// tool results and summaries may still contain the original. A local edit
/// does not authorise sending fresh text off the device. An earlier try of
/// the message `again` that got no answer is left out, and not counted: the
/// model reads the message once.
pub(crate) fn select(
    thread: Option<&Thread>,
    records: &[Record],
    target: &str,
    scope: Option<&Scope>,
    local: bool,
    again: Option<&str>,
) -> (Vec<Entry>, usize) {
    let mut entries = if local && target == console::NODE {
        text_history(thread.map_or(&[][..], opening_turns))
    } else {
        Vec::new()
    };
    let mut links = HashMap::new();
    for turn in thread
        .into_iter()
        .flat_map(|t| &t.turns[inherited_len(t)..])
    {
        if let Some(item) = item_of(turn) {
            links
                .entry(item)
                .and_modify(|link| *link = None)
                .or_insert(Some(turn));
        }
    }

    let id = thread.map_or("", |t| t.id.as_str());
    let written = thread.map_or(0, |t| projected(t, records));
    let mut withheld = 0;
    let mut whole: Vec<Range<u64>> = Vec::new();
    for (numbers, exchange, items) in exchanges(id, records, |item| links.contains_key(item)) {
        // A decision goes with the exchange that made the preview.
        if let Some(Record::Reopened { preview }) = exchange.first() {
            let index = usize::try_from(preview.saturating_sub(1)).ok();
            if whole.iter().any(|numbers| numbers.contains(preview))
                && let Some(Record::Parked(approval)) = index.and_then(|i| records.get(i))
            {
                entries.push(decision(approval, exchange));
            }
            continue;
        }
        if !matches!(exchange.first(), Some(Record::Started { target: node, .. }) if node == target)
        {
            continue;
        }
        if again.is_some_and(|words| is_unanswered(exchange, words)) {
            continue;
        }
        let settled = scope.is_some_and(|scope| scope.remote.is_some());
        if scope_of(exchange) != scope || (!local && !settled) {
            withheld += 1;
            continue;
        }
        match corrections(&items, &links, written) {
            Revision::Original => {
                entries.extend(own::quiet(history(exchange, target)));
                whole.push(numbers);
            }
            Revision::Edited(turns) if local && thread.is_some_and(|t| t.source == "june") => {
                entries.extend(text_history(turns))
            }
            Revision::Edited(_) | Revision::Withheld => {}
        }
    }
    (entries, withheld)
}

/// Whether `exchange` holds the person's message `words` and nothing else:
/// no word of a reply and no call.
fn is_unanswered(exchange: &[Record], words: &str) -> bool {
    let asks = matches!(exchange.first(),
        Some(Record::Started { request: Some(request), .. }) if request == words);
    asks && exchange[1..].iter().all(|record| match record {
        Record::Run(Entry::Assistant { parts, .. }) => parts.is_empty(),
        Record::Run(Entry::User { origin, .. }) => *origin == Origin::Prompt,
        Record::Run(Entry::End(_)) | Record::Scope(_) | Record::End(_) => true,
        _ => false,
    })
}

enum Revision<'a> {
    Original,
    Edited(Vec<&'a Turn>),
    Withheld,
}

/// A duplicate link, a changed speaker or a removed turn withholds the
/// whole exchange. A turn missing from a record after the first `written`
/// can still mean a crash before the thread was written.
fn corrections<'a>(
    items: &[Said],
    links: &HashMap<&str, Option<&'a Turn>>,
    written: u64,
) -> Revision<'a> {
    let mut edited = false;
    let mut turns = Vec::new();
    for item in items {
        match links.get(item.item.as_str()) {
            Some(Some(turn)) if turn.role == item.role => {
                edited |= turn.text != item.text;
                turns.push(*turn);
            }
            Some(_) => return Revision::Withheld,
            None if record_of(&item.item).is_some_and(|n| n <= written) => {
                return Revision::Withheld;
            }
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
/// lacks of `records`, creating the thread under the name `new` on first
/// use; with none, a thread that is gone is an error. `sent` gives
/// replies their receipt hash by record number; `model` names the model.
pub(crate) async fn write(
    root: &Path,
    id: &str,
    records: &[Record],
    sent: &BTreeMap<u64, String>,
    model: &str,
    new: Option<&str>,
    delivery: Option<(&str, Map<String, Value>)>,
) -> io::Result<Thread> {
    let now = clock::now_iso();
    let (path, mut thread) = match (vault::find_thread_file(root, id).await, new) {
        (Some((path, _, thread)), _) => (path, thread),
        (None, None) => {
            return Err(io::Error::other(
                "the original thread is missing or unreadable",
            ));
        }
        (None, Some(title)) => {
            let thread = Thread {
                id: id.to_owned(),
                title: title.to_owned(),
                source: "june".to_owned(),
                source_id: None,
                lane: None,
                started: Some(now.clone()),
                updated: None,
                parent: None,
                projected: None,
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
    let written = projected(&thread, records);
    let before = thread.turns.len();
    for said in exchanges(id, records, |item| held.contains(item)).flat_map(|(_, _, items)| items) {
        if held.contains(&said.item) || record_of(&said.item).is_some_and(|n| n <= written) {
            continue;
        }
        let mut meta = Map::new();
        if let Some(hash) = record_of(&said.item).and_then(|n| sent.get(&n)) {
            meta.insert("receiptHash".to_owned(), json!(hash));
            if let Some((last, fields)) = &delivery
                && last == hash
            {
                meta.extend(fields.clone());
            }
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
    // The count moves even when no turn was added, so a message whose task
    // failed can be removed for good.
    let total = u64::try_from(records.len()).expect("a journal fits u64");
    if thread.turns.len() > before {
        thread.updated = Some(now);
    } else if thread.projected == Some(total) {
        return Ok(thread);
    }
    thread.projected = Some(total);
    disk::write_file(root, &path, &serialize_thread(&thread)).await?;
    Ok(thread)
}

/// The record number of item `n.k`.
fn record_of(item: &str) -> Option<u64> {
    item.split_once('.')?.0.parse().ok()
}

#[cfg(test)]
mod tests {
    use june_harness::prompt::PromptId;
    use june_harness::task::{Approval, Commit, Remote};
    use june_llm::{Part, StopReason, Usage};

    use super::*;

    const NODE: &str = "chat";

    fn scope(account: &str) -> Scope {
        Scope {
            remote: Some(Remote {
                route: "anthropic".into(),
                account: account.into(),
            }),
            profile: None,
        }
    }

    /// The study profile's scope, off the device on `account` when given.
    fn study(account: Option<&str>) -> Scope {
        Scope {
            remote: account.and_then(|account| scope(account).remote),
            profile: Some("study".into()),
        }
    }

    /// One finished exchange: the person's `text`, then `reply`.
    fn exchange(text: &str, reply: &str, scope: Option<Scope>) -> Vec<Record> {
        let mut records = vec![Record::Started {
            target: NODE.into(),
            prompt_id: PromptId::parse(&"0123456789abcdef".repeat(4)).unwrap(),
            variables: BTreeMap::new(),
            request: Some(text.into()),
            loaded: None,
        }];
        records.extend(scope.map(Record::Scope));
        records.extend([
            Record::Run(Entry::User {
                text: text.into(),
                origin: Origin::Prompt,
            }),
            Record::Run(Entry::Assistant {
                parts: vec![Part::Text(reply.into())],
                stop: StopReason::Stop,
                usage: Usage::default(),
            }),
            Record::End(Outcome::Complete),
        ]);
        records
    }

    /// The thread as `write` leaves it after `records`.
    fn thread_of(records: &[Record]) -> Thread {
        let mut thread = Thread {
            id: "th".into(),
            title: "t".into(),
            source: "june".into(),
            source_id: None,
            lane: None,
            started: None,
            updated: None,
            parent: None,
            projected: Some(records.len() as u64),
            turns: Vec::new(),
        };
        for said in exchanges("th", records, |_| true).flat_map(|(_, _, items)| items) {
            let meta = [("item".to_owned(), Value::String(said.item))];
            thread.turns.push(Turn {
                id: next_turn_id(&thread),
                role: said.role,
                at: None,
                model: None,
                meta: Some(meta.into_iter().collect()),
                text: said.text,
            });
        }
        thread
    }

    fn texts(entries: &[Entry]) -> Vec<&str> {
        fn text(entry: &Entry) -> &str {
            match entry {
                Entry::User { text, .. } => text,
                Entry::Assistant { parts, .. } => match &parts[..] {
                    [Part::Text(text)] => text,
                    _ => panic!("one text part"),
                },
                _ => panic!("user or assistant"),
            }
        }
        entries.iter().map(text).collect()
    }

    #[test]
    fn a_task_continues_only_the_exchanges_of_its_own_scope() {
        let records = [
            exchange("alpha one", "a1", Some(scope("key-a"))),
            exchange("local", "l1", None),
            exchange("bravo", "b1", Some(scope("key-b"))),
            exchange("alpha two", "a2", Some(scope("key-a"))),
        ]
        .concat();
        let thread = thread_of(&records);
        let seen = |scope: Option<Scope>, local| {
            let (entries, withheld) =
                select(Some(&thread), &records, NODE, scope.as_ref(), local, None);
            (texts(&entries).join(" "), withheld)
        };
        assert_eq!(
            seen(Some(scope("key-a")), false),
            ("alpha one a1 alpha two a2".into(), 2)
        );
        assert_eq!(seen(Some(scope("key-b")), false), ("bravo b1".into(), 3));
        assert_eq!(seen(None, true), ("local l1".into(), 3));
        // A replaced key, or a preview with no settled key, shares nothing.
        assert_eq!(seen(Some(scope("key-a2")), false), (String::new(), 4));
        assert_eq!(seen(None, false), (String::new(), 4));
    }

    #[test]
    fn a_message_asked_again_after_no_answer_is_read_once() {
        let failed = |parts: Vec<Part>, scope: Option<Scope>| {
            let mut records = exchange("Until when?", "", scope);
            let end = records.len() - 1;
            records[end] = Record::End(Outcome::Open(Open::Interrupted));
            records[end - 1] = Record::Run(Entry::Assistant {
                parts,
                stop: StopReason::Error,
                usage: Usage::default(),
            });
            records
        };
        let seen = |tries: Vec<Vec<Record>>, again: Option<&str>| {
            let records = [vec![exchange("one", "r1", None)], tries].concat().concat();
            let thread = thread_of(&records);
            let (entries, withheld) = select(Some(&thread), &records, NODE, None, true, again);
            let mut said = Vec::new();
            for entry in &entries {
                match entry {
                    Entry::User { text, .. } => said.push(&text[..]),
                    Entry::Assistant { parts, .. } if parts.is_empty() => {}
                    reply => said.extend(texts(std::slice::from_ref(reply))),
                }
            }
            (said.join(" "), withheld)
        };
        let twice = || vec![failed(vec![], None), failed(vec![], Some(scope("key-a")))];
        let again = Some("Until when?");
        assert_eq!(seen(twice(), again), ("one r1".into(), 0));
        // Another message leaves it where it was.
        assert_eq!(seen(twice(), Some("Hm?")).1, 1);
        assert!(seen(twice(), None).0.contains("Until when?"));
        // A reply that broke off is part of the conversation.
        let broken = vec![failed(vec![Part::Text("Until".into())], None)];
        assert_eq!(seen(broken, again).0, "one r1 Until when? Until");
    }

    #[test]
    fn a_later_task_reads_what_became_of_a_preview_it_may_see() {
        let approval = Approval {
            call_id: "c1".into(),
            proposal: "p1".into(),
            target: "note:</decision>".into(),
            revision: 4,
        };
        let mut records = exchange("Move it.", "Previewed.", Some(scope("key-a")));
        let end = records.len() - 1;
        records[end] = Record::Parked(approval.clone());
        let preview = records.len() as u64;
        records.push(Record::End(Outcome::Open(Open::Awaiting(approval))));
        records.extend(exchange("What is it?", "One line.", Some(scope("key-a"))));
        let decided = |decision: &[Record]| {
            let mut records = records.clone();
            records.push(Record::Reopened { preview });
            records.extend_from_slice(decision);
            let thread = thread_of(&records);
            let seen = |scope: &Scope| {
                let (entries, _) = select(Some(&thread), &records, NODE, Some(scope), false, None);
                texts(&entries)
                    .into_iter()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            };
            assert!(seen(&scope("key-b")).is_empty(), "another account");
            let mut seen = seen(&scope("key-a"));
            assert_eq!(seen.len(), 5, "{seen:?}");
            seen.pop().unwrap()
        };
        let approved = Record::Decided { approved: true };
        let interrupted = Record::End(Outcome::Open(Open::Interrupted));
        let applied = Record::Committed(Commit::Done { revision: 5 });
        let note = decided(&[approved.clone(), applied, interrupted.clone()]);
        let facts = r#"{"current_revision":5,"outcome":"applied","previewed_revision":4,"target":"note:\u003c/decision>"}"#;
        assert!(
            note.starts_with(&format!("<decision>\n{facts}\n</decision>\n\n")),
            "{note}"
        );
        for (decision, outcome) in [
            (vec![Record::Decided { approved: false }], "declined"),
            (vec![approved.clone()], "unknown"),
            (
                vec![
                    approved.clone(),
                    Record::Committed(Commit::Stale { revision: 9 }),
                ],
                "outdated",
            ),
            (
                vec![
                    approved,
                    Record::Committed(Commit::Refused { code: "x".into() }),
                ],
                "refused",
            ),
        ] {
            let note = decided(&decision);
            assert!(
                note.contains(&format!(r#""outcome":"{outcome}""#)),
                "{note}"
            );
        }
    }

    #[test]
    fn a_task_continues_only_the_exchanges_of_its_own_profile() {
        let records = [
            exchange("plain", "p1", None),
            exchange("study one", "s1", Some(study(None))),
            exchange("remote study", "r1", Some(study(Some("key-a")))),
            exchange("remote plain", "r2", Some(scope("key-a"))),
            exchange("study two", "s2", Some(study(None))),
        ]
        .concat();
        let thread = thread_of(&records);
        let seen = |scope: Option<Scope>, local| {
            let (entries, withheld) =
                select(Some(&thread), &records, NODE, scope.as_ref(), local, None);
            (texts(&entries).join(" "), withheld)
        };
        assert_eq!(
            seen(Some(study(None)), true),
            ("study one s1 study two s2".into(), 3)
        );
        assert_eq!(seen(None, true), ("plain p1".into(), 4));
        assert_eq!(
            seen(Some(study(Some("key-a"))), false),
            ("remote study r1".into(), 4)
        );
        assert_eq!(
            seen(Some(scope("key-a")), false),
            ("remote plain r2".into(), 4)
        );
        // A preview with no settled key shares nothing, even its profile's
        // exchanges on this device.
        assert_eq!(seen(Some(study(None)), false), (String::new(), 5));
    }

    #[test]
    fn a_turn_removed_after_projection_stays_removed_and_a_crash_recovers() {
        let first = exchange("one", "r1", None);
        let records = [first.clone(), exchange("two", "r2", None)].concat();
        let seen = |thread: &Thread| {
            let (entries, withheld) = select(Some(thread), &records, NODE, None, true, None);
            assert_eq!(withheld, 0);
            texts(&entries).join(" ")
        };
        let mut thread = thread_of(&records);
        assert_eq!(seen(&thread), "one r1 two r2");
        thread.turns.remove(1);
        assert_eq!(seen(&thread), "two r2");

        // The second exchange was journaled, but the daemon stopped before
        // writing it to the thread.
        let mut crashed = thread_of(&first);
        assert_eq!(seen(&crashed), "one r1 two r2");
        crashed.projected = Some(records.len() as u64 + 1);
        assert_eq!(seen(&crashed), "one r1 two r2", "a count past the journal");
        crashed.projected = None;
        assert_eq!(seen(&crashed), "one r1 two r2", "a thread before counts");
    }
}
