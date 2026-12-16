//! What a client sees of a conversation. Each committed journal record
//! becomes protocol events, and a client that applies them holds the
//! conversation's items.
//!
//! Events and items are anchored to the record that made them. Record `n`,
//! counted from 1, gives its item `k` the id `n.k` and its event the seq
//! `n << 32 | k`; a record holds far fewer than 2^32 items. A turn's id is
//! its start record's number. So projecting a prefix of a journal gives a
//! prefix of its events, a client resuming after a seq misses nothing, and
//! a later rule that projects more kinds of record moves no id or seq a
//! client already holds.
//!
//! The person's message comes from the start record. The prompt June
//! composes for a run from it and the task's inputs is left out.

use june_agent::{Entry, Origin, Reason, ToolResult};
use june_harness::task::Record;
use june_llm::{Part, StopReason};
use june_protocol::{
    CallId, Event, EventBody, Item, ItemId, ItemKind, ItemStatus, Seq, ThreadId, TurnId,
};

/// The projection of one conversation's journal, record by record.
pub struct Projection {
    thread: ThreadId,
    /// Records projected so far.
    records: u64,
    turn: Option<TurnId>,
}

impl Projection {
    pub fn new(thread: ThreadId) -> Self {
        Self {
            thread,
            records: 0,
            turn: None,
        }
    }

    /// Projects the journal's next committed record.
    pub fn record(&mut self, record: &Record, out: &mut Vec<Event>) {
        self.records += 1;
        let n = self.records;
        if matches!(record, Record::Started { .. }) {
            self.turn = Some(TurnId(n.to_string()));
        }
        for (k, (status, kind)) in (0u64..).zip(items(record)) {
            let item = Item {
                id: ItemId(format!("{n}.{k}")),
                thread: self.thread.clone(),
                turn: self.turn.clone(),
                status,
                kind,
            };
            out.push(Event {
                seq: Seq(n << 32 | k),
                body: EventBody::Upsert { item },
            });
        }
    }
}

fn items(record: &Record) -> Vec<(ItemStatus, ItemKind)> {
    let done = |kind| vec![(ItemStatus::Done, kind)];
    match record {
        Record::Started {
            request: Some(text),
            ..
        } => done(ItemKind::UserText { text: text.clone() }),
        Record::Dispatched { calls, .. } => calls
            .iter()
            .map(|call| {
                (
                    ItemStatus::Done,
                    tool_call(&call.id, &call.name, &call.arguments),
                )
            })
            .collect(),
        Record::Result {
            call_id,
            result,
            reason,
        } => vec![tool_result(call_id, result, *reason)],
        Record::Run(entry) => match entry {
            Entry::User {
                text,
                origin: Origin::Steer | Origin::FollowUp,
            } => done(ItemKind::UserText { text: text.clone() }),
            Entry::Assistant { parts, stop, .. } => {
                let status = match stop {
                    StopReason::Stop | StopReason::Length | StopReason::ToolUse => ItemStatus::Done,
                    StopReason::Refusal | StopReason::Error => ItemStatus::Failed,
                    StopReason::Aborted => ItemStatus::Interrupted,
                };
                parts.iter().map(|part| (status, reply(part))).collect()
            }
            Entry::Result {
                call_id,
                result,
                reason,
                ..
            } => vec![tool_result(call_id, result, *reason)],
            Entry::Summary { text, .. } => done(ItemKind::Notice {
                code: "summary".into(),
                text: text.clone(),
            }),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn reply(part: &Part) -> ItemKind {
    match part {
        Part::Text(text) => ItemKind::AssistantText { text: text.clone() },
        Part::Thinking { text, .. } => ItemKind::Thinking {
            text: Some(text.clone()).filter(|text| !text.is_empty()),
        },
        Part::RedactedThinking(_) => ItemKind::Thinking { text: None },
        Part::ToolCall {
            id,
            name,
            arguments,
            ..
        } => tool_call(id, name, arguments),
    }
}

fn tool_call(id: &str, name: &str, arguments: &serde_json::Value) -> ItemKind {
    ItemKind::ToolCall {
        call: CallId::from(id),
        name: name.to_owned(),
        arguments: arguments.clone(),
    }
}

/// A tool's own result is done; one June wrote is failed when the call
/// never ran and interrupted when June stopped it.
fn tool_result(
    call_id: &str,
    result: &ToolResult,
    reason: Option<Reason>,
) -> (ItemStatus, ItemKind) {
    let status = match reason {
        None => ItemStatus::Done,
        Some(Reason::Rejected | Reason::NotRun) => ItemStatus::Failed,
        Some(Reason::Aborted | Reason::Interrupted) => ItemStatus::Interrupted,
    };
    let kind = ItemKind::ToolResult {
        call: CallId::from(call_id),
        text: result.content.clone(),
        is_error: result.is_error,
        details: result.details.clone(),
    };
    (status, kind)
}
