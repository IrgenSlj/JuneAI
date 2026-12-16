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
//! A reply streams before its record commits, as one live item that holds
//! its text so far. That item has its own id, `n.live` for the reply that
//! would be record `n`, since the record may keep fewer parts or none: an
//! aborted reply keeps only its text and a failed one is not recorded. Its
//! events take the seqs between record `n - 1`'s and record `n`'s, with
//! the top bit of the low half set, and the last of them removes it just
//! before record `n` is projected.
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

    /// Records projected so far.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// The reply streaming as the next record, as its live item holding
    /// `text`, at its `change`th version (from 1).
    pub fn live(&self, change: u32, text: String) -> Event {
        let item = Item {
            id: self.live_id(),
            thread: self.thread.clone(),
            turn: self.turn.clone(),
            status: ItemStatus::Streaming,
            kind: ItemKind::AssistantText { text },
        };
        self.live_event(change, EventBody::Upsert { item })
    }

    /// `text` streamed onto the live item, at its `change`th version.
    pub fn append(&self, change: u32, text: String) -> Event {
        let item = self.live_id();
        self.live_event(change, EventBody::Append { item, text })
    }

    /// The reply a live event's `seq` belongs to, as the records before it,
    /// and that event's change. Other seqs, the removal's among them, give
    /// none.
    pub fn live_version(seq: u64) -> Option<(u64, u32)> {
        let low = u32::try_from(seq & u64::from(u32::MAX)).expect("the low half fits");
        let live = low >> 31 == 1 && low != u32::MAX;
        live.then_some((seq >> 32, low & u32::MAX >> 1))
    }

    /// Removes the live item; the next record replaces it.
    pub fn settle(&self) -> Event {
        Event {
            seq: Seq(self.records << 32 | u64::from(u32::MAX)),
            body: EventBody::Remove {
                item: self.live_id(),
            },
        }
    }

    fn live_id(&self) -> ItemId {
        ItemId(format!("{}.live", self.records + 1))
    }

    fn live_event(&self, change: u32, body: EventBody) -> Event {
        // A reply has far fewer than 2^31 versions; the top one is the
        // removal's.
        debug_assert!(change < u32::MAX >> 1);
        let low = 1 << 31 | change & u32::MAX >> 1;
        Event {
            seq: Seq(self.records << 32 | u64::from(low)),
            body,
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
