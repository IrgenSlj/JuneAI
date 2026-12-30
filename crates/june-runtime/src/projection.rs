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
//! A record that changes what the task is doing also gives a cue:
//! thinking from the start and between tool batches, working while tools
//! run, waiting on the person over a preview, then idle or an error code at
//! the end. Its seq has the low half `2^31 - 1`, after any item the record
//! may give and before the live reply that follows it.
//!
//! A preview that waits is a held item, whose outbox id is the number of
//! its record: the name a decision gives it. It stays through later tasks,
//! goes when the person decides, and comes back when June lost the host's
//! answer, since the person must look again. The eye rests only when no
//! preview waits. The result of the call that made it waits with it, and is
//! done only once the host has made the change.
//!
//! A reply that June withdrew goes again: the next one stands in its place.
//!
//! The person's message comes from the start record. The prompt June
//! composes for a run from it and the task's inputs is left out.

use std::collections::{BTreeMap, HashMap};

use june_agent::{Entry, Origin, Outcome as RunOutcome, Reason, ToolResult};
use june_harness::task::{Commit, Open, Outcome, Record};
use june_llm::{Failure, Part, StopReason};
use serde_json::json;

use crate::tools::{self, plain};
use june_protocol::{
    CallId, Cue, Event, EventBody, Item, ItemId, ItemKind, ItemStatus, OutboxId, ReleaseMode, Seq,
    ThreadId, TurnId, WaitingOn,
};

/// The low half of a record's cue seq.
const CUE: u64 = (1 << 31) - 1;

/// The projection of one conversation's journal, record by record.
pub struct Projection {
    thread: ThreadId,
    /// Records projected so far.
    records: u64,
    turn: Option<TurnId>,
    /// The last cue given.
    cue: Option<Cue>,
    /// Tool calls sent and not yet answered.
    running: usize,
    /// The model's last tool results with their tools, by call: a preview's
    /// is its summary.
    results: HashMap<String, (String, Item)>,
    /// June makes the next reply's calls itself.
    looks: bool,
    /// The items of the reply that the last record held, if it held one.
    said: Vec<ItemId>,
    /// The previews whose tasks may still need the person, by record.
    held: BTreeMap<u64, Held>,
    /// The preview of the task that runs or that a decision carries on.
    current: u64,
}

struct Held {
    item: Item,
    /// The result of the call that made the preview.
    result: Option<Item>,
    /// Whether clients hold the item now.
    shown: bool,
}

impl Held {
    /// The person changed the call to `proposal`: what waits is that now, and
    /// the call's result tells both.
    fn change(&mut self, proposal: &str) {
        let ItemKind::Held {
            summary, arguments, ..
        } = &mut self.item.kind
        else {
            return;
        };
        let (Some(old), Ok(new)) = (arguments.as_ref(), serde_json::from_str(proposal)) else {
            return;
        };
        if let Some(ItemKind::ToolResult { details, .. }) =
            self.result.as_mut().map(|result| &mut result.kind)
        {
            *details = Some(json!({ "said": tools::changed(old, &new) }));
        }
        // Its first line names the tool.
        let tool = summary.lines().next().unwrap_or_default();
        *summary = tools::with_arguments(tool.to_owned(), &new);
        *arguments = Some(new);
    }

    /// The call's result again, now with `status`.
    fn result(&self, status: ItemStatus) -> Option<EventBody> {
        let item = self.result.clone()?;
        Some(EventBody::Upsert {
            item: Item { status, ..item },
        })
    }
}

impl Projection {
    pub fn new(thread: ThreadId) -> Self {
        Self {
            thread,
            records: 0,
            turn: None,
            cue: None,
            running: 0,
            results: HashMap::new(),
            looks: false,
            said: Vec::new(),
            held: BTreeMap::new(),
            current: 0,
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
        let said = std::mem::take(&mut self.said);
        let mut bodies = Vec::new();
        if matches!(record, Record::Run(Entry::Withdrawn)) {
            bodies.extend(said.into_iter().map(|item| EventBody::Remove { item }));
        }
        let replies = matches!(record, Record::Run(Entry::Assistant { .. }));
        let own = replies && std::mem::take(&mut self.looks);
        for (k, (status, mut kind)) in items(record).into_iter().enumerate() {
            if let ItemKind::ToolCall { own: june, .. } = &mut kind {
                *june |= own;
            }
            let item = self.item(format!("{n}.{k}"), status, kind);
            if let Record::Run(Entry::Result { call_id, name, .. }) = record {
                let result = (name.clone(), item.clone());
                self.results.insert(call_id.clone(), result);
            }
            if replies {
                self.said.push(item.id.clone());
            }
            bodies.push(EventBody::Upsert { item });
        }
        self.outbox(record, &mut bodies);
        for (k, body) in (0u64..).zip(bodies) {
            let seq = Seq(n << 32 | k);
            out.push(Event { seq, body });
        }
        let changed = self.cue_after(record);
        if let Some(cue) = changed.filter(|cue| self.cue.as_ref() != Some(cue)) {
            self.cue = Some(cue.clone());
            out.push(Event {
                seq: Seq(n << 32 | CUE),
                body: EventBody::Cue { cue },
            });
        }
    }

    fn item(&self, id: String, status: ItemStatus, kind: ItemKind) -> Item {
        Item {
            id: ItemId(id),
            thread: self.thread.clone(),
            turn: self.turn.clone(),
            status,
            kind,
        }
    }

    /// What `record` does to the held items.
    fn outbox(&mut self, record: &Record, out: &mut Vec<EventBody>) {
        match record {
            Record::Parked(approval) => {
                let n = self.records;
                let (tool, result) = self.results.remove(&approval.call_id).unzip();
                let summary = match result.as_ref().map(|result: &Item| &result.kind) {
                    Some(ItemKind::ToolResult { text, .. }) => text.clone(),
                    _ => approval.target.clone(),
                };
                let arguments = tool.and_then(|tool| tools::waiting(&tool, approval));
                let kind = ItemKind::Held {
                    outbox: OutboxId(n.to_string()),
                    summary,
                    release: ReleaseMode::Approve,
                    arguments,
                };
                let item = self.item(format!("{n}.0"), ItemStatus::Done, kind);
                out.push(EventBody::Upsert { item: item.clone() });
                let held = Held {
                    item,
                    result,
                    shown: true,
                };
                out.extend(held.result(ItemStatus::Waiting));
                self.held.insert(n, held);
                self.current = n;
            }
            Record::Changed { proposal } => {
                if let Some(held) = self.held.get_mut(&self.current) {
                    held.change(proposal);
                    let item = held.item.clone();
                    out.extend(held.shown.then_some(EventBody::Upsert { item }));
                }
            }
            Record::Decided { approved } => {
                if let Some(held) = self.held.get_mut(&self.current).filter(|held| held.shown) {
                    held.shown = false;
                    let item = held.item.id.clone();
                    out.push(EventBody::Remove { item });
                    if *approved {
                        out.extend(held.result(ItemStatus::Streaming));
                    }
                }
            }
            Record::End(Outcome::Open(Open::Unsettled(_))) => {
                if let Some(held) = self.held.get_mut(&self.current).filter(|held| !held.shown) {
                    held.shown = true;
                    let item = held.item.clone();
                    out.push(EventBody::Upsert { item });
                    out.extend(held.result(ItemStatus::Waiting));
                }
            }
            Record::End(Outcome::Open(Open::Awaiting(_))) => {}
            Record::Started { loaded, .. } => {
                self.looks = loaded.as_ref().is_some_and(|loaded| loaded.looks);
                self.results.clear();
                self.current = 0;
            }
            Record::Reopened { preview } => self.current = *preview,
            // The host answered, or the task ended without its decision.
            Record::Committed(_) | Record::End(_) => {
                let Some(held) = self.held.remove(&self.current) else {
                    return;
                };
                out.extend(held.result(match record {
                    Record::Committed(Commit::Done { .. }) => ItemStatus::Done,
                    _ => ItemStatus::Dropped,
                }));
                if held.shown {
                    out.push(EventBody::Remove { item: held.item.id });
                }
            }
            _ => {}
        }
    }

    /// What the task is doing once `record` is committed, if the record
    /// says.
    fn cue_after(&mut self, record: &Record) -> Option<Cue> {
        let working = |running: usize| Cue::Working {
            tools: u16::try_from(running).unwrap_or(u16::MAX),
        };
        match record {
            Record::Started { .. } => {
                self.running = 0;
                Some(Cue::Thinking)
            }
            Record::Dispatched { calls, .. } => {
                self.running += calls.len();
                Some(working(self.running))
            }
            Record::Run(Entry::Assistant { parts, .. }) => {
                let calls = parts
                    .iter()
                    .filter(|part| matches!(part, Part::ToolCall { .. }));
                self.running = calls.count();
                (self.running > 0).then(|| working(self.running))
            }
            Record::Result { .. } | Record::Run(Entry::Result { .. }) => {
                self.running = self.running.saturating_sub(1);
                Some(match self.running {
                    0 => Cue::Thinking,
                    running => working(running),
                })
            }
            Record::Parked(_) => Some(Cue::Waiting {
                on: WaitingOn::Person,
            }),
            Record::Decided { .. } => Some(Cue::Thinking),
            Record::Checked { passed: true, .. } => Some(Cue::Passed),
            Record::End(outcome) => {
                self.running = 0;
                let waits = self.held.values().any(|held| held.shown);
                Some(match ended(outcome) {
                    Cue::Idle if waits => Cue::Waiting {
                        on: WaitingOn::Person,
                    },
                    cue => cue,
                })
            }
            _ => None,
        }
    }
}

/// The cue a task's outcome leaves. A task the person stopped or declined
/// is settled and a preview still waits for them; any other open end is an
/// error with the reason's code.
fn ended(outcome: &Outcome) -> Cue {
    match outcome {
        Outcome::Complete
        | Outcome::Silent
        | Outcome::Open(Open::Aborted | Open::Declined | Open::Run(RunOutcome::Aborted)) => {
            Cue::Idle
        }
        Outcome::Open(Open::Awaiting(_)) => Cue::Waiting {
            on: WaitingOn::Person,
        },
        Outcome::Open(_) => Cue::Error {
            code: outcome_code(outcome).into(),
        },
    }
}

/// The word clients read for how a task ended.
pub fn outcome_code(outcome: &Outcome) -> &'static str {
    let open = match outcome {
        Outcome::Complete => return "complete",
        Outcome::Silent => return "silent",
        Outcome::Open(open) => open,
    };
    match open {
        Open::Aborted | Open::Run(RunOutcome::Aborted) => "aborted",
        Open::Declined => "declined",
        Open::Checks(_) => "checks",
        Open::Missing { .. } => "missing",
        Open::NotArray { .. } => "not_array",
        Open::Invalid { .. } => "invalid",
        Open::Failed { .. } => "tool_failed",
        Open::EmptyPrompt => "empty_prompt",
        Open::Run(RunOutcome::Answered | RunOutcome::Terminated) => "run_ended",
        Open::Run(RunOutcome::Cut) => "cut",
        Open::Run(RunOutcome::Refused) => "model_refused",
        Open::Run(RunOutcome::Failed(Failure::Empty)) => "empty_answer",
        Open::Run(RunOutcome::Failed(_)) => "model_failed",
        Open::Run(RunOutcome::Budget) | Open::Budget(_) => "budget",
        Open::Run(RunOutcome::Oversized) => "oversized",
        Open::Unmetered => "unmetered",
        Open::Run(RunOutcome::Interrupted) | Open::Interrupted => "interrupted",
        Open::Awaiting(_) => "awaiting",
        Open::Unsettled(_) => "unsettled",
        Open::Stale { .. } => "stale",
        Open::Refused { .. } => "commit_refused",
    }
}

fn items(record: &Record) -> Vec<(ItemStatus, ItemKind)> {
    let done = |kind| vec![(ItemStatus::Done, kind)];
    match record {
        Record::Started {
            prompt_id,
            request,
            loaded,
            ..
        } => {
            let said = request.clone().map(|text| ItemKind::UserText { text });
            let rules = loaded.as_ref().map(|loaded| ItemKind::RunSpec {
                prompt_id: prompt_id.as_str().to_owned(),
                nodes: loaded.nodes.clone(),
                eager: loaded.tools.clone(),
                deferred: Vec::new(),
            });
            let kinds = said.into_iter().chain(rules);
            kinds.map(|kind| (ItemStatus::Done, kind)).collect()
        }
        Record::Dispatched { calls, .. } => calls
            .iter()
            .map(|call| {
                (
                    ItemStatus::Done,
                    tool_call(&call.id, &call.name, &call.arguments, true),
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
            Entry::Refuted { text } => done(ItemKind::Notice {
                code: "refuted".into(),
                text: text.clone(),
            }),
            Entry::End(RunOutcome::Failed(Failure::Provider(why) | Failure::Malformed(why))) => {
                done(ItemKind::Notice {
                    code: "failure".into(),
                    text: format!("What went wrong: {}", short(why)),
                })
            }
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// The words of another program, as one line that a card can hold.
fn short(why: &str) -> String {
    const MOST: usize = 300;
    let line = why.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut line = plain(&line);
    if let Some((end, _)) = line.char_indices().nth(MOST) {
        line.truncate(end);
        line.push('…');
    }
    line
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
        } => tool_call(id, name, arguments, false),
    }
}

fn tool_call(id: &str, name: &str, arguments: &serde_json::Value, own: bool) -> ItemKind {
    ItemKind::ToolCall {
        call: CallId::from(id),
        name: name.to_owned(),
        arguments: arguments.clone(),
        own,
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
