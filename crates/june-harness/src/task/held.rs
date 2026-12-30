//! A preview that waits for the person's decision, found again in the
//! journal, and the task that carries it on.
//!
//! The owner lets go of a parked task, so every decision comes through here,
//! whether June restarted meanwhile or not.

use std::collections::BTreeMap;

use june_agent::{Entry, ToolResult};
use june_llm::Protocol;
use serde_json::Value;

use crate::node::RunSpec;
use crate::node::spec::{Step, ToolStep};

use super::{Approval, Meter, Open, Outcome, Pricing, Record, State, Task, run};

/// A preview that waits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Held {
    /// The number of its `Parked` record, counted from 1: its name in the
    /// conversation.
    pub record: u64,
    /// The number of its task's `Started` record.
    started: u64,
    pub approval: Approval,
    /// The tool that made the preview.
    pub tool: String,
    /// The person approved it, and June stopped before the host's answer
    /// was recorded. The host may have applied it.
    pub unsettled: bool,
}

impl Held {
    /// The records of its task, from the start to the preview.
    pub fn task<'a>(&self, records: &'a [Record]) -> &'a [Record] {
        let index = |n: u64| usize::try_from(n).expect("a record number fits usize");
        &records[index(self.started) - 1..index(self.record)]
    }
}

/// The previews of a conversation that wait, oldest first. Later tasks
/// leave them waiting: the person may ask about a change before deciding,
/// and the host refuses it once its target moved. `records` must be closed
/// (see [`resume`](super::resume)).
pub fn held(records: &[Record]) -> Vec<Held> {
    let mut waiting = BTreeMap::new();
    let mut tools = BTreeMap::new();
    let mut started = 0;
    // The preview of the task that runs, or that a decision carries on.
    let mut current: Option<Held> = None;
    for (n, record) in (1..).zip(records) {
        match record {
            Record::Started { .. } => {
                started = n;
                current = None;
                tools.clear();
            }
            Record::Run(Entry::Result { call_id, name, .. }) => {
                tools.insert(call_id, name);
            }
            Record::Parked(approval) => {
                current = tools.get(&approval.call_id).map(|tool| Held {
                    record: n,
                    started,
                    approval: approval.clone(),
                    tool: (*tool).clone(),
                    unsettled: false,
                });
            }
            Record::Reopened { preview } => current = waiting.remove(preview),
            Record::Changed { proposal } => {
                if let Some(held) = &mut current {
                    held.approval.proposal.clone_from(proposal);
                }
            }
            Record::End(Outcome::Open(open @ (Open::Awaiting(_) | Open::Unsettled(_)))) => {
                if let Some(mut held) = current.take() {
                    held.unsettled |= matches!(open, Open::Unsettled(_));
                    waiting.insert(held.record, held);
                }
            }
            Record::End(_) => current = None,
            _ => {}
        }
    }
    waiting.into_values().collect()
}

impl Task {
    /// The task whose preview `held` is, from the journal `records` it was
    /// found in, compiled again as `spec`. It
    /// takes `Decided`, or with `committing` the host's `Committed`, and goes
    /// on to the checks with the answer and the bindings it had. It sends no
    /// model request: the person who decides is there to ask again, so a
    /// target that changed meanwhile ends it stale.
    pub fn reopen(
        spec: RunSpec,
        records: &[Record],
        held: &Held,
        committing: bool,
    ) -> Option<Self> {
        let approval = held.approval.clone();
        let records = held.task(records);
        let Some(Record::Started {
            variables, request, ..
        }) = records.first()
        else {
            return None;
        };
        let entries: Vec<Entry> = records
            .iter()
            .filter_map(|record| match record {
                Record::Run(entry) => Some(entry.clone()),
                _ => None,
            })
            .collect();
        let answer = run::answer(&entries);
        let free = Meter {
            protocol: Protocol::OpenAiCompatible,
            price: Pricing::Free,
        };
        let mut task = Self::new(spec, free);
        task.variables = variables.clone();
        task.request = request.clone();
        task.bindings = bindings(&task.spec.steps, records);
        task.next = task.spec.steps.len();
        task.reinspected = true;
        task.reopened = Some(held.record);
        task.state = if committing {
            State::Committing {
                approval,
                answer,
                aborting: false,
            }
        } else {
            State::Parked { approval, answer }
        };
        Some(task)
    }
}

/// What the data steps bound, read back from their results.
fn bindings(steps: &[Step], records: &[Record]) -> BTreeMap<String, Value> {
    let results: BTreeMap<&str, &ToolResult> = records
        .iter()
        .filter_map(|record| match record {
            Record::Result {
                call_id, result, ..
            } => Some((call_id.as_str(), result)),
            _ => None,
        })
        .collect();
    let mut bindings = BTreeMap::new();
    for step in steps {
        let Step::Tool(tool) = step else { continue };
        let Some(name) = &tool.bind else { continue };
        let found = records
            .iter()
            .filter_map(|record| match record {
                Record::Dispatched { step, calls } if *step == tool.id => Some(calls),
                _ => None,
            })
            .flatten()
            .filter_map(|call| results.get(call.id.as_str()).copied().cloned());
        bindings.insert(name.clone(), bound(tool, found));
    }
    bindings
}

/// The value a step binds from its calls' results, in item order: each
/// result's structured value, or else its text.
pub(super) fn bound(tool: &ToolStep, results: impl Iterator<Item = ToolResult>) -> Value {
    let mut values = results.map(|r| r.structured.unwrap_or(Value::String(r.content)));
    match tool.for_each {
        Some(_) => Value::Array(values.collect()),
        None => values.next().unwrap_or(Value::Null),
    }
}
