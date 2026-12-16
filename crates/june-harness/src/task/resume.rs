use std::collections::BTreeSet;

use june_agent::{Entry, Reason, ToolResult, text};

use super::{Open, Outcome, Record};

/// The records that close an unfinished last task; empty when it is
/// closed. A dispatched data call without a result is `Interrupted`; the
/// model step's run closes as [`june_agent::resume`] closes it. Nothing
/// calls a tool or a model.
pub fn resume(records: &[Record]) -> Vec<Record> {
    let start = records
        .iter()
        .rposition(|record| matches!(record, Record::End(_)))
        .map_or(0, |index| index + 1);
    let open = &records[start..];
    if open.is_empty() {
        return Vec::new();
    }
    if let Some(Record::Parked(approval)) = open.last() {
        return vec![Record::End(Outcome::Open(Open::Awaiting(approval.clone())))];
    }
    let finished: BTreeSet<&str> = open
        .iter()
        .filter_map(|record| match record {
            Record::Result { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    let mut closing = Vec::new();
    for record in open {
        let Record::Dispatched { calls, .. } = record else {
            continue;
        };
        for call in calls.iter().filter(|c| !finished.contains(c.id.as_str())) {
            closing.push(Record::Result {
                call_id: call.id.clone(),
                result: ToolResult::error(text::INTERRUPTED),
                reason: Some(Reason::Interrupted),
            });
        }
    }
    let entries: Vec<Entry> = open
        .iter()
        .filter_map(|record| match record {
            Record::Run(entry) => Some(entry.clone()),
            _ => None,
        })
        .collect();
    closing.extend(june_agent::resume(&entries).into_iter().map(Record::Run));
    closing.push(Record::End(Outcome::Open(Open::Interrupted)));
    closing
}
