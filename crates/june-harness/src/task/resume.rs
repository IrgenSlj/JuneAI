use std::collections::BTreeSet;

use june_agent::{Entry, Reason, ToolResult, text};

use super::{Approval, Held, Open, Outcome, Record, held};

/// The records that close an unfinished last task; empty when it is
/// closed. A dispatched data call without a result is `Interrupted`; the
/// model step's run closes as [`june_agent::resume`] closes it. A preview
/// stays awaiting, and an approved one whose host never answered is
/// `Unsettled`. Nothing calls a tool, a host or a model.
pub fn resume(records: &[Record]) -> Vec<Record> {
    let start = records
        .iter()
        .rposition(|record| matches!(record, Record::End(_)))
        .map_or(0, |index| index + 1);
    let open = &records[start..];
    if open.is_empty() {
        return Vec::new();
    }
    let waited = match open.last() {
        Some(Record::Parked(approval)) => Some(Open::Awaiting(approval.clone())),
        Some(Record::Decided { approved: false }) => Some(Open::Declined),
        Some(Record::Decided { approved: true }) => previewed(open, records).map(Open::Unsettled),
        // The decision itself was lost, so the preview waits as it did.
        Some(Record::Reopened { preview }) => held(&records[..start])
            .into_iter()
            .find(|held| held.record == *preview)
            .map(
                |Held {
                     approval,
                     unsettled,
                     ..
                 }| match unsettled {
                    true => Open::Unsettled(approval),
                    false => Open::Awaiting(approval),
                },
            ),
        _ => None,
    };
    if let Some(open) = waited {
        return vec![Record::End(Outcome::Open(open))];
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

/// The preview that the task `open` decides: the one it reopened, or else
/// its own.
fn previewed(open: &[Record], records: &[Record]) -> Option<Approval> {
    let reopened = open.iter().find_map(|record| match record {
        Record::Reopened { preview } => usize::try_from(*preview).ok()?.checked_sub(1),
        _ => None,
    });
    let own = || open.iter().rfind(|r| matches!(r, Record::Parked(_)));
    match reopened.map_or_else(own, |index| records.get(index))? {
        Record::Parked(approval) => Some(approval.clone()),
        _ => None,
    }
}
