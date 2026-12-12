//! Closing a run that never ended.

use june_llm::Part;

use crate::entry::{Entry, Outcome, Reason, ToolResult};
use crate::text;

/// The entries that close an unfinished last run; empty when it is closed.
///
/// A call with a dispatch entry and no result is `Interrupted`; one without
/// a dispatch entry is `NotRun`. Nothing calls a tool or a model.
pub fn resume(entries: &[Entry]) -> Vec<Entry> {
    let start = entries
        .iter()
        .rposition(|entry| matches!(entry, Entry::End(_)))
        .map_or(0, |index| index + 1);
    let open = &entries[start..];
    if open.is_empty() {
        return Vec::new();
    }
    let mut closing = Vec::new();
    for entry in open {
        let Entry::Assistant { parts, .. } = entry else {
            continue;
        };
        for part in parts {
            let Part::ToolCall { id, name, .. } = part else {
                continue;
            };
            let has_result = open
                .iter()
                .any(|other| matches!(other, Entry::Result { call_id, .. } if call_id == id));
            if has_result {
                continue;
            }
            let dispatched = open.iter().any(
                |other| matches!(other, Entry::Dispatched { call_ids } if call_ids.contains(id)),
            );
            let (content, reason) = if dispatched {
                (text::INTERRUPTED, Reason::Interrupted)
            } else {
                (text::NOT_RUN_RESUME, Reason::NotRun)
            };
            closing.push(Entry::Result {
                call_id: id.clone(),
                name: name.clone(),
                result: ToolResult::error(content),
                reason: Some(reason),
            });
        }
    }
    closing.push(Entry::End(Outcome::Interrupted));
    closing
}
