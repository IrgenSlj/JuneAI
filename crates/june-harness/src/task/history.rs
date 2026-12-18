use june_agent::Entry;

use super::Record;

/// The run entries of the earlier tasks on node `target`, in journal order:
/// what a task that continues the conversation starts from. `records` must
/// be closed (see [`resume`](super::resume)). Tasks on other nodes are left
/// out. A target match does not establish that earlier tools, sources or
/// destinations are still permitted. The caller must handle scope changes.
pub fn history(records: &[Record], target: &str) -> Vec<Entry> {
    let mut on = false;
    let mut entries = Vec::new();
    for record in records {
        match record {
            Record::Started { target: node, .. } => on = node == target,
            Record::Run(entry) if on => entries.push(entry.clone()),
            _ => {}
        }
    }
    entries
}
