use june_agent::{Entry, Origin};
use june_core::{Role, Turn};
use june_llm::{Part, StopReason, Usage};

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

/// Reuse plain conversation text from a caller-selected Markdown turns.
/// A historical system or tool turn confers no instruction or tool result.
pub fn text_history<'a>(turns: impl IntoIterator<Item = &'a Turn>) -> Vec<Entry> {
    turns
        .into_iter()
        .filter_map(|turn| match turn.role {
            Role::User => Some(Entry::User {
                text: turn.text.clone(),
                origin: Origin::Prompt,
            }),
            Role::Assistant => Some(Entry::Assistant {
                parts: vec![Part::Text(turn.text.clone())],
                stop: StopReason::Stop,
                usage: Usage::default(),
            }),
            Role::System | Role::Tool => None,
        })
        .collect()
}
