use june_agent::{Entry, Origin};
use june_core::{Role, Turn};
use june_llm::{Part, StopReason, Usage};

use serde_json::json;

use super::run::data;
use super::{Approval, Commit, Record};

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

/// What the model reads after a decision on one of its previews.
const DECIDED: &str = "The person decided on a change you previewed earlier. Only `applied` \
means that it is in place. After `unknown`, June cannot tell; otherwise nothing was changed.";

/// The same, when they changed it first.
const CHANGED: &str = " The person changed it first: what is in place is `changed`, not what you \
wrote.";

/// What became of the preview `approval`, for the tasks that continue the
/// conversation: its own result still says that it waits. `records` are the
/// decision's, from its `Reopened`. The host's names in it are data.
pub fn decision(approval: &Approval, records: &[Record]) -> Entry {
    let host = records.iter().find_map(|record| match record {
        Record::Committed(commit) => Some(commit),
        _ => None,
    });
    let declined = records.contains(&Record::Decided { approved: false });
    let (outcome, revision) = match host {
        Some(Commit::Done { revision }) => ("applied", *revision),
        Some(Commit::Stale { revision }) => ("outdated", *revision),
        Some(Commit::Refused { .. }) => ("refused", approval.revision),
        None if declined => ("declined", approval.revision),
        None => ("unknown", approval.revision),
    };
    let changed = records.iter().find_map(|record| match record {
        Record::Changed { proposal } if outcome == "applied" => Some(proposal),
        _ => None,
    });
    let mut facts = json!({
        "target": approval.target,
        "previewed_revision": approval.revision,
        "current_revision": revision,
        "outcome": outcome,
    });
    let mut told = DECIDED.to_owned();
    if let Some(changed) = changed {
        facts["changed"] = changed.as_str().into();
        told.push_str(CHANGED);
    }
    Entry::User {
        text: format!("{}\n\n{told}", data("decision", &facts)),
        origin: Origin::Prompt,
    }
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
