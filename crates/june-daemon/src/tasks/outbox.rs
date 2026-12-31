//! The person's decision on a held preview, over HTTP.

use std::path::PathBuf;
use std::sync::Arc;

use june_harness::task::{Open, Outcome, Record};
use june_runtime::outcome_code;
use serde_json::{Value, json};
use tokio::sync::watch;

use super::prepare::Start;
use super::{Reach, Running, not_opened};
use crate::added::{self, Again};
use crate::chat::{Chat, Limits};
use crate::own;
use crate::owner::{Conversation, Word};
use crate::vault;
use crate::web::HttpError;

/// Delivers the person's word on the preview `outbox` of conversation `id`
/// and answers with how its task ended. The client names the preview it
/// showed, so nobody approves another one unseen. An approval compiles the
/// task's node again first: when the node, the profile or the grants no
/// longer offer the tool, nothing is recorded and the preview still waits.
/// `arguments`, where the body has them, are the call's as the person changed
/// them: they must fit the tool as the model's had to, and only a call that
/// acts outside June has any (400).
/// A preview that no longer waits is gone (410); a conversation whose task
/// still runs is busy (409).
pub(crate) async fn decide(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    root: PathBuf,
    id: String,
    outbox: &str,
    body: &Value,
) -> Result<Value, HttpError> {
    let approved = body
        .get("approved")
        .and_then(Value::as_bool)
        .ok_or_else(|| HttpError::new(400, "approved must be true or false"))?;
    let changed = body.get("arguments").filter(|_| approved).cloned();
    let gone = || HttpError::new(410, "this change no longer waits for a decision");
    let reservation = chat.reserve_turn(&id)?;
    let (held_root, held_id) = (root.clone(), id.clone());
    let conversation = tokio::task::spawn_blocking(move || {
        let known = vault::journal_path(&held_root, &held_id).exists();
        known
            .then(|| Conversation::open(&held_root, &held_id))
            .transpose()
    })
    .await
    .map_err(HttpError::internal)?
    .map_err(not_opened)?
    .ok_or_else(|| HttpError::new(404, "no such conversation"))?;
    let held = conversation
        .held(outbox.parse().map_err(|_| gone())?)
        .ok_or_else(gone)?;

    let catalog = Arc::clone(&chat.catalog);
    let (conversation, held, word) = tokio::task::spawn_blocking(move || {
        let word = conversation.weigh(&held, approved, &catalog);
        (conversation, held, word)
    })
    .await
    .map_err(HttpError::internal)?;
    let answered = match word {
        Word::Unknown => {
            let outcome = Outcome::Open(Open::Unsettled(held.approval));
            return Ok(ended(&id, &outcome));
        }
        Word::Decline => None,
        Word::Apply => Some(None),
        Word::Answered(commit) => Some(Some(commit)),
    };
    let mut next = None;
    let release = match answered {
        None => None,
        Some(answered) => {
            let mut start = Start::decided(held.task(conversation.records())).ok_or_else(gone)?;
            start.may_search(&chat.config_dir).await;
            let (spec, _) = start
                .resolve(Some(&root), false, Limits::default(), &chat.catalog)
                .await?;
            let offered = own::offers(&spec.config.tools, &held.tool);
            if answered.is_none() && !offered {
                return Err(HttpError::new(
                    403,
                    format!("`{}` may not change anything now", held.tool),
                ));
            }
            // The same words once more are no change.
            let before: Option<Value> = serde_json::from_str(&held.approval.proposal).ok();
            let changed = changed.filter(|_| answered.is_none());
            let changed = changed.filter(|changed| before.as_ref() != Some(changed));
            if let Some(changed) = &changed {
                let fits = chat.catalog.fits(&held.tool, changed);
                fits.map_err(|why| HttpError::new(400, why))?;
            }
            if answered.is_none() && held.tool == own::web::SEARCH {
                let words = changed.as_ref().or(before.as_ref());
                let words = words.and_then(|asked| asked["words"].as_str());
                chat.search(&root, &id, words.unwrap_or_default()).await?;
                next = Some(june_protocol::FROM_THE_WEB);
            }
            if answered.is_none() && chat.catalog.reads_for_program(&held.tool) {
                let (host, call) = added::asked_out(&held.approval).ok_or_else(gone)?;
                chat.allow(&held.tool, &host).await?;
                let words = asked_in(&conversation.records()[..held.record as usize]);
                chat.again.put(&id, Again { call, words });
                next = Some(june_protocol::ASK_THERE);
            }
            let changed = changed.map(|changed| changed.to_string());
            Some((spec, answered, changed))
        }
    };

    // A closing daemon waits for the host's answer to be recorded.
    let (switch, _) = watch::channel(false);
    let steers = None;
    running.tasks().insert(id.clone(), Reach { switch, steers });
    let catalog = Arc::clone(&chat.catalog);
    tokio::task::spawn_blocking(move || {
        let mut conversation = conversation;
        let result = match release {
            None => conversation.decline(&held),
            Some((spec, answered, changed)) => {
                conversation.release(&held, spec, answered, changed, &catalog)
            }
        };
        running.end(&id);
        drop(conversation);
        drop(reservation);
        result.map(|outcome| ended(&id, &outcome))
    })
    .await
    .map_err(HttpError::internal)?
    .map(|mut told| {
        if let Some(next) = next {
            // What the client sends next, for the person: June reads what came,
            // or makes the call that waited.
            told["next"] = next.into();
        }
        told
    })
    .map_err(HttpError::internal)
}

/// The last message in `records` that the person wrote themselves.
fn asked_in(records: &[Record]) -> String {
    let asked = records.iter().rev().find_map(|record| match record {
        Record::Started { request, .. } => request
            .as_ref()
            .filter(|text| text.trim() != june_protocol::ASK_THERE),
        _ => None,
    });
    asked.cloned().unwrap_or_default()
}

fn ended(id: &str, outcome: &Outcome) -> Value {
    json!({ "thread": id, "outcome": outcome_code(outcome) })
}
