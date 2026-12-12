//! Entries to a provider request.

use june_llm::{Input as Wire, Part, Request};

use crate::entry::Entry;
use crate::run::Config;

/// The request for the next model call. Each assistant reply with calls is
/// followed by its results in call order; results that match no call of
/// that reply are dropped.
pub fn build_request(config: &Config, entries: &[Entry]) -> Request {
    let mut messages = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        match entry {
            Entry::User { text, .. } => messages.push(Wire::User(text.clone())),
            Entry::Assistant { parts, .. } => {
                if parts.is_empty() {
                    continue;
                }
                messages.push(Wire::Assistant(parts.clone()));
                let tail = entries[index + 1..]
                    .iter()
                    .take_while(|next| {
                        !matches!(
                            next,
                            Entry::User { .. } | Entry::Assistant { .. } | Entry::End(_)
                        )
                    })
                    .collect::<Vec<_>>();
                for part in parts {
                    let Part::ToolCall { id, .. } = part else {
                        continue;
                    };
                    let found = tail.iter().find_map(|next| match next {
                        Entry::Result {
                            call_id,
                            name,
                            result,
                            ..
                        } if call_id == id => Some((name, result)),
                        _ => None,
                    });
                    if let Some((name, result)) = found {
                        messages.push(Wire::ToolResult {
                            call_id: id.clone(),
                            name: name.clone(),
                            content: result.content.clone(),
                            is_error: result.is_error,
                        });
                    }
                }
            }
            Entry::Dispatched { .. } | Entry::Result { .. } | Entry::End(_) => {}
        }
    }
    Request {
        model: config.model.clone(),
        system: config.system.clone(),
        messages,
        tools: config
            .tools
            .iter()
            .map(|tool| tool.spec().clone())
            .collect(),
        max_tokens: config.max_tokens,
    }
}
