//! Entries to a provider request, and its size.

use std::collections::BTreeSet;

use june_llm::{Input as Wire, Part, Request};

use crate::entry::Entry;
use crate::run::Config;
use crate::text;

/// Bytes per token in [`estimate`]: low, so the estimate errs high.
const BYTES_PER_TOKEN: usize = 3;

/// The request for the next model call. Each assistant reply with calls is
/// followed by its results in call order; results that match no call of
/// that reply are dropped, and a cleared result's body is replaced.
pub fn build_request(config: &Config, entries: &[Entry]) -> Request {
    let cleared = cleared(entries);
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
                        let content = if cleared.contains(id.as_str()) {
                            text::CLEARED
                        } else {
                            &result.content
                        };
                        messages.push(Wire::ToolResult {
                            call_id: id.clone(),
                            name: name.clone(),
                            content: content.to_owned(),
                            is_error: result.is_error,
                        });
                    }
                }
            }
            Entry::Dispatched { .. }
            | Entry::Result { .. }
            | Entry::Cleared { .. }
            | Entry::End(_) => {}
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

/// The ids of every cleared result.
pub(crate) fn cleared(entries: &[Entry]) -> BTreeSet<&str> {
    entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Cleared { call_ids } => Some(call_ids),
            _ => None,
        })
        .flatten()
        .map(String::as_str)
        .collect()
}

/// June's estimate of the tokens `request` takes, from its bytes. It errs
/// high until each profile has a measured ratio.
pub fn estimate(request: &Request) -> u32 {
    let parts = |parts: &[Part]| -> usize {
        parts
            .iter()
            .map(|part| match part {
                Part::Text(text) | Part::RedactedThinking(text) => text.len(),
                Part::Thinking { text, signature } => {
                    text.len() + signature.as_ref().map_or(0, String::len)
                }
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } => id.len() + name.len() + arguments.to_string().len(),
            })
            .sum()
    };
    let messages: usize = request
        .messages
        .iter()
        .map(|message| match message {
            Wire::User(text) => text.len(),
            Wire::Assistant(content) => parts(content),
            Wire::ToolResult {
                call_id,
                name,
                content,
                ..
            } => call_id.len() + name.len() + content.len(),
        })
        .sum();
    let tools: usize = request
        .tools
        .iter()
        .map(|tool| tool.name.len() + tool.description.len() + tool.parameters.to_string().len())
        .sum();
    let system = request.system.as_ref().map_or(0, String::len);
    tokens(system + messages + tools)
}

/// Tokens for `bytes`, rounded up.
pub(crate) fn tokens(bytes: usize) -> u32 {
    u32::try_from(bytes.div_ceil(BYTES_PER_TOKEN)).unwrap_or(u32::MAX)
}
