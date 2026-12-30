//! Entries to a provider request, and its size.

use std::collections::BTreeSet;

use june_llm::{Input as Wire, Part, Request};

use crate::entry::Entry;
use crate::text;
use crate::tool::ToolDef;

/// Bytes per token in [`estimate`]: low, so the estimate errs high.
const BYTES_PER_TOKEN: usize = 3;

/// What a run needs from its host.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub model: String,
    pub system: Option<String>,
    pub tools: Vec<ToolDef>,
    pub max_tokens: Option<u32>,
    pub disable_thinking: bool,
    /// Model calls allowed in one run; `None` means no limit. The default
    /// is the host's.
    pub turn_limit: Option<u32>,
    /// Most tokens one request may take by [`estimate`](crate::estimate);
    /// past it the run clears old tool results, then summarises old
    /// replies, and ends `Oversized` rather than send a request still past
    /// it. `None` means no limit.
    pub context: Option<u32>,
}

/// The request for the next model call. Each assistant reply with calls is
/// followed by its results in call order; results that match no call of
/// that reply are dropped, and a cleared result's body is replaced. A
/// summary stands where the first reply it covers stood.
pub fn build_request(config: &Config, entries: &[Entry]) -> Request {
    let messages = render(entries).into_iter().map(|(_, message)| message);
    request(config, messages.collect(), config.max_tokens)
}

/// The request that asks for a summary of the replies that made `call_ids`,
/// and of everything before them, in at most `limit` tokens.
pub(crate) fn summary_request(
    config: &Config,
    entries: &[Entry],
    call_ids: &[String],
    limit: u32,
) -> Request {
    let last = entries
        .iter()
        .rposition(|entry| calls(entry).any(|id| call_ids.iter().any(|c| c == id)))
        .unwrap_or(0);
    let mut messages: Vec<Wire> = render(entries)
        .into_iter()
        .take_while(|(index, _)| *index <= last)
        .map(|(_, message)| message)
        .collect();
    messages.push(Wire::User(text::SUMMARISE.to_owned()));
    request(config, messages, Some(limit))
}

fn request(config: &Config, messages: Vec<Wire>, max_tokens: Option<u32>) -> Request {
    Request {
        model: config.model.clone(),
        system: config.system.clone(),
        messages,
        tools: config
            .tools
            .iter()
            .map(|tool| tool.spec().clone())
            .collect(),
        max_tokens,
        disable_thinking: config.disable_thinking,
    }
}

/// Each message of the next request, with the index of the entry it
/// renders: a result goes with its reply.
pub(crate) fn render(entries: &[Entry]) -> Vec<(usize, Wire)> {
    let cleared = cleared(entries);
    let summaries: Vec<(&str, &[String])> = entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Summary { text, call_ids } => Some((text.as_str(), call_ids.as_slice())),
            _ => None,
        })
        .collect();
    let mut placed = vec![false; summaries.len()];
    let mut messages = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        match entry {
            Entry::User { text, .. } => messages.push((index, Wire::User(text.clone()))),
            Entry::Assistant { parts, .. } => {
                let covering = summaries
                    .iter()
                    .position(|(_, ids)| calls(entry).any(|id| ids.iter().any(|c| c == id)));
                if let Some(at) = covering {
                    if !placed[at] {
                        placed[at] = true;
                        let summary = format!("{}{}", text::SUMMARY, summaries[at].0);
                        messages.push((index, Wire::User(summary)));
                    }
                    continue;
                }
                let next = entries.get(index + 1);
                let left_out = matches!(next, Some(Entry::Refuted { .. } | Entry::Withdrawn));
                if parts.is_empty() || left_out {
                    continue;
                }
                messages.push((index, Wire::Assistant(parts.clone())));
                let tail = entries[index + 1..]
                    .iter()
                    .take_while(|next| {
                        !matches!(
                            next,
                            Entry::User { .. } | Entry::Assistant { .. } | Entry::End(_)
                        )
                    })
                    .collect::<Vec<_>>();
                for id in calls(entry) {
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
                        let content = if cleared.contains(id) {
                            text::CLEARED
                        } else {
                            &result.content
                        };
                        let result = Wire::ToolResult {
                            call_id: id.to_owned(),
                            name: name.clone(),
                            content: content.to_owned(),
                            is_error: result.is_error,
                        };
                        messages.push((index, result));
                    }
                }
            }
            Entry::Dispatched { .. }
            | Entry::Result { .. }
            | Entry::Cleared { .. }
            | Entry::Summary { .. }
            | Entry::Refuted { .. }
            | Entry::Withdrawn
            | Entry::End(_) => {}
        }
    }
    messages
}

/// The ids of the calls in an assistant reply.
pub(crate) fn calls(entry: &Entry) -> impl Iterator<Item = &str> {
    let parts = match entry {
        Entry::Assistant { parts, .. } => parts.as_slice(),
        _ => &[],
    };
    parts.iter().filter_map(|part| match part {
        Part::ToolCall { id, .. } => Some(id.as_str()),
        _ => None,
    })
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
    let messages: usize = request.messages.iter().map(bytes).sum();
    let tools: usize = request
        .tools
        .iter()
        .map(|tool| tool.name.len() + tool.description.len() + tool.parameters.to_string().len())
        .sum();
    let system = request.system.as_ref().map_or(0, String::len);
    tokens(system + messages + tools)
}

/// The bytes of one message, as [`estimate`] counts them.
pub(crate) fn bytes(message: &Wire) -> usize {
    match message {
        Wire::User(text) => text.len(),
        Wire::Assistant(parts) => parts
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
            .sum(),
        Wire::ToolResult {
            call_id,
            name,
            content,
            ..
        } => call_id.len() + name.len() + content.len(),
    }
}

/// Tokens for `bytes`, rounded up.
pub(crate) fn tokens(bytes: usize) -> u32 {
    u32::try_from(bytes.div_ceil(BYTES_PER_TOKEN)).unwrap_or(u32::MAX)
}
