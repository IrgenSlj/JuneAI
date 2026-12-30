//! What a conversation shows on a page: a block for each message, tool call
//! with its result, held change and notice, and one line for what June is
//! doing. Any client lays these out in its own way.

use std::collections::HashMap;

use june_protocol::{Cue, ItemId, ItemKind, ItemStatus, OutboxId, WaitingOn};
use serde_json::Value;

use crate::Conversation;

/// One block, named by the item that opened it.
#[derive(Clone, Debug, PartialEq)]
pub struct Block<'a> {
    pub id: &'a ItemId,
    pub shows: Shows<'a>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shows<'a> {
    /// The person's words.
    You(&'a str),
    /// June's words, and whether they are still coming, whole or cut short.
    June {
        text: &'a str,
        status: ItemStatus,
    },
    /// The model's reasoning, where the provider gives its text.
    Thought(&'a str),
    Tool(Tool<'a>),
    /// A change that waits for the person's word.
    Held {
        outbox: &'a OutboxId,
        summary: &'a str,
        /// What the person may change of it first.
        arguments: Option<&'a Value>,
    },
    Note(&'a str),
}

/// A tool call and what came of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool<'a> {
    pub name: &'a str,
    /// The arguments on one line.
    pub asked: String,
    pub state: ToolState,
    /// What the model saw of the result.
    pub answer: Option<&'a str>,
    /// What the result's details add for the person.
    pub about: Option<String>,
    /// What takes back what the call saved.
    pub undo: Option<&'a Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolState {
    Running,
    /// No result came, and June works on nothing now.
    Unanswered,
    Done,
    Failed,
    Stopped,
    /// It waits for the person's word.
    Waiting,
    /// It waited, and was not done.
    Dropped,
}

/// How much of its own work June shows between the words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detail {
    /// The words, and what needs the person.
    Little,
    /// Each step as well, folded.
    #[default]
    Some,
    /// Each step, unfolded.
    All,
}

impl Detail {
    pub const EACH: [Detail; 3] = [Detail::Little, Detail::Some, Detail::All];

    /// The name it is saved under.
    pub fn name(self) -> &'static str {
        match self {
            Detail::Little => "quiet",
            Detail::Some => "glance",
            Detail::All => "full",
        }
    }

    pub fn read(name: &str) -> Self {
        let named = Self::EACH.into_iter().find(|one| one.name() == name);
        named.unwrap_or_default()
    }

    /// Whether a block shows. A step that went wrong, waits for the person
    /// or can be taken back always does.
    pub fn shows(self, block: &Shows<'_>) -> bool {
        let is_step = match block {
            Shows::Thought(_) => true,
            Shows::Tool(tool) => {
                matches!(tool.state, ToolState::Running | ToolState::Done) && tool.undo.is_none()
            }
            _ => false,
        };
        self != Detail::Little || !is_step
    }
}

/// How long the person wants June's answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Length {
    Short,
    #[default]
    Normal,
    Long,
}

impl Length {
    pub const EACH: [Length; 3] = [Length::Short, Length::Normal, Length::Long];

    /// The name it is saved under.
    pub fn name(self) -> &'static str {
        match self {
            Length::Short => "short",
            Length::Normal => "normal",
            Length::Long => "long",
        }
    }

    pub fn read(name: &str) -> Self {
        let named = Self::EACH.into_iter().find(|one| one.name() == name);
        named.unwrap_or_default()
    }
}

/// The blocks of `conversation`, in order. A result joins its call. A
/// message that a later task asks again, after one that brought nothing,
/// shows once.
pub fn blocks(conversation: &Conversation) -> Vec<Block<'_>> {
    let open = match conversation.cue() {
        Some(Cue::Working { .. }) => ToolState::Running,
        _ => ToolState::Unanswered,
    };
    let mut blocks: Vec<Block<'_>> = Vec::with_capacity(conversation.items().len());
    let mut calls = HashMap::new();
    // The task that the person's last words began or joined.
    let mut said = None;
    for item in conversation.items() {
        let shows = match &item.kind {
            ItemKind::UserText { text } => {
                let before = said.replace(&item.turn);
                if before.is_some_and(|turn| *turn != item.turn)
                    && blocks
                        .last()
                        .is_some_and(|last| last.shows == Shows::You(text))
                {
                    continue;
                }
                Shows::You(text)
            }
            ItemKind::AssistantText { text } if text.is_empty() => continue,
            ItemKind::AssistantText { text } => Shows::June {
                text,
                status: item.status,
            },
            ItemKind::Thinking { text: Some(text) } => Shows::Thought(text),
            ItemKind::ToolCall {
                call,
                name,
                arguments,
                ..
            } => {
                calls.insert(call, blocks.len());
                Shows::Tool(Tool {
                    name,
                    asked: one_line(arguments),
                    state: open,
                    answer: None,
                    about: None,
                    undo: None,
                })
            }
            ItemKind::ToolResult {
                call,
                text,
                is_error,
                details,
            } => {
                if let Some(&at) = calls.get(call)
                    && let Shows::Tool(tool) = &mut blocks[at].shows
                {
                    // What waits is told by its own block.
                    tool.answer = (item.status != ItemStatus::Waiting).then_some(text);
                    tool.about = details.as_ref().and_then(about);
                    let undo = details.as_ref().map(|details| &details["undo"]);
                    tool.undo = undo.filter(|undo| undo.is_object());
                    tool.state = match item.status {
                        ItemStatus::Interrupted => ToolState::Stopped,
                        ItemStatus::Failed => ToolState::Failed,
                        ItemStatus::Streaming => ToolState::Running,
                        ItemStatus::Waiting => ToolState::Waiting,
                        ItemStatus::Dropped => ToolState::Dropped,
                        _ if *is_error => ToolState::Failed,
                        _ => ToolState::Done,
                    };
                }
                continue;
            }
            ItemKind::Held {
                outbox,
                summary,
                arguments,
                ..
            } => Shows::Held {
                outbox,
                summary,
                arguments: arguments.as_ref(),
            },
            // The line on how the task ended tells it; see [`doing`].
            ItemKind::Notice { code, .. } if code == "failure" => continue,
            ItemKind::Notice { text, .. } => Shows::Note(text),
            ItemKind::Thinking { text: None }
            | ItemKind::Receipt { .. }
            | ItemKind::RunSpec { .. }
            | ItemKind::Layout { .. }
            | ItemKind::Unknown => continue,
        };
        blocks.push(Block {
            id: &item.id,
            shows,
        });
    }
    blocks
}

/// Whether a task runs now, so that it can be stopped.
pub fn is_running(conversation: &Conversation) -> bool {
    match conversation.cue() {
        Some(Cue::Thinking | Cue::Working { .. }) => true,
        // June lets go of a task whose change waits for the person.
        Some(Cue::Waiting { on }) => *on != WaitingOn::Person,
        _ => false,
    }
}

/// What June is doing, or how its last task ended, when no block shows it.
pub fn doing(conversation: &Conversation) -> Option<String> {
    let line = match conversation.cue()? {
        Cue::Thinking if is_speaking(conversation) => return None,
        Cue::Thinking => "Thinking",
        Cue::Working { tools: 0 | 1 } => "Using a tool",
        Cue::Working { tools } => return Some(format!("Using {tools} tools")),
        Cue::Waiting { on } => match on {
            WaitingOn::Person => return None,
            WaitingOn::Model => "Waiting for the model",
            WaitingOn::Tool => "Waiting for a tool",
            WaitingOn::Time | WaitingOn::Unknown => "Waiting",
        },
        Cue::Error { code } => {
            let ended = ended(code);
            return Some(match conversation.items().last().map(|item| &item.kind) {
                Some(ItemKind::Notice { code, text }) if code == "failure" => {
                    format!("{ended}. {text}")
                }
                _ => ended,
            });
        }
        Cue::Idle | Cue::Listening | Cue::Held { .. } | Cue::Quiet | Cue::Passed | Cue::Unknown => {
            return None;
        }
    };
    Some(line.to_owned())
}

/// Whether June's words are coming in now.
fn is_speaking(conversation: &Conversation) -> bool {
    conversation.items().last().is_some_and(|item| {
        item.status == ItemStatus::Streaming
            && matches!(&item.kind, ItemKind::AssistantText { text } if !text.is_empty())
    })
}

/// How a task ended, in words, from the engine's outcome code.
pub(crate) fn ended(code: &str) -> String {
    let words = match code {
        "budget" => "Stopped: this task's limit is used up",
        "unmetered" => "Stopped: the model did not say how much it used",
        "oversized" => {
            "Stopped: this message and what June read for it are too long for this model"
        }
        "interrupted" => "Stopped before the end",
        "cut" => "The reply is cut: it reached the model's length limit",
        "model_failed" => "The model failed",
        "empty_answer" => "The model gave an empty answer twice. Ask in other words",
        "model_refused" => "The model refused",
        "tool_failed" => "A tool the task needs failed",
        "checks" => "A check did not pass",
        "missing" | "not_array" | "invalid" => "A result did not have the form the task needs",
        "empty_prompt" => "There was nothing to ask the model",
        "stale" => "Nothing was applied: it changed since June looked",
        "commit_refused" => "Refused: nothing was applied",
        "unsettled" => "June cannot tell whether this was applied: look before you ask again",
        _ => return format!("Ended: {code}"),
    };
    words.to_owned()
}

/// A call's arguments as `name value` pairs on one line.
pub(crate) fn one_line(arguments: &Value) -> String {
    let word = |value: &Value| match value {
        Value::String(text) => text.split_whitespace().collect::<Vec<_>>().join(" "),
        other => other.to_string(),
    };
    match arguments {
        Value::Null => String::new(),
        Value::Object(map) => {
            let pairs = map
                .iter()
                .map(|(key, value)| format!("{key} {}", word(value)));
            pairs.collect::<Vec<_>>().join(" · ")
        }
        other => word(other),
    }
}

/// The server a result came from, what June's own tool did, or the tools a
/// script used.
fn about(details: &Value) -> Option<String> {
    if let Some(server) = details["server"].as_str() {
        return Some(format!("from {server}"));
    }
    if let Some(said) = details["said"].as_str() {
        return Some(said.to_owned());
    }
    let calls = details["calls"].as_array()?;
    let names: Vec<&str> = calls
        .iter()
        .filter_map(|c| c["call"]["name"].as_str())
        .collect();
    (!names.is_empty()).then(|| format!("used {}", names.join(", ")))
}
