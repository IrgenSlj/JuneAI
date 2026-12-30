//! The entries a run appends to its conversation.

use june_llm::{Failure, Part, StopReason, Usage};
use serde_json::{Value, json};

/// One journal entry of a conversation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Entry {
    /// A user message. `origin` says how it arrived.
    User { text: String, origin: Origin },
    /// A model reply as appended: call ids already normalised. On abort,
    /// text parts only.
    Assistant {
        parts: Vec<Part>,
        stop: StopReason,
        usage: Usage,
    },
    /// Written before the tools of one group are handed to the host.
    Dispatched { call_ids: Vec<String> },
    /// The one result of one call. `reason` is `None` for a tool's own
    /// result, `Some` when June wrote it.
    Result {
        call_id: String,
        name: String,
        result: ToolResult,
        reason: Option<Reason>,
    },
    /// Results whose bodies later requests leave out so they fit the
    /// context; the results stay in the record.
    Cleared { call_ids: Vec<String> },
    /// The model's summary of the replies that made `call_ids` and of their
    /// results, which later requests carry in their place. User messages
    /// are never summarised; the replies and results stay in the record.
    Summary { text: String, call_ids: Vec<String> },
    /// June's own code found the reply before it untrue, and tells the person
    /// so in `text`. Later requests leave that reply out, since a model
    /// repeats what it reads; the reply stays in the record.
    Refuted { text: String },
    /// June asks once more for the reply before it, which refused what needs
    /// no tool or had no words. Clients and later requests leave that reply out; it stays in
    /// the record.
    Withdrawn,
    /// The end of a run.
    End(Outcome),
}

/// How a user message arrived.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Origin {
    Prompt,
    Steer,
    FollowUp,
}

/// What a tool returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolResult {
    /// For the model, terse.
    pub content: String,
    pub is_error: bool,
    /// For clients (cards), never sent to the model.
    pub details: Option<Value>,
    /// For scripts and other tools.
    pub structured: Option<Value>,
    /// Asks the run to stop after this batch.
    pub terminate: bool,
}

impl ToolResult {
    /// A successful result with only content.
    pub fn ok(content: &str) -> Self {
        Self {
            content: content.to_owned(),
            is_error: false,
            details: None,
            structured: None,
            terminate: false,
        }
    }

    /// An error result with only content.
    pub fn error(content: &str) -> Self {
        Self {
            is_error: true,
            ..Self::ok(content)
        }
    }

    /// An error result for a call that June's `rule` stopped; the person can
    /// look the rule up by its name.
    pub fn refused(rule: Rule, content: &str) -> Self {
        Self {
            details: Some(json!({ "rule": rule.name() })),
            ..Self::error(content)
        }
    }
}

/// A rule that stops a call before its tool runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rule {
    /// Only a tool that was offered runs.
    Offered,
    /// A tool runs only with the values it asks for.
    Values,
    /// Only a tool that the person allows runs.
    Allowed,
    /// One change at a time waits for the person's word.
    OneWaits,
}

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Rule::Offered => "offered",
            Rule::Values => "values",
            Rule::Allowed => "allowed",
            Rule::OneWaits => "one_waits",
        }
    }
}

/// Why June wrote a result itself.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reason {
    Rejected,
    NotRun,
    Aborted,
    Interrupted,
}

/// How a run ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Outcome {
    Answered,
    Cut,
    Refused,
    Terminated,
    Budget,
    /// The next request was past the context limit after clearing and
    /// summarising, so it was not sent.
    Oversized,
    Aborted,
    Interrupted,
    Failed(Failure),
}
