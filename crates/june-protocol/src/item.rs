use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ids::{CallId, ItemId, OutboxId, ThreadId, TurnId};

/// One entry of a thread, as a client shows it. The engine sends the whole
/// item again on every change except streamed text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: ItemId,
    pub thread: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<TurnId>,
    pub status: ItemStatus,
    pub kind: ItemKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    Streaming,
    Done,
    Failed,
    Interrupted,
    /// A tool's result that waits for the person's word: nothing is done yet.
    Waiting,
    /// What waited was not done: declined, refused or out of date.
    Dropped,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ItemKind {
    UserText {
        text: String,
    },
    AssistantText {
        text: String,
    },
    /// Thinking is shown as a state; the text only when the provider gives it.
    Thinking {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    ToolCall {
        call: CallId,
        name: String,
        arguments: Value,
        /// June made the call itself, before it asked the model.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        own: bool,
    },
    /// `text` is what the model saw; `details` is for the client only.
    ToolResult {
        call: CallId,
        text: String,
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<Value>,
    },
    /// An action waiting for the person in the outbox.
    Held {
        outbox: OutboxId,
        summary: String,
        release: ReleaseMode,
        /// The call's arguments, when the person may change them first.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arguments: Option<Value>,
    },
    /// A request that left the machine: the receipt hash and where it went.
    Receipt {
        receipt: String,
        to: String,
        summary: String,
    },
    /// What the harness loaded for a run.
    RunSpec {
        prompt_id: String,
        nodes: Vec<String>,
        eager: Vec<String>,
        deferred: Vec<String>,
    },
    /// A screen layout proposal; the screen crate validates it.
    Layout {
        catalog: u32,
        proposal: Value,
    },
    Notice {
        code: String,
        text: String,
    },
    #[serde(other)]
    Unknown,
}

/// How a held action may leave the outbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseMode {
    /// The person approves each one.
    Approve,
    /// Released when a procedure the person approved finishes its checks.
    AfterProcedure,
    #[serde(other)]
    Unknown,
}
