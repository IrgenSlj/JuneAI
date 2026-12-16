use serde::{Deserialize, Serialize};

/// The engine's state, for the light and the rail. Never content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Cue {
    /// Settled: no run, retry, compaction or queued input remains.
    Idle,
    Listening,
    Thinking,
    Working {
        tools: u16,
    },
    Waiting {
        on: WaitingOn,
    },
    Held {
        count: u32,
    },
    Error {
        code: String,
    },
    /// Quiet hours or a focus mode: nothing interrupts.
    Quiet,
    /// A check the task ran has passed: a moment, not a state. The state
    /// stays the cue before it until the next cue.
    Passed,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitingOn {
    Model,
    Tool,
    Person,
    Time,
    #[serde(other)]
    Unknown,
}
