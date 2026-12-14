use serde::{Deserialize, Serialize};

macro_rules! ids {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl From<&str> for $name {
            fn from(id: &str) -> Self {
                Self(id.to_owned())
            }
        }
    )*};
}

ids! {
    /// A conversation.
    ThreadId,
    /// One person message and the run it starts.
    TurnId,
    /// One entry a client shows.
    ItemId,
    /// One tool call within a turn.
    CallId,
    /// A piece of work with a goal that outlives one run.
    TaskId,
    /// An action held until the person releases it.
    OutboxId,
}

/// Position of an event in the engine's stream; a client resumes after the
/// last one it saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Seq(pub u64);
