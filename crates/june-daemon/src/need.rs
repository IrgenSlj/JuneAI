//! What June needs to work, and whether she has it: the words the readiness page, a
//! task's facts and June's own tools share.

use serde::Serialize;

/// What June can do with a need as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ready,
    /// June answers, but something it offers does not work.
    Limited,
    /// June cannot answer.
    Stopped,
}

/// The place in June's window where the person can repair a need.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Offer {
    /// Choose another model.
    Model,
    /// Add the provider's key.
    Key,
    /// Start the program that runs the model.
    Open,
    /// Let nobody else into June's folders.
    Close,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Need {
    pub id: &'static str,
    pub level: Level,
    /// What is wrong, and what still works if June can answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrong: Option<String>,
    /// The step that repairs it, asked of the person in one sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repair: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offer: Option<Offer>,
}

impl Need {
    pub(crate) fn met(id: &'static str) -> Self {
        Self {
            id,
            level: Level::Ready,
            wrong: None,
            repair: None,
            offer: None,
        }
    }

    pub(crate) fn unmet(id: &'static str, level: Level, wrong: String, repair: &str) -> Self {
        Self {
            id,
            level,
            wrong: Some(wrong),
            repair: Some(repair.to_owned()),
            offer: None,
        }
    }

    /// All that June says of it; none when it is met.
    pub fn words(&self) -> Option<String> {
        Some(format!(
            "{} {}",
            self.wrong.as_ref()?,
            self.repair.as_ref()?
        ))
    }
}
