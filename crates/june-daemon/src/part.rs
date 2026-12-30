//! The parts of a request, as June tells the person of them: what each is, who wrote it and why it is there.

use serde_json::{Value, json};

/// One part of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Instructions,
    Facts,
    Skills,
    Tools,
    Short,
    Earlier,
    Message,
    Looked,
}

/// A part as it went into the request.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    pub(crate) part: Part,
    /// By June's own estimate, which errs high.
    pub(crate) tokens: u32,
}

impl Line {
    /// What it is, as June says it to the person.
    pub(crate) fn what(&self) -> &'static str {
        match self.part {
            Part::Instructions => "my instructions",
            Part::Facts => "what is true now, such as the date",
            Part::Skills => "the list of your skills",
            Part::Tools => "the list of my tools",
            Part::Short => "my short summary of the oldest part of this conversation",
            Part::Earlier => "what was said before in this conversation",
            Part::Message => "your message",
            Part::Looked => "what I looked up for it",
        }
    }

    pub(crate) fn tokens(&self) -> u32 {
        self.tokens
    }

    /// Who wrote it, where, and why it is there.
    fn origin(&self) -> (&'static str, &'static str) {
        match self.part {
            Part::Instructions => ("the vault's skills", "how to do the task"),
            Part::Facts => ("June", "the model knows no date and no limit of June's"),
            Part::Skills => (
                "the vault's skills",
                "so that the model can open one that fits",
            ),
            Part::Tools => ("June", "a model can call only what it is shown"),
            Part::Short => ("June's model", "so that what no longer fits is not lost"),
            Part::Earlier => ("the conversation", "so that an answer can follow the last"),
            Part::Message => ("the person", "what to answer"),
            Part::Looked => ("June", "a small model does not look by itself"),
        }
    }

    /// What becomes of it when a request is past the limit.
    fn when_short(&self) -> &'static str {
        match self.part {
            Part::Earlier | Part::Looked => "old results of tools go first; the words stay",
            _ => "stays",
        }
    }

    pub(crate) fn json(&self) -> Value {
        let (by, why) = self.origin();
        json!({
            "what": self.what(),
            "by": by,
            "why": why,
            "whenShort": self.when_short(),
            "tokens": self.tokens,
        })
    }
}
