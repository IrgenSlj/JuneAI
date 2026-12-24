//! What the model reads as a task starts: one list of parts, each with who
//! wrote it, why it is there, its size and what becomes of it when space is
//! short. Every part goes through here on its way into a request, so the list
//! is what was sent. June answers from it, and the label shows it.
//!
//! What the run itself adds, its replies and results, is the loop's.

use june_agent::{Config, Entry, Origin, build_request, estimate};
use june_harness::node::RunSpec;
use june_harness::task::{Meter, Task};
use june_llm::{Input as Wire, Request};
use serde_json::{Value, json};

use crate::own::{self, Moment};

/// One part of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Instructions,
    Facts,
    Tools,
    Earlier,
    Message,
    Looked,
}

/// A part as it went into the request.
#[derive(Clone, Debug)]
pub(crate) struct Line {
    part: Part,
    /// By June's own estimate, which errs high.
    tokens: u32,
}

impl Line {
    /// What it is, as June says it to the person.
    pub(crate) fn what(&self) -> &'static str {
        match self.part {
            Part::Instructions => "my instructions",
            Part::Facts => "what is true now, such as the date",
            Part::Tools => "the list of my tools",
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
            Part::Tools => ("June", "a model can call only what it is shown"),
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

    fn json(&self) -> Value {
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

/// The parts of a task's first request, in the order the model reads them.
pub(super) struct Reads {
    pub(super) spec: RunSpec,
    /// The system text for asking once more without tools.
    pub(super) bare: Option<String>,
    lines: Vec<Line>,
}

impl Reads {
    /// The compiled instructions of `spec`, then June's `facts` of now, and
    /// the tools it offers. With the facts of June without tools, `bare`, the
    /// task may ask once more so.
    pub(super) fn new(mut spec: RunSpec, facts: &str, bare: Option<&str>) -> Self {
        let mut lines = Vec::new();
        let alone = |system: Option<String>| Config {
            system,
            tools: Vec::new(),
            ..spec.config.clone()
        };
        let mut add = |part, config: Config| {
            let tokens = estimate(&build_request(&config, &[]));
            lines.extend((tokens > 0).then_some(Line { part, tokens }));
        };
        add(Part::Instructions, alone(spec.config.system.clone()));
        add(Part::Facts, alone(Some(facts.to_owned())));
        add(
            Part::Tools,
            Config {
                system: None,
                ..spec.config.clone()
            },
        );
        let system = spec.config.system.get_or_insert_default();
        if !system.is_empty() {
            system.push_str("\n\n");
        }
        let bare = bare.map(|facts| format!("{system}{facts}"));
        system.push_str(facts);
        Self { spec, bare, lines }
    }

    /// The task that starts from these parts, the conversation's `earlier`
    /// entries and the person's `message`, with the whole list.
    pub(super) fn task(
        self,
        meter: Meter,
        earlier: Vec<Entry>,
        message: Option<&str>,
    ) -> (Task, Vec<Line>) {
        let Self {
            spec,
            bare,
            mut lines,
        } = self;
        let alone = Config {
            system: None,
            tools: Vec::new(),
            ..spec.config.clone()
        };
        let mut add = |part, entries: &[Entry]| {
            let tokens = estimate(&build_request(&alone, entries));
            lines.extend((tokens > 0).then_some(Line { part, tokens }));
        };
        add(Part::Earlier, &earlier);
        let message = message.map(|text| Entry::User {
            text: text.to_owned(),
            origin: Origin::Prompt,
        });
        add(Part::Message, message.as_slice());
        let mut task = Task::new(spec, meter).continuing(earlier);
        if let Some(system) = bare {
            task = task.bare(system);
        }
        (task, lines)
    }
}

/// `task` with what June looks up for the message of `now` before the model
/// reads it, if anything.
pub(super) async fn look(task: Task, now: &Moment) -> Task {
    task.opening(own::first_look(now).await.into_iter().collect())
}

/// The list for `request`, as the label shows it: `lines`, and what June
/// looked up, which is known only once the request is there.
pub(super) fn label(lines: &[Line], request: &Request) -> Value {
    let asked = |message: &Wire| matches!(message, Wire::User(_));
    let after = request
        .messages
        .iter()
        .rposition(asked)
        .map_or(0, |at| at + 1);
    let tokens = estimate(&Request {
        system: None,
        tools: Vec::new(),
        messages: request.messages[after..].to_vec(),
        ..request.clone()
    });
    let looked = (tokens > 0).then_some(Line {
        part: Part::Looked,
        tokens,
    });
    lines.iter().chain(&looked).map(Line::json).collect()
}
