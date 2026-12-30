//! What the model reads as a task starts: one list of parts, each with who
//! wrote it, why it is there, its size and what becomes of it when space is
//! short. Every part goes through here on its way into a request, so the list
//! is what was sent. June answers from it, and the label shows it.
//!
//! What the run itself adds, its replies and results, is the loop's.

use june_agent::{Config, Entry, Origin, build_request, cut, estimate};
use june_harness::compaction::Summary;
use june_harness::node::RunSpec;
use june_harness::task::{Meter, Task};
use june_llm::{Input as Wire, Request};
use june_protocol::LeftOut;
use serde_json::Value;

use crate::own::skills::Skill;
use crate::own::{self, Moment};
use crate::part::{Line, Part};

/// The parts of a task's first request, in the order the model reads them.
pub(super) struct Reads {
    pub(super) spec: RunSpec,
    /// The system text for asking once more without tools.
    pub(super) bare: Option<String>,
    /// The skills the task may open, also those its model does not see.
    pub(super) skills: Vec<Skill>,
    /// The summary kept of the conversation, which stands for what is left
    /// out if it is still of the same words.
    pub(super) summary: Option<Summary>,
    lines: Vec<Line>,
}

impl Reads {
    /// The compiled instructions of `spec`, then June's `facts` of now, the
    /// `skills` to open if the model `lists` them, and the tools it offers. With the facts of June without tools, `bare`, the
    /// task may ask once more so.
    pub(super) fn new(
        mut spec: RunSpec,
        facts: &str,
        bare: Option<&str>,
        skills: Vec<Skill>,
        lists: bool,
    ) -> Self {
        let list = own::skills::list(if lists { &skills } else { &[] });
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
        if !list.is_empty() {
            add(Part::Skills, alone(Some(list.clone())));
        }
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
        if !list.is_empty() {
            system.push_str("\n\n");
            system.push_str(&list);
        }
        Self {
            spec,
            bare,
            skills,
            summary: None,
            lines,
        }
    }

    /// The task that starts from these parts, the conversation's `earlier`
    /// entries and the person's `message`, with the whole list, and what the
    /// model can no longer read of the oldest exchanges.
    pub(super) fn task(
        self,
        meter: Meter,
        earlier: Vec<Entry>,
        message: Option<&str>,
    ) -> (Task, Vec<Line>, LeftOut) {
        let Self {
            mut spec,
            bare,
            summary,
            mut lines,
            ..
        } = self;
        let summary = summary.filter(|it| it.is_of(&earlier));
        spec.config.earlier = summary.map(|it| it.text);
        let alone = Config {
            system: None,
            tools: Vec::new(),
            ..spec.config.clone()
        };
        let mut add = |part, entries: &[Entry]| {
            let tokens = estimate(&build_request(&alone, entries));
            lines.extend((tokens > 0).then_some(Line { part, tokens }));
        };
        let message = message.map(|text| Entry::User {
            text: text.to_owned(),
            origin: Origin::Prompt,
        });
        let all = [earlier.as_slice(), message.as_slice()].concat();
        let (gone, kept) = earlier.split_at(cut(&spec.config, &all).min(earlier.len()));
        let begins = |entry: &&Entry| {
            matches!(
                entry,
                Entry::User {
                    origin: Origin::Prompt,
                    ..
                }
            )
        };
        let shortened = gone.iter().filter(begins).count() as u64;
        let short = spec.config.earlier.as_ref().filter(|_| shortened > 0);
        let left_out = LeftOut {
            withheld: 0,
            shortened,
            summed: short.is_some(),
        };
        let short = short.map(|text| Entry::User {
            text: text.clone(),
            origin: Origin::Prompt,
        });
        add(Part::Short, short.as_slice());
        add(Part::Earlier, kept);
        add(Part::Message, message.as_slice());
        let mut task = Task::new(spec, meter).continuing(earlier);
        if let Some(system) = bare {
            task = task.bare(system);
        }
        (task, lines, left_out)
    }
}

/// `task` with what June looks up for the message of `now` before the model
/// reads it, if anything.
pub(super) async fn look(task: Task, now: &Moment) -> Task {
    task.opening(own::first_look(now).await)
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
