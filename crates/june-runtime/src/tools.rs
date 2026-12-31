//! Tool dispatch: where a call the driver released meets the code that
//! performs it.
//!
//! The owner hands each call from [`Command::RunTools`](crate::Command) to
//! [`Tools::run`] and feeds the input it returns back to the driver. Authority
//! is checked again here, at dispatch: a call whose grant was withdrawn after
//! the task was compiled gets a refusal and its tool never sees it. Calls run
//! one at a time, each within its tool's own time bound. The
//! [`script`](crate::script) tool dispatches its subcalls back through here.
//!
//! What acts outside June does not run on the model's word: a call to a tool
//! that [`hold`](Tools::hold) granted runs nothing and waits for the person,
//! who sees its arguments. Once they approve, the tool's
//! [`Writer`](crate::Writer) acts on those arguments and no others.

use std::collections::BTreeMap;
use std::fmt::Write;

use june_agent::{Call, Rule, ToolResult};
use june_harness::task::{Approval, Input};
use serde_json::Value;

use crate::script::{self, Script};

/// What one call produced.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Done(ToolResult),
    /// A dry preview of `proposal` on `target` at `revision` that waits for
    /// the person; the router names the call it answers.
    Proposed {
        result: ToolResult,
        proposal: String,
        target: String,
        revision: u64,
    },
}

/// The code behind one tool name.
pub trait Tool: Send {
    fn call(&mut self, call: &Call) -> Answer;
}

impl<F: FnMut(&Call) -> Answer + Send> Tool for F {
    fn call(&mut self, call: &Call) -> Answer {
        self(call)
    }
}

/// Each tool of one task granted by name. A tool is granted from
/// [`add`](Self::add) or [`hold`](Self::hold) until
/// [`revoke`](Self::revoke), and while the host's live grants, if
/// [`follow`](Self::follow) set them, still hold it.
#[derive(Default)]
pub struct Tools {
    /// The code behind each tool; none when its calls are held.
    granted: BTreeMap<String, Option<Box<dyn Tool>>>,
    /// What the person reads above a held call, where its name says little.
    says: BTreeMap<String, String>,
    /// Whether what waits for the person is a held call; none while nothing
    /// waits.
    waits: Option<bool>,
    script: Option<Script>,
    live: Option<Live>,
}

/// Whether the host grants a tool now.
type Live = Box<dyn Fn(&str) -> bool + Send>;

impl Tools {
    pub fn new() -> Self {
        Self::default()
    }

    /// Grants `name` and routes its calls to `tool`.
    pub fn add(&mut self, name: &str, tool: impl Tool + 'static) {
        self.granted.insert(name.into(), Some(Box::new(tool)));
    }

    /// Grants `name` and holds its calls for the person: each one's
    /// arguments, as JSON, are the proposal.
    pub fn hold(&mut self, name: &str) {
        self.granted.insert(name.into(), None);
    }

    /// Has the person read `words` above the arguments of a held call to
    /// `name`, in the place of the tool's name.
    pub fn say(&mut self, name: &str, words: &str) {
        self.says.insert(name.into(), words.into());
    }

    /// Grants the [`script`](crate::script) tool.
    pub fn add_script(&mut self, script: Script) {
        self.script = Some(script);
    }

    /// Withdraws the grant: later calls are refused before they reach the
    /// tool.
    pub fn revoke(&mut self, name: &str) {
        self.granted.remove(name);
        if name == script::NAME {
            self.script = None;
        }
    }

    /// Asks `live` at each call whether the host still grants the tool, so
    /// a grant withdrawn outside this router refuses the next call.
    pub fn follow(&mut self, live: impl Fn(&str) -> bool + Send + 'static) {
        self.live = Some(Box::new(live));
    }

    /// Performs `call` and returns the task input that carries its result.
    pub fn run(&mut self, call: Call) -> Input {
        let answer = match self.script.take() {
            Some(script) if call.name == script::NAME => {
                let result = script.run(&call, &mut |subcall| match self.answer(subcall) {
                    Answer::Done(result) => result,
                    Answer::Proposed { .. } => {
                        ToolResult::refused(Rule::OneWaits, "June refused: a write waits.")
                    }
                });
                self.script = Some(script);
                Answer::Done(result)
            }
            script => {
                self.script = script;
                self.answer(&call)
            }
        };
        let held = matches!(self.granted.get(&call.name), Some(None));
        match answer {
            // A task keeps its last proposal alone. A preview may replace
            // another, but no action may vanish that June said waits.
            Answer::Proposed { .. } if self.waits.is_some_and(|other| held || other) => {
                Input::ToolDone {
                    call_id: call.id,
                    result: ToolResult::refused(Rule::OneWaits, ONE_WAITS),
                }
            }
            Answer::Done(result) => Input::ToolDone {
                call_id: call.id,
                result,
            },
            Answer::Proposed {
                result,
                proposal,
                target,
                revision,
            } => {
                self.waits = Some(held);
                Input::Proposed {
                    result,
                    approval: Approval {
                        call_id: call.id,
                        proposal,
                        target,
                        revision,
                    },
                }
            }
        }
    }

    /// Performs `call` on a granted tool, or refuses it.
    fn answer(&mut self, call: &Call) -> Answer {
        let live = self.live.as_ref().is_none_or(|live| live(&call.name));
        match self.granted.get_mut(&call.name).filter(|_| live) {
            Some(Some(tool)) => tool.call(call),
            Some(None) => held(call, self.says.get(&call.name)),
            None => Answer::Done(ToolResult::refused(
                Rule::Allowed,
                &format!("June refused: `{}` is not granted now.", call.name),
            )),
        }
    }
}

const ONE_WAITS: &str = "June did not do or keep this: something from this task already waits \
for the person, and only one thing can. Say so, and offer to go on once they have decided.";

/// The answer to a call that acts outside June: nothing ran, the run ends,
/// and the person reads each argument as it would be used.
fn held(call: &Call, says: Option<&String>) -> Answer {
    let name = || format!("For approval: {}", call.name);
    Answer::Proposed {
        result: ToolResult {
            terminate: true,
            ..ToolResult::ok(&with_arguments(
                says.cloned().unwrap_or_else(name),
                &call.arguments,
            ))
        },
        proposal: call.arguments.to_string(),
        target: call.name.clone(),
        revision: 0,
    }
}

/// The line `told` and each of `arguments` in a line of its own.
pub(crate) fn with_arguments(mut told: String, arguments: &Value) -> String {
    for (name, value) in arguments.as_object().into_iter().flatten() {
        let (name, value) = (plain(name), plain(&value.to_string()));
        write!(told, "\n{name}: {value}").expect("a string takes text");
    }
    told
}

/// What the person changed from `old` to `new`, both as they read them.
pub(crate) fn changed(old: &Value, new: &Value) -> String {
    let mut told = Vec::new();
    for (name, value) in new.as_object().into_iter().flatten() {
        let was = &old[name];
        if was != value {
            let (name, was, value) = (
                plain(name),
                plain(&was.to_string()),
                plain(&value.to_string()),
            );
            told.push(format!("{name} from {was} to {value}"));
        }
    }
    format!("you changed {}", told.join(", "))
}

/// The arguments of a call to `tool` that waits, which the person may change;
/// none for a preview, whose proposal is the host's own handle.
pub(crate) fn waiting(tool: &str, approval: &Approval) -> Option<Value> {
    let arguments = serde_json::from_str(&approval.proposal).ok();
    arguments.filter(|arguments: &Value| arguments.is_object() && approval.target == tool)
}

/// JSON text with every character spelled out that would hide or reorder
/// what a person reads: controls and marks of writing direction.
pub(crate) fn plain(json: &str) -> String {
    let mut text = String::with_capacity(json.len());
    for c in json.chars() {
        let turns = matches!(c, '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        if c.is_control() || turns {
            write!(text, "\\u{:04x}", u32::from(c)).expect("a string takes text");
        } else {
            text.push(c);
        }
    }
    text
}
