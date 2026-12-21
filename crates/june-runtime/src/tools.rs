//! Tool dispatch: where a call the driver released meets the code that
//! performs it.
//!
//! The owner hands each call from [`Command::RunTools`](crate::Command) to
//! [`Tools::run`] and feeds the input it returns back to the driver. Authority
//! is checked again here, at dispatch: a call whose grant was withdrawn after
//! the task was compiled gets a refusal and its tool never sees it. Calls run
//! one at a time, each within its tool's own time bound. The
//! [`script`](crate::script) tool dispatches its subcalls back through here.

use std::collections::BTreeMap;

use june_agent::{Call, ToolResult};
use june_harness::task::{Approval, Input};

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

/// Each granted tool by name. A tool is granted from [`add`](Self::add)
/// until [`revoke`](Self::revoke), and while the host's live grants, if
/// [`follow`](Self::follow) set them, still hold it.
#[derive(Default)]
pub struct Tools {
    granted: BTreeMap<String, Box<dyn Tool>>,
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
        self.granted.insert(name.into(), Box::new(tool));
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
                let result = script.run(&call, self);
                self.script = Some(script);
                Answer::Done(result)
            }
            script => {
                self.script = script;
                self.answer(&call)
            }
        };
        match answer {
            Answer::Done(result) => Input::ToolDone {
                call_id: call.id,
                result,
            },
            Answer::Proposed {
                result,
                proposal,
                target,
                revision,
            } => Input::Proposed {
                result,
                approval: Approval {
                    call_id: call.id,
                    proposal,
                    target,
                    revision,
                },
            },
        }
    }

    /// Performs `call` on a granted tool, or refuses it.
    pub(crate) fn answer(&mut self, call: &Call) -> Answer {
        let live = self.live.as_ref().is_none_or(|live| live(&call.name));
        match self.granted.get_mut(&call.name).filter(|_| live) {
            Some(tool) => tool.call(call),
            None => Answer::Done(ToolResult::error(&format!(
                "June refused: `{}` is not granted now.",
                call.name
            ))),
        }
    }
}
