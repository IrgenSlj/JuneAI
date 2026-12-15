//! Tool dispatch: where a call the driver released meets the code that
//! performs it.
//!
//! The owner hands each call from [`Command::RunTools`](crate::Command) to
//! [`Tools::run`] and feeds the input it returns back to the driver. Authority
//! is checked again here, at dispatch: a call whose grant was withdrawn after
//! the task was compiled gets a refusal and its tool never sees it. Calls run
//! one at a time, each within its tool's own time bound.

use std::collections::BTreeMap;

use june_agent::{Call, ToolResult};
use june_harness::task::{Approval, Input};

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
/// until [`revoke`](Self::revoke).
#[derive(Default)]
pub struct Tools {
    granted: BTreeMap<String, Box<dyn Tool>>,
}

impl Tools {
    pub fn new() -> Self {
        Self::default()
    }

    /// Grants `name` and routes its calls to `tool`.
    pub fn add(&mut self, name: &str, tool: impl Tool + 'static) {
        self.granted.insert(name.into(), Box::new(tool));
    }

    /// Withdraws the grant: later calls are refused before they reach the
    /// tool.
    pub fn revoke(&mut self, name: &str) {
        self.granted.remove(name);
    }

    /// Performs `call` and returns the task input that carries its result.
    pub fn run(&mut self, call: Call) -> Input {
        let Some(tool) = self.granted.get_mut(&call.name) else {
            let refusal = format!("June refused: `{}` is not granted now.", call.name);
            return Input::ToolDone {
                call_id: call.id,
                result: ToolResult::error(&refusal),
            };
        };
        match tool.call(&call) {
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
}
