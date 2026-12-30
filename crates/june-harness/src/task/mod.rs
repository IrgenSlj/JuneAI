//! The task reducer: a sans-I/O machine that runs one compiled node.
//!
//! A task runs its node's data steps in order, then the model step through
//! the agent loop, then the node's checks. Like the loop it does no I/O and
//! keeps no clock; a host drives it with [`Task::step`].
//!
//! # Host contract
//!
//! The loop's contract (see `june_agent`) holds for every effect, and:
//!
//! - `Append(Record::Dispatched)` precedes the `RunTools` of a data step.
//!   Data-step calls and model tool calls both come back as `ToolDone`. A
//!   data call's id is its step ID, or `{step}.{index}` under `for_each`;
//!   its records stay apart from the run's, whose ids the provider picks.
//! - `Abort` after `Start` ends the task `Aborted`. During a data step it
//!   cancels the running calls; as in the loop, the host reports each call
//!   that finishes and sends `GraceOver` when its window closes. During
//!   the model step it goes to the run.
//! - `Steer` is the person's word to the running task. The model step reads
//!   it before its next request, in arrival order, as an entry of its run;
//!   words said during the data steps wait for the model step. Words that
//!   no entry records were not read, and the host gives them back.
//! - `Check` asks the host to run the named checks on the answer and the
//!   bindings. Results come back in `Checked`, all at once or in parts; a
//!   check reported twice or not asked for is ignored. Checks are
//!   deterministic and have no cancel: after an abort their results are
//!   ignored.
//! - A model tool call whose host reply is a dry preview comes back as
//!   `Proposed` with its [`Approval`]; a later preview in the run replaces
//!   it. A batch of previews stops the run; beside other calls, the model
//!   sees the batch first. When the run ends answered or stopped, the task
//!   appends `Parked` before `Park` and waits for `Decided`. An
//!   approval is appended as `Decided` before `Commit`; the host applies the
//!   preview, as the person may have [`changed`](Task::change) it, only at the approved revision and answers with `Committed`.
//!   A stale answer starts one fresh run with the first prompt and the
//!   stale facts; a second ends the task `Stale`. Abort while parked ends
//!   the task; while committing, the host's answer is recorded first.
//! - Each answered request is charged with its reported usage and whether
//!   it extends the request before it on the same route. Before each
//!   request the task checks the node budget across all its runs: calls,
//!   tokens, and money where the [`Meter`] has a price. A request that
//!   would break a limit is not sent, and the task ends open with the
//!   limit named; a reply missing a count it needs, or a remote route
//!   without a known price, ends it `Unmetered`.
//! - The host counts the node's wall time from `Start` and sends `Expired`
//!   when it runs out. Model and tool work stops as on `Abort`, and the
//!   task ends open on the wall limit. A parked preview, a commit and the
//!   checks go on, but no request follows.
//! - A task made [`Task::continuing`] starts each model run with the
//!   conversation's earlier entries; only its own entries are journaled,
//!   and its answer and previews come from its own run.
//! - A parked task may outlive the host's hold on it, and other tasks may
//!   run meanwhile. [`held`] finds the previews that wait in the closed
//!   journal and [`Task::reopen`] carries one's task on: `Reopened` names
//!   the preview, and the records of the decision follow, up to a second
//!   `End`.
//! - `Append(Record::End)` precedes `Done`. Inputs that do not fit the
//!   state are ignored and produce no effects.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use june_agent::{
    Call, Entry, Input as RunInput, Outcome as RunOutcome, Reason, Refute, Run, ToolResult,
};
use june_llm::{Message, Request};
use serde_json::Value;

use crate::node::RunSpec;
use crate::node::spec::Step;
use crate::prompt::PromptId;

mod budget;
mod data;
mod held;
mod history;
mod resume;
mod run;

pub use budget::{Charge, Limit, Meter, Pricing, Spent};
pub use held::{Held, held};
pub use history::{decision, history, text_history};
pub use resume::resume;

/// The result of a data step whose call would have to wait.
const NO_WAIT: &str = "June did not do this: it needs approval, and a data step cannot wait.";

/// What the host tells a task.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// Starts the task with a value for each host variable and the
    /// person's message, if there is one.
    Start {
        variables: BTreeMap<String, Value>,
        request: Option<String>,
    },
    ModelDone(Message),
    ToolDone {
        call_id: String,
        result: ToolResult,
    },
    /// Check results by name: true when the check passed.
    Checked(BTreeMap<String, bool>),
    /// What the person says while the task runs.
    Steer(String),
    Abort,
    /// The host's abort grace window closed.
    GraceOver,
    /// The node's wall time, counted by the host from `Start`, ran out.
    Expired,
    /// The result of the model's call `approval.call_id`: a dry preview
    /// that waits for the person. A data-step call cannot propose; there
    /// this counts as `ToolDone`, and one whose result ends the run, as an
    /// action that waits does, fails the step.
    Proposed {
        result: ToolResult,
        approval: Approval,
    },
    /// The person's decision on the parked preview.
    Decided(bool),
    /// The host's answer to `Commit`.
    Committed(Commit),
}

/// A host's dry preview that waits for the person's decision. The host owns
/// the edit: it applies `proposal` only while `target` is at `revision`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Approval {
    /// The model's call that made the preview.
    pub call_id: String,
    /// The host's handle for the previewed change.
    pub proposal: String,
    /// What the change edits, such as a sheet or a session.
    pub target: String,
    /// The target's revision when the preview was made.
    pub revision: u64,
}

/// The host's answer to a commit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Commit {
    /// Applied; the target is now at `revision`.
    Done { revision: u64 },
    /// The target changed since the preview, so nothing was applied.
    Stale { revision: u64 },
    /// Refused for another reason, with the host's code.
    Refused { code: String },
}

/// What the task asks the host to do, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Append(Record),
    CallModel(Request),
    /// A request for a summary of older replies, gated and charged like
    /// `CallModel` and answered with `ModelDone`. It is June's own note, so
    /// the host shows clients none of its text.
    Summarise(Request),
    CancelModel,
    RunTools(Vec<Call>),
    CancelTools(Vec<String>),
    Check(Checks),
    /// Show the preview and wait for the person's decision.
    Park(Approval),
    /// Ask the host to apply the approved preview.
    Commit(Approval),
    Done(Outcome),
}

/// The checks to run once the steps have finished.
#[derive(Clone, Debug, PartialEq)]
pub struct Checks {
    pub names: Vec<String>,
    /// The run's final text; empty when the node has no model step.
    pub answer: String,
    pub bindings: BTreeMap<String, Value>,
}

/// One journal record of a task.
#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Started {
        target: String,
        prompt_id: PromptId,
        variables: BTreeMap<String, Value>,
        request: Option<String>,
        /// None in a journal from before June wrote it down.
        loaded: Option<Loaded>,
    },
    /// Written before the calls of one data-step batch go to the host.
    Dispatched {
        step: String,
        calls: Vec<Call>,
    },
    /// The one result of one data-step call; `reason` as in `Entry::Result`.
    Result {
        call_id: String,
        result: ToolResult,
        reason: Option<Reason>,
    },
    /// An entry of the model step's run.
    Run(Entry),
    Checked {
        check: String,
        passed: bool,
    },
    /// The model step ended with a preview that waits for a decision.
    Parked(Approval),
    /// A decision carries on the task whose preview is this record, counted
    /// from 1. The records of the decision follow, up to their own `End`.
    Reopened {
        preview: u64,
    },
    /// The person changed the preview they decide on: this is the proposal
    /// now. It holds even when June stops before they decided.
    Changed {
        proposal: String,
    },
    /// Written before an approved preview goes to the host.
    Decided {
        approved: bool,
    },
    Committed(Commit),
    End(Outcome),
    /// Where the task's requests go when they leave the device, and the
    /// agent profile when it is not the default; written with `Started`,
    /// before any effect. A task without one stayed on the device under the
    /// default profile, as every task before scopes did.
    Scope(Scope),
}

/// What a task's model reads and may call, as the person can look it up.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Loaded {
    /// The nodes whose rules were merged, the target last.
    pub nodes: Vec<String>,
    /// The tools offered to the model.
    pub tools: Vec<String>,
    /// June makes the first calls itself, before it asks the model.
    pub looks: bool,
}

/// Who may see a task's exchanges again. An older reader refuses the
/// record by its type, and this one refuses a field it does not know, so a
/// scope never reads as wider than written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Scope {
    /// Where the requests went; none means this device.
    pub remote: Option<Remote>,
    /// The agent profile's id; none means the default profile.
    pub profile: Option<String>,
}

/// A destination off the device.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Remote {
    /// The host's route id.
    pub route: String,
    /// The host's id for the key the route used: a new key is a new account.
    pub account: String,
}

/// How a task ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// Every check passed.
    Complete,
    /// The model step's guard found nothing to report; no model call ran.
    Silent,
    /// The task stays open.
    Open(Open),
}

/// Why a task stays open.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Open {
    /// These checks failed.
    Checks(Vec<String>),
    /// A placeholder had no value.
    Missing {
        step: String,
        path: String,
    },
    /// A `for_each` name does not hold an array.
    NotArray {
        step: String,
        name: String,
    },
    /// A call's arguments do not fit its tool, so it was not dispatched.
    Invalid {
        step: String,
        call_id: String,
    },
    /// A data-step call returned an error.
    Failed {
        step: String,
        call_id: String,
    },
    /// The model step had no message and no inputs to send.
    EmptyPrompt,
    /// The model step's run ended without an answer.
    Run(RunOutcome),
    /// The next model request would break this limit, so it was not sent.
    Budget(Limit),
    /// A reply left out a count the budget needs, so no further request
    /// was sent.
    Unmetered,
    Aborted,
    /// June stopped during the task; see [`resume`].
    Interrupted,
    /// The person declined the preview.
    Declined,
    /// The target changed again after the one re-inspection.
    Stale {
        revision: u64,
    },
    /// The host refused the commit with this code.
    Refused {
        code: String,
    },
    /// June let go of the task while this preview waited for a decision.
    Awaiting(Approval),
    /// The person approved this preview, and June stopped before the host's
    /// answer was recorded: it may have been applied.
    Unsettled(Approval),
}

/// One task: a compiled node from its start to its outcome.
pub struct Task {
    spec: RunSpec,
    meter: Meter,
    /// The conversation's earlier entries that each model run starts from.
    history: Vec<Entry>,
    /// The host's own calls, made before the first request.
    opening: Vec<Call>,
    /// What the host knows to be untrue in a reply.
    refute: Option<Refute>,
    bare: Option<String>,
    variables: BTreeMap<String, Value>,
    request: Option<String>,
    /// What the person said before the model step began.
    steers: Vec<String>,
    bindings: BTreeMap<String, Value>,
    /// The step that runs next, or is running.
    next: usize,
    state: State,
    /// The model step's first prompt, kept for a re-inspection.
    first_prompt: String,
    /// A preview made in the running model step.
    pending: Option<Approval>,
    reinspected: bool,
    /// The preview a decision reopened the task for, until it is recorded.
    reopened: Option<u64>,
    /// The person's change to that preview, until it is recorded.
    changed: Option<String>,
    /// Every answered model request, across runs.
    charges: Vec<Charge>,
    /// The last request sent, for the prefix comparison.
    previous: Option<Request>,
    /// Whether the request in flight extends `previous`.
    in_flight: Option<bool>,
    /// The budget reason that stopped the run.
    overrun: Option<Open>,
    expired: bool,
    scope: Option<Scope>,
}

enum State {
    Idle,
    Steps(Batches),
    Model(Box<Run>),
    /// A preview waits for the person's decision.
    Parked {
        approval: Approval,
        answer: String,
    },
    /// The host is applying an approved preview.
    Committing {
        approval: Approval,
        answer: String,
        aborting: bool,
    },
    Checks {
        waiting: BTreeSet<String>,
        failed: BTreeSet<String>,
    },
    Done,
}

/// The calls of one data step. Read-only calls share one batch; the rest
/// go one at a time, as in the loop.
struct Batches {
    /// Every call of the step, in item order.
    ids: Vec<String>,
    waiting: VecDeque<Vec<Call>>,
    running: Vec<String>,
    results: BTreeMap<String, ToolResult>,
    aborting: bool,
}

impl Task {
    pub fn new(spec: RunSpec, meter: Meter) -> Self {
        Self {
            spec,
            meter,
            history: Vec::new(),
            opening: Vec::new(),
            refute: None,
            bare: None,
            variables: BTreeMap::new(),
            request: None,
            steers: Vec::new(),
            bindings: BTreeMap::new(),
            next: 0,
            state: State::Idle,
            first_prompt: String::new(),
            pending: None,
            reinspected: false,
            reopened: None,
            changed: None,
            charges: Vec::new(),
            previous: None,
            in_flight: None,
            overrun: None,
            expired: false,
            scope: None,
        }
    }

    /// Records `scope` when the task starts: for a task whose requests
    /// leave the device or that runs under a profile.
    pub fn scoped(mut self, scope: Scope) -> Self {
        self.scope = Some(scope);
        self
    }

    /// Starts each model run with `history`, the closed entries of the
    /// conversation's earlier tasks (see [`history`]).
    pub fn continuing(mut self, history: Vec<Entry>) -> Self {
        self.history = history;
        self
    }

    /// The conversation's earlier entries that this task continues from.
    pub fn history(&self) -> &[Entry] {
        &self.history
    }

    /// Opens the first model run with the host's own `calls` (see
    /// [`Run::opening`]).
    pub fn opening(mut self, calls: Vec<Call>) -> Self {
        self.opening = calls;
        self
    }

    /// Has the host's `refute` look at the first model run's reply (see
    /// [`Run::refute`]).
    pub fn refute(mut self, refute: Refute) -> Self {
        self.refute = Some(refute);
        self
    }

    /// Puts the person's `proposal` in the place of the one that a reopened
    /// task's preview made. It is recorded with their approval.
    pub fn change(mut self, proposal: String) -> Self {
        if let State::Parked { approval, .. } = &mut self.state {
            approval.proposal.clone_from(&proposal);
            self.changed = Some(proposal);
        }
        self
    }

    /// Lets the first model run ask once more without tools, by the text
    /// `system` (see [`Run::bare`]).
    pub fn bare(mut self, system: String) -> Self {
        self.bare = Some(system);
        self
    }

    /// The node's wall time in seconds.
    pub fn wall_s(&self) -> u32 {
        self.spec.bounds.wall_s
    }

    /// What the data steps have bound so far.
    pub fn bindings(&self) -> &BTreeMap<String, Value> {
        &self.bindings
    }

    /// True once the task has ended.
    pub fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Feeds one input and pushes the effects it causes onto `out`.
    pub fn step(&mut self, input: Input, out: &mut Vec<Effect>) {
        match input {
            Input::Start { variables, request } => {
                if matches!(self.state, State::Idle) {
                    self.start(variables, request, out);
                }
            }
            Input::ToolDone { call_id, result } => match self.state {
                State::Steps(_) => self.step_done(call_id, result, out),
                _ => self.drive(RunInput::ToolDone { call_id, result }, out),
            },
            Input::ModelDone(message) => self.model_done(message, out),
            Input::Checked(results) => self.checked(results, out),
            Input::Steer(text) => match self.state {
                State::Steps(_) => self.steers.push(text),
                _ => self.drive(RunInput::Steer(text), out),
            },
            Input::Abort => self.abort(out),
            Input::Expired => self.expire(out),
            Input::GraceOver => match self.state {
                State::Steps(_) => self.grace_over(out),
                _ => self.drive(RunInput::GraceOver, out),
            },
            Input::Proposed { result, approval } => match self.state {
                State::Steps(_) => {
                    let result = match result.terminate {
                        true => ToolResult::error(NO_WAIT),
                        false => result,
                    };
                    self.step_done(approval.call_id, result, out);
                }
                _ => self.proposed(result, approval, out),
            },
            Input::Decided(approved) => self.decided(approved, out),
            Input::Committed(commit) => self.committed(commit, out),
        }
    }

    fn start(
        &mut self,
        variables: BTreeMap<String, Value>,
        request: Option<String>,
        out: &mut Vec<Effect>,
    ) {
        out.push(Effect::Append(Record::Started {
            target: self.spec.target.clone(),
            prompt_id: self.spec.prompt_id.clone(),
            variables: variables.clone(),
            request: request.clone(),
            loaded: Some(self.loaded()),
        }));
        out.extend(self.scope.take().map(|s| Effect::Append(Record::Scope(s))));
        self.variables = variables;
        self.request = request;
        self.advance(out);
    }

    fn loaded(&self) -> Loaded {
        let nodes = self.spec.revisions.iter().map(|(node, _)| node.clone());
        let tools = self.spec.config.tools.iter();
        Loaded {
            nodes: nodes.collect(),
            tools: tools.map(|tool| tool.spec().name.clone()).collect(),
            looks: !self.opening.is_empty(),
        }
    }

    /// Runs steps from `next` until one waits on the host or the task ends.
    fn advance(&mut self, out: &mut Vec<Effect>) {
        while let Some(step) = self.spec.steps.get(self.next) {
            match step {
                Step::Tool(tool) => match self.calls(tool) {
                    Err(open) => return self.finish(Outcome::Open(open), out),
                    Ok(calls) if calls.is_empty() => {
                        if let Some(name) = &tool.bind {
                            self.bindings.insert(name.clone(), Value::Array(Vec::new()));
                        }
                        self.next += 1;
                    }
                    Ok(calls) => return self.dispatch(calls, out),
                },
                Step::Model(model) => {
                    let found = |name: &String| matches!(self.bindings.get(name), Some(Value::Array(items)) if !items.is_empty());
                    if !model.when.as_ref().is_none_or(found) {
                        return self.finish(Outcome::Silent, out);
                    }
                    let prompt = self.prompt(&model.inputs);
                    return self.start_run(prompt, out);
                }
            }
        }
        if self.spec.steps.is_empty() {
            let prompt = self.prompt(&[]);
            self.start_run(prompt, out);
        } else {
            self.check(String::new(), out);
        }
    }
}

#[cfg(test)]
mod tests;
