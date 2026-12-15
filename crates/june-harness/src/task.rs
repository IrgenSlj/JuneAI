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
//! - `Check` asks the host to run the named checks on the answer and the
//!   bindings. Results come back in `Checked`, all at once or in parts; a
//!   check reported twice or not asked for is ignored. Checks are
//!   deterministic and have no cancel: after an abort their results are
//!   ignored.
//! - `Append(Record::End)` precedes `Done`. Inputs that do not fit the
//!   state are ignored and produce no effects.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use june_agent::{
    Call, Effect as RunEffect, Entry, Input as RunInput, Outcome as RunOutcome, Reason, Run,
    ToolDef, ToolResult, text,
};
use june_llm::{Message, Part, Request};
use serde_json::{Map, Value};

use crate::node::RunSpec;
use crate::node::spec::{Arg, ITEM, Piece, Step, Template, ToolStep};
use crate::prompt::PromptId;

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
    Abort,
    /// The host's abort grace window closed.
    GraceOver,
}

/// What the task asks the host to do, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Append(Record),
    CallModel(Request),
    CancelModel,
    RunTools(Vec<Call>),
    CancelTools(Vec<String>),
    Check(Checks),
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
    End(Outcome),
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
    Aborted,
    /// June stopped during the task; see [`resume`].
    Interrupted,
}

/// One task: a compiled node from its start to its outcome.
pub struct Task {
    spec: RunSpec,
    variables: BTreeMap<String, Value>,
    request: Option<String>,
    bindings: BTreeMap<String, Value>,
    /// The step that runs next, or is running.
    next: usize,
    state: State,
}

enum State {
    Idle,
    Steps(Batches),
    Model(Box<Run>),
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
    pub fn new(spec: RunSpec) -> Self {
        Self {
            spec,
            variables: BTreeMap::new(),
            request: None,
            bindings: BTreeMap::new(),
            next: 0,
            state: State::Idle,
        }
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
            Input::ModelDone(message) => self.drive(RunInput::ModelDone(message), out),
            Input::Checked(results) => self.checked(results, out),
            Input::Abort => self.abort(out),
            Input::GraceOver => match self.state {
                State::Steps(_) => self.grace_over(out),
                _ => self.drive(RunInput::GraceOver, out),
            },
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
        }));
        self.variables = variables;
        self.request = request;
        self.advance(out);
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

    /// The step's calls, their arguments filled in and checked.
    fn calls(&self, tool: &ToolStep) -> Result<Vec<Call>, Open> {
        let step = || tool.id.clone();
        let items: Vec<Option<&Value>> = match &tool.for_each {
            None => vec![None],
            Some(name) => match self.lookup(name) {
                Some(Value::Array(items)) => items.iter().map(Some).collect(),
                _ => {
                    return Err(Open::NotArray {
                        step: step(),
                        name: name.clone(),
                    });
                }
            },
        };
        let def = self.tool(&tool.tool);
        let mut calls = Vec::with_capacity(items.len());
        for (index, item) in items.into_iter().enumerate() {
            let id = match tool.for_each {
                Some(_) => format!("{}.{index}", tool.id),
                None => tool.id.clone(),
            };
            let mut arguments = Map::new();
            for (name, arg) in &tool.args {
                let value = match arg {
                    Arg::Value(value) => value.clone(),
                    Arg::Template(template) => self
                        .render(template, item)
                        .map_err(|path| Open::Missing { step: step(), path })?,
                };
                arguments.insert(name.clone(), value);
            }
            let arguments = Value::Object(arguments);
            if !def.is_some_and(|def| def.schema().check(&arguments).is_empty()) {
                return Err(Open::Invalid {
                    step: step(),
                    call_id: id,
                });
            }
            calls.push(Call {
                id,
                name: tool.tool.clone(),
                arguments,
            });
        }
        Ok(calls)
    }

    fn tool(&self, name: &str) -> Option<&ToolDef> {
        self.spec
            .config
            .tools
            .iter()
            .find(|t| t.spec().name == name)
    }

    /// A name's value: an earlier binding, then a host variable, then a
    /// default.
    fn lookup(&self, name: &str) -> Option<&Value> {
        self.bindings
            .get(name)
            .or_else(|| self.variables.get(name))
            .or_else(|| self.spec.defaults.get(name))
    }

    /// A lone placeholder keeps its value's type. Otherwise each value is
    /// written into the text: strings as they are, the rest as JSON.
    fn render(&self, template: &Template, item: Option<&Value>) -> Result<Value, String> {
        if let [Piece::Var(path)] = template.0.as_slice() {
            return self.resolve(path, item).cloned();
        }
        let mut text = String::new();
        for piece in &template.0 {
            match piece {
                Piece::Text(literal) => text.push_str(literal),
                Piece::Var(path) => match self.resolve(path, item)? {
                    Value::String(value) => text.push_str(value),
                    value => text.push_str(&value.to_string()),
                },
            }
        }
        Ok(Value::String(text))
    }

    /// Follows a dotted path through objects and array indexes; a missing
    /// step gives the whole path back.
    fn resolve<'v>(
        &'v self,
        path: &[String],
        item: Option<&'v Value>,
    ) -> Result<&'v Value, String> {
        let missing = || path.join(".");
        let (root, rest) = path.split_first().ok_or_else(missing)?;
        let mut value = match item {
            Some(item) if root == ITEM => item,
            _ => self.lookup(root).ok_or_else(missing)?,
        };
        for segment in rest {
            let next = match value {
                Value::Object(map) => map.get(segment),
                Value::Array(items) => segment.parse().ok().and_then(|i: usize| items.get(i)),
                _ => None,
            };
            value = next.ok_or_else(missing)?;
        }
        Ok(value)
    }

    fn dispatch(&mut self, calls: Vec<Call>, out: &mut Vec<Effect>) {
        // Every call of a step names the step's one tool.
        let read_only = calls
            .first()
            .and_then(|call| self.tool(&call.name))
            .is_some_and(ToolDef::read_only);
        let ids = calls.iter().map(|call| call.id.clone()).collect();
        let waiting = if read_only {
            VecDeque::from([calls])
        } else {
            calls.into_iter().map(|call| vec![call]).collect()
        };
        self.state = State::Steps(Batches {
            ids,
            waiting,
            running: Vec::new(),
            results: BTreeMap::new(),
            aborting: false,
        });
        self.next_batch(out);
    }

    /// Dispatches the step's next batch, or binds its results after the
    /// last one.
    fn next_batch(&mut self, out: &mut Vec<Effect>) {
        let State::Steps(batches) = &mut self.state else {
            return;
        };
        let Some(calls) = batches.waiting.pop_front() else {
            return self.bind(out);
        };
        batches.running = calls.iter().map(|call| call.id.clone()).collect();
        out.push(Effect::Append(Record::Dispatched {
            step: self.spec.steps[self.next].id().to_owned(),
            calls: calls.clone(),
        }));
        out.push(Effect::RunTools(calls));
    }

    fn step_done(&mut self, call_id: String, result: ToolResult, out: &mut Vec<Effect>) {
        let State::Steps(batches) = &mut self.state else {
            return;
        };
        let Some(at) = batches.running.iter().position(|id| *id == call_id) else {
            return;
        };
        batches.running.remove(at);
        out.push(Effect::Append(Record::Result {
            call_id: call_id.clone(),
            result: result.clone(),
            reason: None,
        }));
        batches.results.insert(call_id, result);
        if !batches.running.is_empty() {
            return;
        }
        if batches.aborting {
            return self.finish(Outcome::Open(Open::Aborted), out);
        }
        let failed = batches
            .ids
            .iter()
            .find(|id| batches.results.get(*id).is_some_and(|r| r.is_error))
            .cloned();
        if let Some(call_id) = failed {
            let step = self.spec.steps[self.next].id().to_owned();
            return self.finish(Outcome::Open(Open::Failed { step, call_id }), out);
        }
        self.next_batch(out);
    }

    /// Binds the finished step's results in item order and moves on. A
    /// result binds its structured value, or else its text.
    fn bind(&mut self, out: &mut Vec<Effect>) {
        let State::Steps(batches) = &mut self.state else {
            return;
        };
        let mut results = std::mem::take(&mut batches.results);
        if let Step::Tool(tool) = &self.spec.steps[self.next]
            && let Some(name) = &tool.bind
        {
            let mut values = batches
                .ids
                .iter()
                .filter_map(|id| results.remove(id))
                .map(|r| r.structured.unwrap_or(Value::String(r.content)));
            let value = match tool.for_each {
                Some(_) => Value::Array(values.collect()),
                None => values.next().unwrap_or(Value::Null),
            };
            self.bindings.insert(name.clone(), value);
        }
        self.next += 1;
        self.advance(out);
    }

    /// The person's message, then each input binding as JSON inside a tag
    /// of its name. `<` is escaped, so a value cannot close its tag.
    fn prompt(&self, inputs: &[String]) -> String {
        let mut sections: Vec<String> = self.request.iter().cloned().collect();
        for name in inputs {
            let value = self.bindings.get(name).unwrap_or(&Value::Null);
            let json = value.to_string().replace('<', "\\u003c");
            sections.push(format!("<{name}>\n{json}\n</{name}>"));
        }
        sections.join("\n\n")
    }

    fn start_run(&mut self, prompt: String, out: &mut Vec<Effect>) {
        if prompt.is_empty() {
            return self.finish(Outcome::Open(Open::EmptyPrompt), out);
        }
        let run = Run::new(self.spec.config.clone(), Vec::new());
        self.state = State::Model(Box::new(run));
        self.drive(RunInput::Prompt(prompt), out);
    }

    /// Feeds the model step's run and passes its effects on.
    fn drive(&mut self, input: RunInput, out: &mut Vec<Effect>) {
        let State::Model(run) = &mut self.state else {
            return;
        };
        let mut effects = Vec::new();
        run.step(input, &mut effects);
        for effect in effects {
            out.push(match effect {
                RunEffect::Append(entry) => Effect::Append(Record::Run(entry)),
                RunEffect::CallModel(request) => Effect::CallModel(request),
                RunEffect::CancelModel => Effect::CancelModel,
                RunEffect::RunTools(calls) => Effect::RunTools(calls),
                RunEffect::CancelTools(ids) => Effect::CancelTools(ids),
                RunEffect::Done(end) => return self.ended(end.outcome, out),
            });
        }
    }

    fn ended(&mut self, outcome: RunOutcome, out: &mut Vec<Effect>) {
        if outcome != RunOutcome::Answered {
            return self.finish(Outcome::Open(Open::Run(outcome)), out);
        }
        let answer = match &self.state {
            State::Model(run) => answer(run.entries()),
            _ => String::new(),
        };
        self.check(answer, out);
    }

    fn check(&mut self, answer: String, out: &mut Vec<Effect>) {
        if self.spec.checks.is_empty() {
            return self.finish(Outcome::Complete, out);
        }
        self.state = State::Checks {
            waiting: self.spec.checks.clone(),
            failed: BTreeSet::new(),
        };
        out.push(Effect::Check(Checks {
            names: self.spec.checks.iter().cloned().collect(),
            answer,
            bindings: self.bindings.clone(),
        }));
    }

    fn checked(&mut self, results: BTreeMap<String, bool>, out: &mut Vec<Effect>) {
        let State::Checks { waiting, failed } = &mut self.state else {
            return;
        };
        for (check, passed) in results {
            if !waiting.remove(&check) {
                continue;
            }
            out.push(Effect::Append(Record::Checked {
                check: check.clone(),
                passed,
            }));
            if !passed {
                failed.insert(check);
            }
        }
        if !waiting.is_empty() {
            return;
        }
        let outcome = if failed.is_empty() {
            Outcome::Complete
        } else {
            Outcome::Open(Open::Checks(failed.iter().cloned().collect()))
        };
        self.finish(outcome, out);
    }

    fn abort(&mut self, out: &mut Vec<Effect>) {
        match &mut self.state {
            State::Checks { .. } => self.finish(Outcome::Open(Open::Aborted), out),
            State::Steps(batches) => {
                if !batches.aborting {
                    batches.aborting = true;
                    batches.waiting.clear();
                    out.push(Effect::CancelTools(batches.running.clone()));
                }
            }
            State::Model(_) => self.drive(RunInput::Abort, out),
            State::Idle | State::Done => {}
        }
    }

    /// Closes the data calls still running after an abort. Calls of later
    /// batches were never dispatched, so they need no `NotRun` result.
    fn grace_over(&mut self, out: &mut Vec<Effect>) {
        let State::Steps(batches) = &mut self.state else {
            return;
        };
        if !batches.aborting {
            return;
        }
        for call_id in std::mem::take(&mut batches.running) {
            out.push(Effect::Append(Record::Result {
                call_id,
                result: ToolResult::error(text::ABORTED),
                reason: Some(Reason::Aborted),
            }));
        }
        self.finish(Outcome::Open(Open::Aborted), out);
    }

    fn finish(&mut self, outcome: Outcome, out: &mut Vec<Effect>) {
        self.state = State::Done;
        out.push(Effect::Append(Record::End(outcome.clone())));
        out.push(Effect::Done(outcome));
    }
}

/// The text of the last model reply.
fn answer(entries: &[Entry]) -> String {
    let Some(Entry::Assistant { parts, .. }) = entries
        .iter()
        .rev()
        .find(|entry| matches!(entry, Entry::Assistant { .. }))
    else {
        return String::new();
    };
    parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// The records that close an unfinished last task; empty when it is
/// closed. A dispatched data call without a result is `Interrupted`; the
/// model step's run closes as [`june_agent::resume`] closes it. Nothing
/// calls a tool or a model.
pub fn resume(records: &[Record]) -> Vec<Record> {
    let start = records
        .iter()
        .rposition(|record| matches!(record, Record::End(_)))
        .map_or(0, |index| index + 1);
    let open = &records[start..];
    if open.is_empty() {
        return Vec::new();
    }
    let finished: BTreeSet<&str> = open
        .iter()
        .filter_map(|record| match record {
            Record::Result { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    let mut closing = Vec::new();
    for record in open {
        let Record::Dispatched { calls, .. } = record else {
            continue;
        };
        for call in calls.iter().filter(|c| !finished.contains(c.id.as_str())) {
            closing.push(Record::Result {
                call_id: call.id.clone(),
                result: ToolResult::error(text::INTERRUPTED),
                reason: Some(Reason::Interrupted),
            });
        }
    }
    let entries: Vec<Entry> = open
        .iter()
        .filter_map(|record| match record {
            Record::Run(entry) => Some(entry.clone()),
            _ => None,
        })
        .collect();
    closing.extend(june_agent::resume(&entries).into_iter().map(Record::Run));
    closing.push(Record::End(Outcome::Open(Open::Interrupted)));
    closing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::testing::{Files, Fixture, core, node};
    use june_agent::Origin;
    use june_llm::{StopReason, Usage};
    use serde_json::json;

    fn new_task(manifest: Value) -> Task {
        let core = core(json!({
            "tools": {"allow": ["a", "b", "w"]},
            "caveats": {"effects": ["read", "write"], "data": ["notes"], "autonomy": "ask", "egress": ["local"]},
        }));
        let mut fields = json!({"kind": "procedure"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(manifest.as_object().unwrap().clone());
        let files = Files::new().node("core", &core).node("proc", &node(fields));
        Task::new(Fixture::new().compile(&files, "proc").unwrap())
    }

    fn feed(task: &mut Task, input: Input) -> Vec<Effect> {
        let mut out = Vec::new();
        task.step(input, &mut out);
        out
    }

    fn start(task: &mut Task, request: Option<&str>) -> Vec<Effect> {
        let variables = [("today".to_owned(), json!("2026-12-15"))].into();
        let request = request.map(str::to_owned);
        feed(task, Input::Start { variables, request })
    }

    fn done(call_id: &str, structured: Value) -> Input {
        Input::ToolDone {
            call_id: call_id.into(),
            result: ToolResult {
                structured: Some(structured),
                ..ToolResult::ok("ok")
            },
        }
    }

    fn reply(text: &str, stop: StopReason) -> Input {
        Input::ModelDone(Message {
            parts: vec![Part::Text(text.into())],
            stop,
            usage: Usage::default(),
            failure: None,
        })
    }

    /// The calls of every `RunTools`, each batch as its ids.
    fn batches(effects: &[Effect]) -> Vec<Vec<&str>> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::RunTools(calls) => Some(calls.iter().map(|c| c.id.as_str()).collect()),
                _ => None,
            })
            .collect()
    }

    fn ended(effects: &[Effect]) -> Option<&Outcome> {
        effects.iter().find_map(|effect| match effect {
            Effect::Done(outcome) => Some(outcome),
            _ => None,
        })
    }

    #[test]
    fn bindings_fill_arguments_in_step_order_and_a_lone_placeholder_keeps_its_type() {
        let mut task = new_task(json!({
            "defaults": {"limit": 3, "today": "never"},
            "steps": [
                {"id": "one", "tool": "a", "args": {"from": "{today}", "n": "{limit}", "q": "at {limit}"}, "bind": "found"},
                {"id": "two", "tool": "b", "args": {"q": "{found.0.title}"}, "bind": "more"},
            ],
        }));
        let out = start(&mut task, None);
        let Effect::Append(Record::Started { variables, .. }) = &out[0] else {
            panic!("{out:?}")
        };
        assert_eq!(variables["today"], json!("2026-12-15"));
        let Effect::RunTools(calls) = &out[2] else {
            panic!("{out:?}")
        };
        assert_eq!(
            calls[0].arguments,
            json!({"from": "2026-12-15", "n": 3, "q": "at 3"}),
            "the host variable wins over the default"
        );
        assert!(
            matches!(&out[1], Effect::Append(Record::Dispatched { step, .. }) if step == "one")
        );

        let out = feed(&mut task, done("one", json!([{"title": "Dentist"}])));
        let Effect::RunTools(calls) = &out[2] else {
            panic!("{out:?}")
        };
        assert_eq!(calls[0].arguments, json!({"q": "Dentist"}));

        assert!(feed(&mut task, done("one", json!("again"))).is_empty());
        assert!(feed(&mut task, done("zzz", json!("x"))).is_empty());
        assert!(start(&mut task, None).is_empty(), "a second start");
        let out = feed(&mut task, done("two", json!("x")));
        assert_eq!(ended(&out), Some(&Outcome::Complete));
        assert_eq!(task.bindings()["more"], json!("x"));
        assert!(task.is_done());
        assert!(feed(&mut task, done("two", json!("late"))).is_empty());
    }

    #[test]
    fn for_each_reads_in_one_batch_writes_one_at_a_time_and_binds_in_item_order() {
        let steps = json!([
            {"id": "list", "tool": "a", "bind": "rows"},
            {"id": "read", "tool": "b", "for_each": "rows", "args": {"q": "{item.k}"}, "bind": "got"},
            {"id": "hold", "tool": "w", "for_each": "rows", "args": {"text": "{item.k}!"}},
        ]);
        let mut task = new_task(json!({"steps": steps}));
        start(&mut task, None);
        let out = feed(&mut task, done("list", json!([{"k": "x"}, {"k": "y"}])));
        assert_eq!(batches(&out), [["read.0", "read.1"]]);
        feed(&mut task, done("read.1", json!(1)));
        let out = feed(&mut task, done("read.0", json!(0)));
        assert_eq!(task.bindings()["got"], json!([0, 1]));
        let Effect::RunTools(calls) = &out[2] else {
            panic!("{out:?}")
        };
        assert_eq!(calls[0].arguments, json!({"text": "x!"}));
        assert_eq!(batches(&out), [["hold.0"]]);
        let out = feed(&mut task, done("hold.0", json!(null)));
        assert_eq!(batches(&out), [["hold.1"]]);
        let out = feed(&mut task, done("hold.1", json!(null)));
        assert_eq!(ended(&out), Some(&Outcome::Complete));

        let mut task = new_task(json!({"steps": steps}));
        start(&mut task, None);
        let out = feed(&mut task, done("list", json!([])));
        assert!(batches(&out).is_empty());
        assert_eq!(task.bindings()["got"], json!([]));
        assert_eq!(ended(&out), Some(&Outcome::Complete));
    }

    #[test]
    fn an_item_alone_keeps_its_type_and_inside_text_is_written_as_json() {
        let mut task = new_task(json!({"steps": [
            {"id": "list", "tool": "a", "bind": "rows"},
            {"id": "each", "tool": "b", "for_each": "rows", "args": {"q": "{item}"}},
            {"id": "note", "tool": "w", "for_each": "rows", "args": {"text": "{item.1}: {item}"}},
        ]}));
        start(&mut task, None);
        let out = feed(&mut task, done("list", json!([[1, "x"]])));
        let Effect::RunTools(calls) = &out[2] else {
            panic!("{out:?}")
        };
        assert_eq!(calls[0].arguments, json!({"q": [1, "x"]}));
        let out = feed(&mut task, done("each.0", json!(null)));
        let Effect::RunTools(calls) = &out[2] else {
            panic!("{out:?}")
        };
        assert_eq!(calls[0].arguments, json!({"text": "x: [1,\"x\"]"}));
    }

    #[test]
    fn a_step_that_cannot_run_or_fails_leaves_the_task_open() {
        let open = |steps: Value, first: Option<Value>| {
            let mut task = new_task(json!({"steps": steps}));
            let mut out = start(&mut task, None);
            if let Some(value) = first {
                out = feed(&mut task, done("one", value));
            }
            ended(&out).cloned()
        };
        let one = json!({"id": "one", "tool": "a", "bind": "found"});
        let step = |two: Value| json!([one, two]);
        let open_with = |reason: Open| Some(Outcome::Open(reason));

        let missing = step(json!({"id": "two", "tool": "b", "args": {"q": "{found.9}"}}));
        assert_eq!(
            open(missing, Some(json!([]))),
            open_with(Open::Missing {
                step: "two".into(),
                path: "found.9".into()
            })
        );
        let scalar = step(json!({"id": "two", "tool": "b", "for_each": "found"}));
        assert_eq!(
            open(scalar, Some(json!("text"))),
            open_with(Open::NotArray {
                step: "two".into(),
                name: "found".into()
            })
        );
        let invalid = json!([{"id": "one", "tool": "a", "args": {"zzz": 1}}]);
        assert_eq!(
            open(invalid, None),
            open_with(Open::Invalid {
                step: "one".into(),
                call_id: "one".into()
            })
        );

        let reads = step(json!({"id": "two", "tool": "b", "for_each": "found"}));
        let three = json!({"id": "three", "tool": "b"});
        let mut task = new_task(json!({"steps": [reads[0], reads[1], three]}));
        start(&mut task, None);
        feed(&mut task, done("one", json!([1, 2])));
        let failed = Input::ToolDone {
            call_id: "two.0".into(),
            result: ToolResult::error("down"),
        };
        let out = feed(&mut task, failed);
        assert!(ended(&out).is_none(), "the batch is still running");
        let out = feed(&mut task, done("two.1", json!(2)));
        assert!(matches!(
            &out[0],
            Effect::Append(Record::Result { call_id, reason: None, .. }) if call_id == "two.1"
        ));
        assert!(batches(&out).is_empty(), "the next step never runs");
        assert_eq!(
            ended(&out),
            open_with(Open::Failed {
                step: "two".into(),
                call_id: "two.0".into()
            })
            .as_ref()
        );

        let mut silent = new_task(json!({"kind": "task"}));
        let out = start(&mut silent, None);
        assert_eq!(ended(&out), open_with(Open::EmptyPrompt).as_ref());
    }

    #[test]
    fn a_task_without_steps_asks_the_model_and_a_failed_check_keeps_it_open() {
        let mut task = new_task(json!({"kind": "task", "tests": ["ok"]}));
        let out = start(&mut task, Some("Plan my week."));
        assert!(matches!(
            &out[1],
            Effect::Append(Record::Run(Entry::User { text, origin: Origin::Prompt })) if text == "Plan my week."
        ));
        assert!(matches!(out[2], Effect::CallModel(_)));
        let out = feed(&mut task, reply("Done.", StopReason::Stop));
        let Some(Effect::Check(checks)) = out.last() else {
            panic!("{out:?}")
        };
        assert_eq!(checks.names, ["ok"]);
        assert_eq!(checks.answer, "Done.");
        assert!(!task.is_done());
        let check = |passed| Input::Checked([("ok".to_owned(), passed)].into());
        let out = feed(&mut task, check(false));
        assert_eq!(
            ended(&out),
            Some(&Outcome::Open(Open::Checks(vec!["ok".into()])))
        );
        assert!(feed(&mut task, check(true)).is_empty());

        let mut aborted = new_task(json!({"kind": "task", "tests": ["ok"]}));
        start(&mut aborted, Some("Plan my week."));
        feed(&mut aborted, reply("Done.", StopReason::Stop));
        let out = feed(&mut aborted, Input::Abort);
        assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
        assert!(feed(&mut aborted, check(true)).is_empty());

        let mut refused = new_task(json!({"kind": "task"}));
        start(&mut refused, Some("Plan my week."));
        let out = feed(&mut refused, reply("No.", StopReason::Refusal));
        assert_eq!(
            ended(&out),
            Some(&Outcome::Open(Open::Run(RunOutcome::Refused)))
        );
        assert!(!out.iter().any(|e| matches!(e, Effect::Check(_))));
    }

    #[test]
    fn the_model_step_runs_its_own_tools_and_an_abort_goes_to_the_run() {
        let call = Part::ToolCall {
            id: "c1".into(),
            name: "a".into(),
            arguments: json!({"q": "x"}),
            malformed: None,
        };
        let uses_a_tool = Input::ModelDone(Message {
            parts: vec![call],
            stop: StopReason::ToolUse,
            usage: Usage::default(),
            failure: None,
        });
        let mut task = new_task(json!({"kind": "task"}));
        start(&mut task, Some("Find x."));
        let out = feed(&mut task, uses_a_tool);
        assert!(matches!(
            &out[1],
            Effect::Append(Record::Run(Entry::Dispatched { call_ids })) if call_ids == &["c1"]
        ));
        assert_eq!(batches(&out), [["c1"]]);
        let out = feed(&mut task, done("c1", json!("found")));
        assert!(matches!(out.last(), Some(Effect::CallModel(_))));
        let out = feed(&mut task, reply("x is found.", StopReason::Stop));
        assert_eq!(ended(&out), Some(&Outcome::Complete));

        let mut task = new_task(json!({"kind": "task"}));
        assert!(feed(&mut task, Input::Abort).is_empty(), "before start");
        start(&mut task, Some("Find x."));
        assert_eq!(feed(&mut task, Input::Abort), [Effect::CancelModel]);
        let out = feed(&mut task, reply("", StopReason::Aborted));
        assert_eq!(
            ended(&out),
            Some(&Outcome::Open(Open::Run(RunOutcome::Aborted)))
        );
    }

    #[test]
    fn an_abort_cancels_running_data_calls_and_closes_the_rest_at_grace() {
        let steps = json!([
            {"id": "list", "tool": "a", "bind": "rows"},
            {"id": "read", "tool": "b", "for_each": "rows", "bind": "got"},
        ]);
        let mut task = new_task(json!({"steps": steps}));
        start(&mut task, None);
        feed(&mut task, done("list", json!([1, 2])));
        let out = feed(&mut task, Input::Abort);
        assert_eq!(
            out,
            [Effect::CancelTools(vec!["read.0".into(), "read.1".into()])]
        );
        assert!(feed(&mut task, Input::Abort).is_empty());
        feed(&mut task, done("read.0", json!(0)));
        let out = feed(&mut task, Input::GraceOver);
        assert!(matches!(
            &out[0],
            Effect::Append(Record::Result { call_id, reason: Some(Reason::Aborted), .. }) if call_id == "read.1"
        ));
        assert_eq!(ended(&out), Some(&Outcome::Open(Open::Aborted)));
    }

    #[test]
    fn resume_closes_dispatched_calls_and_the_run_as_interrupted() {
        let mut task = new_task(json!({"steps": [{"id": "one", "tool": "a", "bind": "found"}]}));
        let records: Vec<Record> = start(&mut task, None)
            .into_iter()
            .filter_map(|effect| match effect {
                Effect::Append(record) => Some(record),
                _ => None,
            })
            .collect();
        let closing = resume(&records);
        assert_eq!(
            closing,
            [
                Record::Result {
                    call_id: "one".into(),
                    result: ToolResult::error(text::INTERRUPTED),
                    reason: Some(Reason::Interrupted),
                },
                Record::End(Outcome::Open(Open::Interrupted)),
            ]
        );
        let mut closed = records.clone();
        closed.extend(closing);
        assert!(resume(&closed).is_empty());

        let mut partial = new_task(json!({"steps": [
            {"id": "list", "tool": "a", "bind": "rows"},
            {"id": "read", "tool": "b", "for_each": "rows"},
        ]}));
        let mut effects = start(&mut partial, None);
        effects.extend(feed(&mut partial, done("list", json!([1, 2]))));
        effects.extend(feed(&mut partial, done("read.0", json!(0))));
        let records: Vec<Record> = effects
            .into_iter()
            .filter_map(|effect| match effect {
                Effect::Append(record) => Some(record),
                _ => None,
            })
            .collect();
        let closing = resume(&records);
        let closed: Vec<&str> = closing
            .iter()
            .filter_map(|record| match record {
                Record::Result { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(closed, ["read.1"]);

        let answered = [
            records[0].clone(),
            Record::Run(Entry::End(RunOutcome::Answered)),
        ];
        assert_eq!(
            resume(&answered),
            [Record::End(Outcome::Open(Open::Interrupted))],
            "a crash during checks"
        );

        let user = Record::Run(Entry::User {
            text: "hi".into(),
            origin: Origin::Prompt,
        });
        let closing = resume(&[records[0].clone(), user]);
        assert_eq!(
            closing,
            [
                Record::Run(Entry::End(RunOutcome::Interrupted)),
                Record::End(Outcome::Open(Open::Interrupted)),
            ]
        );
    }
}
