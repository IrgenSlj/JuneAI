//! A small synchronous host for the loop: a faux provider, fake tools and
//! a script of injected inputs.

use std::collections::{HashMap, VecDeque};

use june_agent::{Call, Config, Effect, End, Entry, Input, Run, ToolDef, ToolEffect, ToolResult};
use june_llm::{Event, FauxProvider, Request, Script, ToolSpec};
use serde_json::json;

/// A fake tool. `None` means the call never reports.
pub type ToolFn = Box<dyn FnMut(&Call) -> Option<ToolResult>>;

/// When a hook fires: after the nth model call, the nth tool dispatch, or
/// when the loop cancels tools.
#[derive(Clone, Copy, Debug)]
pub enum Trigger {
    Model(usize),
    Tools(usize),
    CancelTools,
}

/// The order in which a group's calls report.
#[derive(Clone, Copy, Debug)]
pub enum Order {
    Model,
    Reverse,
}

pub struct Driver {
    pub run: Run,
    pub faux: FauxProvider,
    tools: HashMap<String, ToolFn>,
    pub inbox: VecDeque<Input>,
    hooks: Vec<(Trigger, Vec<Input>)>,
    pub order: Order,
    pub requests: Vec<Request>,
    pub summaries: Vec<Request>,
    pub effects: Vec<Effect>,
    pub dispatched: Vec<Vec<String>>,
    pub end: Option<End>,
    done_count: usize,
    model_calls: usize,
    tool_runs: usize,
}

impl Driver {
    pub fn new(config: Config, history: Vec<Entry>, replies: Vec<Script>) -> Self {
        Self {
            run: Run::new(config, history),
            faux: FauxProvider::new(replies),
            tools: HashMap::new(),
            inbox: VecDeque::new(),
            hooks: Vec::new(),
            order: Order::Model,
            requests: Vec::new(),
            summaries: Vec::new(),
            effects: Vec::new(),
            dispatched: Vec::new(),
            end: None,
            done_count: 0,
            model_calls: 0,
            tool_runs: 0,
        }
    }

    pub fn tool(&mut self, name: &str, tool: ToolFn) {
        self.tools.insert(name.to_owned(), tool);
    }

    pub fn hook(&mut self, trigger: Trigger, inputs: Vec<Input>) {
        self.hooks.push((trigger, inputs));
    }

    /// Delivers `first`, then every response and injected input until the
    /// inbox is empty.
    pub fn run_all(&mut self, first: Input) {
        self.send(first);
        while let Some(input) = self.inbox.pop_front() {
            self.send(input);
        }
    }

    /// Steps the loop and performs its effects.
    pub fn send(&mut self, input: Input) {
        let before = self.run.entries().len();
        let mut out = Vec::new();
        self.run.step(input, &mut out);
        let appended: Vec<&Entry> = out
            .iter()
            .filter_map(|effect| match effect {
                Effect::Append(entry) => Some(entry),
                _ => None,
            })
            .collect();
        let tail: Vec<&Entry> = self.run.entries()[before..].iter().collect();
        assert_eq!(appended, tail, "appends match the entries");
        for effect in &out {
            self.perform(effect);
        }
        self.effects.extend(out);
    }

    fn hook_inputs(&self, trigger: Trigger) -> Vec<Input> {
        self.hooks
            .iter()
            .filter(|(at, _)| match (at, trigger) {
                (Trigger::Model(a), Trigger::Model(b)) => *a == b,
                (Trigger::Tools(a), Trigger::Tools(b)) => *a == b,
                (Trigger::CancelTools, Trigger::CancelTools) => true,
                _ => false,
            })
            .flat_map(|(_, inputs)| inputs.clone())
            .collect()
    }

    fn queue_front(&mut self, items: Vec<Input>) {
        for item in items.into_iter().rev() {
            self.inbox.push_front(item);
        }
    }

    fn perform(&mut self, effect: &Effect) {
        match effect {
            Effect::Append(_) | Effect::CancelModel => {}
            Effect::CallModel(request) => {
                self.requests.push(request.clone());
                let events = self.faux.respond(request);
                let Some(Event::Done(message)) = events.into_iter().last() else {
                    panic!("faux ends with done")
                };
                let mut items = self.hook_inputs(Trigger::Model(self.model_calls));
                items.push(Input::ModelDone(message));
                self.model_calls += 1;
                self.queue_front(items);
            }
            Effect::Summarise(request) => {
                self.summaries.push(request.clone());
                let events = self.faux.respond(request);
                let Some(Event::Done(message)) = events.into_iter().last() else {
                    panic!("faux ends with done")
                };
                self.inbox.push_front(Input::ModelDone(message));
            }
            Effect::RunTools(calls) => {
                self.dispatched
                    .push(calls.iter().map(|call| call.id.clone()).collect());
                let mut ordered = calls.clone();
                if matches!(self.order, Order::Reverse) {
                    ordered.reverse();
                }
                let mut items = self.hook_inputs(Trigger::Tools(self.tool_runs));
                self.tool_runs += 1;
                for call in &ordered {
                    let tool = self.tools.get_mut(&call.name).expect("a fake tool");
                    if let Some(result) = tool(call) {
                        items.push(Input::ToolDone {
                            call_id: call.id.clone(),
                            result,
                        });
                    }
                }
                self.queue_front(items);
            }
            Effect::CancelTools(_) => {
                for input in self.hook_inputs(Trigger::CancelTools) {
                    self.inbox.push_back(input);
                }
            }
            Effect::Done(end) => {
                self.done_count += 1;
                self.end = Some(end.clone());
            }
        }
    }

    pub fn done_count(&self) -> usize {
        self.done_count
    }

    pub fn run_tools_calls(&self) -> Vec<Vec<String>> {
        self.effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::RunTools(calls) => Some(calls.iter().map(|c| c.id.clone()).collect()),
                _ => None,
            })
            .collect()
    }
}

pub fn def(name: &str, effects: Vec<ToolEffect>) -> ToolDef {
    ToolDef::new(
        ToolSpec {
            name: name.to_owned(),
            description: format!("synthetic tool {name}"),
            parameters: json!({"type": "object", "additionalProperties": {}}),
        },
        effects,
    )
    .expect("the synthetic schema compiles")
}

pub fn config(tools: Vec<ToolDef>) -> Config {
    Config {
        model: "faux".to_owned(),
        system: None,
        tools,
        max_tokens: None,
        disable_thinking: false,
        turn_limit: None,
        context: None,
        earlier: None,
    }
}

/// A fake tool that answers `{name} ok`.
pub fn ok_tool(name: &str) -> ToolFn {
    let text = format!("{name} ok");
    Box::new(move |_| Some(ToolResult::ok(&text)))
}
