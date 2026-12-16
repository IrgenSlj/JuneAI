use std::collections::{BTreeMap, VecDeque};

use june_agent::{Call, ToolDef, ToolResult};
use serde_json::{Map, Value};

use crate::node::spec::{Arg, ITEM, Piece, Step, Template, ToolStep};

use super::{Batches, Effect, Open, Outcome, Record, State, Task};

impl Task {
    /// The step's calls, their arguments filled in and checked.
    pub(super) fn calls(&self, tool: &ToolStep) -> Result<Vec<Call>, Open> {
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

    pub(super) fn dispatch(&mut self, calls: Vec<Call>, out: &mut Vec<Effect>) {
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

    pub(super) fn step_done(&mut self, call_id: String, result: ToolResult, out: &mut Vec<Effect>) {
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
            return self.finish(Outcome::Open(self.aborted()), out);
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
}
