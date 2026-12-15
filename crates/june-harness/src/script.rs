//! A bounded JSON bytecode VM for composing scoped tool calls.
//!
//! The VM yields call intents. Only the runtime can dispatch them, after
//! recording the request and checking live grants, approval and host scope.

use june_agent::ToolDef;
use serde::Deserialize;
use serde_json::{Map, Value};

const MAX_PROGRAM_BYTES: usize = 64 * 1024;
const MAX_VALUE_BYTES: usize = 16 * 1024;
const MAX_VALUE_DEPTH: usize = 32;
const MAX_STACK: usize = 32;
const LOCALS: usize = 16;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Op {
    Push { value: Value },
    Pop,
    Get,
    Len,
    Array { count: usize },
    Object { keys: Vec<String> },
    Load { slot: usize },
    Store { slot: usize },
    Add,
    Subtract,
    Equal,
    Less,
    Jump { to: usize },
    JumpIfFalse { to: usize },
    Call { name: String },
    Return,
}

/// One execution, with independently bounded instructions and calls.
pub struct Vm<'a> {
    code: Vec<Op>,
    tools: &'a [ToolDef],
    pc: usize,
    fuel: u32,
    calls_left: u32,
    call_id: u32,
    stack: Vec<Value>,
    locals: [Option<Value>; LOCALS],
    state: State,
}

enum State {
    Ready,
    Waiting(u32),
    Finished,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Yield {
    /// The caller must pass this intent through normal tool dispatch.
    Call {
        id: u32,
        name: String,
        arguments: Value,
    },
    Returned(Value),
}

#[derive(Debug, Eq, PartialEq)]
pub enum VmError {
    ProgramSize,
    InvalidProgram,
    Fuel,
    CallBudget,
    Stack,
    ValueSize,
    Type,
    MissingValue,
    Arithmetic,
    UnavailableTool,
    InvalidArguments,
    AwaitingResult,
    WrongResult,
    Finished,
}

impl<'a> Vm<'a> {
    /// Parse bytecode and validate its control-flow targets and local slots.
    pub fn new(
        source: &[u8],
        tools: &'a [ToolDef],
        fuel: u32,
        calls: u32,
    ) -> Result<Self, VmError> {
        if source.len() > MAX_PROGRAM_BYTES {
            return Err(VmError::ProgramSize);
        }
        let code: Vec<Op> = serde_json::from_slice(source).map_err(|_| VmError::InvalidProgram)?;
        if code.is_empty()
            || code.iter().any(|op| match op {
                Op::Jump { to } | Op::JumpIfFalse { to } => *to >= code.len(),
                Op::Load { slot } | Op::Store { slot } => *slot >= LOCALS,
                Op::Array { count } => *count > MAX_STACK,
                Op::Object { keys } => keys.len() > MAX_STACK,
                _ => false,
            })
        {
            return Err(VmError::InvalidProgram);
        }
        Ok(Self {
            code,
            tools,
            pc: 0,
            fuel,
            calls_left: calls,
            call_id: 0,
            stack: Vec::new(),
            locals: std::array::from_fn(|_| None),
            state: State::Ready,
        })
    }

    /// Runs to a return, a tool intent or a terminal error.
    pub fn step(&mut self) -> Result<Yield, VmError> {
        match self.state {
            State::Waiting(_) => return Err(VmError::AwaitingResult),
            State::Finished => return Err(VmError::Finished),
            State::Ready => {}
        }
        let result = self.run();
        if result.is_err() {
            self.state = State::Finished;
        }
        result
    }

    /// Resume with the bounded structured result of the matching tool intent.
    pub fn resume(&mut self, id: u32, result: Value) -> Result<(), VmError> {
        if !matches!(self.state, State::Waiting(expected) if id == expected) {
            return Err(VmError::WrongResult);
        }
        match push(&mut self.stack, result) {
            Ok(()) => {
                self.state = State::Ready;
                Ok(())
            }
            Err(error) => {
                self.state = State::Finished;
                Err(error)
            }
        }
    }

    fn run(&mut self) -> Result<Yield, VmError> {
        loop {
            self.fuel = self.fuel.checked_sub(1).ok_or(VmError::Fuel)?;
            let op = self.code.get(self.pc).ok_or(VmError::InvalidProgram)?;
            self.pc += 1;
            match op {
                Op::Push { value } => push(&mut self.stack, value.clone())?,
                Op::Pop => {
                    pop(&mut self.stack)?;
                }
                Op::Get => {
                    let key = pop(&mut self.stack)?;
                    let mut value = pop(&mut self.stack)?;
                    let selected = match &mut value {
                        Value::Object(object) => object.remove(key.as_str().ok_or(VmError::Type)?),
                        Value::Array(array) => {
                            let index = key.as_u64().and_then(|n| usize::try_from(n).ok());
                            index
                                .and_then(|index| array.get_mut(index))
                                .map(Value::take)
                        }
                        _ => return Err(VmError::Type),
                    }
                    .ok_or(VmError::MissingValue)?;
                    push(&mut self.stack, selected)?;
                }
                Op::Len => {
                    let len = match pop(&mut self.stack)? {
                        Value::Array(array) => array.len(),
                        Value::Object(object) => object.len(),
                        Value::String(text) => text.chars().count(),
                        _ => return Err(VmError::Type),
                    };
                    push(&mut self.stack, Value::from(len))?;
                }
                Op::Array { count } => {
                    let values = take(&mut self.stack, *count)?;
                    push(&mut self.stack, Value::Array(values))?;
                }
                Op::Object { keys } => {
                    let values = take(&mut self.stack, keys.len())?;
                    let object: Map<String, Value> = keys.iter().cloned().zip(values).collect();
                    if object.len() != keys.len() {
                        return Err(VmError::InvalidProgram);
                    }
                    push(&mut self.stack, Value::Object(object))?;
                }
                Op::Load { slot } => {
                    let value = self.locals[*slot].clone().ok_or(VmError::MissingValue)?;
                    push(&mut self.stack, value)?;
                }
                Op::Store { slot } => self.locals[*slot] = Some(pop(&mut self.stack)?),
                Op::Add | Op::Subtract | Op::Less => {
                    let right = pop(&mut self.stack)?.as_i64().ok_or(VmError::Type)?;
                    let left = pop(&mut self.stack)?.as_i64().ok_or(VmError::Type)?;
                    let value = match op {
                        Op::Add => Value::from(left.checked_add(right).ok_or(VmError::Arithmetic)?),
                        Op::Subtract => {
                            Value::from(left.checked_sub(right).ok_or(VmError::Arithmetic)?)
                        }
                        _ => Value::Bool(left < right),
                    };
                    push(&mut self.stack, value)?;
                }
                Op::Equal => {
                    let right = pop(&mut self.stack)?;
                    let left = pop(&mut self.stack)?;
                    push(&mut self.stack, Value::Bool(left == right))?;
                }
                Op::Jump { to } => self.pc = *to,
                Op::JumpIfFalse { to } => {
                    if !pop(&mut self.stack)?.as_bool().ok_or(VmError::Type)? {
                        self.pc = *to;
                    }
                }
                Op::Call { name } => {
                    let tool = self
                        .tools
                        .iter()
                        .find(|tool| tool.spec().name == *name)
                        .ok_or(VmError::UnavailableTool)?;
                    let arguments = pop(&mut self.stack)?;
                    if !tool.schema().check(&arguments).is_empty() {
                        return Err(VmError::InvalidArguments);
                    }
                    self.calls_left = self.calls_left.checked_sub(1).ok_or(VmError::CallBudget)?;
                    self.call_id += 1;
                    self.state = State::Waiting(self.call_id);
                    return Ok(Yield::Call {
                        id: self.call_id,
                        name: name.clone(),
                        arguments,
                    });
                }
                Op::Return => {
                    self.state = State::Finished;
                    return Ok(Yield::Returned(pop(&mut self.stack)?));
                }
            }
        }
    }
}

fn pop(stack: &mut Vec<Value>) -> Result<Value, VmError> {
    stack.pop().ok_or(VmError::Stack)
}

fn take(stack: &mut Vec<Value>, count: usize) -> Result<Vec<Value>, VmError> {
    let start = stack.len().checked_sub(count).ok_or(VmError::Stack)?;
    Ok(stack.split_off(start))
}

fn push(stack: &mut Vec<Value>, value: Value) -> Result<(), VmError> {
    if stack.len() >= MAX_STACK {
        return Err(VmError::Stack);
    }
    let mut budget = MAX_VALUE_BYTES;
    check_value(&value, MAX_VALUE_DEPTH, &mut budget)?;
    let bytes = serde_json::to_vec(&value).map_err(|_| VmError::ValueSize)?;
    if bytes.len() > MAX_VALUE_BYTES {
        return Err(VmError::ValueSize);
    }
    stack.push(value);
    Ok(())
}

fn check_value(value: &Value, depth: usize, budget: &mut usize) -> Result<(), VmError> {
    let next_depth = depth.checked_sub(1).ok_or(VmError::ValueSize)?;
    *budget = budget.checked_sub(1).ok_or(VmError::ValueSize)?;
    match value {
        Value::Array(values) => {
            for value in values {
                check_value(value, next_depth, budget)?;
            }
        }
        Value::Object(object) => {
            for (key, value) in object {
                *budget = budget.checked_sub(key.len()).ok_or(VmError::ValueSize)?;
                check_value(value, next_depth, budget)?;
            }
        }
        Value::String(value) => {
            *budget = budget.checked_sub(value.len()).ok_or(VmError::ValueSize)?;
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use june_agent::ToolEffect;
    use june_llm::ToolSpec;
    use serde_json::json;

    #[test]
    fn typed_tool_call_yields_once_and_resumes_with_the_matching_result() {
        let tool = ToolDef::new(
            ToolSpec {
                name: "calendar".into(),
                description: "Read a calendar".into(),
                parameters: json!({"type": "object", "additionalProperties": false}),
            },
            vec![ToolEffect::Read],
        )
        .unwrap();
        let script = br#"[
            {"op":"push","value":{}},{"op":"call","name":"calendar"},
            {"op":"push","value":"events"},{"op":"get"},{"op":"len"},{"op":"return"}
        ]"#;
        let tools = std::slice::from_ref(&tool);
        let mut vm = Vm::new(script, tools, 8, 1).unwrap();
        assert_eq!(
            vm.step(),
            Ok(Yield::Call {
                id: 1,
                name: "calendar".into(),
                arguments: json!({})
            })
        );
        assert_eq!(vm.step(), Err(VmError::AwaitingResult));
        assert_eq!(vm.resume(2, json!({})), Err(VmError::WrongResult));
        vm.resume(1, json!({"events": ["a", "b"]})).unwrap();
        assert_eq!(vm.step(), Ok(Yield::Returned(json!(2))));
        assert_eq!(
            Vm::new(script, &[], 8, 1).unwrap().step(),
            Err(VmError::UnavailableTool)
        );
        assert_eq!(
            Vm::new(script, tools, 8, 0).unwrap().step(),
            Err(VmError::CallBudget)
        );
    }

    #[test]
    fn loops_use_shared_fuel_and_control_flow_targets_are_checked() {
        let program = br#"[
            {"op":"push","value":0},{"op":"store","slot":0},
            {"op":"load","slot":0},{"op":"push","value":3},{"op":"less"},
            {"op":"jump_if_false","to":11},{"op":"load","slot":0},{"op":"push","value":1},
            {"op":"add"},{"op":"store","slot":0},{"op":"jump","to":2},
            {"op":"load","slot":0},{"op":"return"}
        ]"#;
        assert_eq!(
            Vm::new(program, &[], 40, 0).unwrap().step(),
            Ok(Yield::Returned(json!(3)))
        );
        assert_eq!(
            Vm::new(program, &[], 15, 0).unwrap().step(),
            Err(VmError::Fuel)
        );
        assert!(matches!(
            Vm::new(br#"[{"op":"jump","to":1}]"#, &[], 1, 0),
            Err(VmError::InvalidProgram)
        ));
    }
}
