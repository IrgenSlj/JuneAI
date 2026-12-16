//! The `script` tool: one bounded program over the task's read-only tools.
//!
//! The model sends a [`Vm`] program. Each call it yields goes through
//! [`Tools`], so a withdrawn grant refuses it as it would a direct call.
//! Only the returned value reaches the model; every subcall, with its
//! arguments and full result, goes to the result's details. A subcall that
//! fails or is refused, and any program error, ends the script with an error
//! result and no further subcall. Write tools are not offered to scripts:
//! write subcalls wait for a use.

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_harness::script::{Vm, VmError, Yield};
use june_llm::ToolSpec;
use serde_json::{Value, json};

use crate::record;
use crate::tools::{Answer, Tools};

/// The tool name the model calls.
pub const NAME: &str = "script";

const DESCRIPTION: &str = "Run a small program over your read-only tools and \
get back only its result. `program` is a list of steps on a stack, each an \
object such as {\"op\":\"push\",\"value\":1}. Ops: push {value}; pop; get \
(pops a key or index, then an object or array); len; array {count}; object \
{keys}; load {slot} and store {slot}, slots 0 to 15; add, subtract and less \
on integers; equal; jump {to} and jump_if_false {to}, by step index; call \
{name} (pops the arguments object, pushes the tool's structured result); \
return.";

/// The script tool's limits and the tools its programs may call.
pub struct Script {
    tools: Vec<ToolDef>,
    fuel: u32,
    calls: u32,
}

impl Script {
    /// Programs may call the read-only tools among `tools`, which should be
    /// the ones the task offers, and run at most `fuel` steps and `calls`
    /// subcalls.
    pub fn new(tools: &[ToolDef], fuel: u32, calls: u32) -> Self {
        let tools = tools
            .iter()
            .filter(|tool| tool.read_only() && tool.spec().name != NAME)
            .cloned()
            .collect();
        Self { tools, fuel, calls }
    }

    /// The definition offered to the model.
    pub fn def() -> ToolDef {
        let spec = ToolSpec {
            name: NAME.into(),
            description: DESCRIPTION.into(),
            parameters: json!({
                "type": "object",
                "properties": {"program": {"type": "array", "items": step()}},
                "required": ["program"],
                "additionalProperties": false,
            }),
        };
        ToolDef::new(spec, vec![ToolEffect::Read]).expect("the script schema compiles")
    }

    /// Runs the program in `call`, dispatching each subcall through `tools`.
    pub(crate) fn run(&self, call: &Call, tools: &mut Tools) -> ToolResult {
        let mut subcalls = Vec::new();
        let outcome = self.drive(call, tools, &mut subcalls);
        let mut result = match outcome {
            Ok(value) => ToolResult {
                content: value.to_string(),
                structured: Some(value),
                ..ToolResult::ok("")
            },
            Err(reason) => ToolResult::error(&format!("Script stopped: {reason}.")),
        };
        result.details = Some(json!({ "calls": subcalls }));
        result
    }

    fn drive(
        &self,
        call: &Call,
        tools: &mut Tools,
        subcalls: &mut Vec<Value>,
    ) -> Result<Value, String> {
        let program = call.arguments.get("program").unwrap_or(&Value::Null);
        let source = serde_json::to_vec(program).map_err(|_| describe(VmError::InvalidProgram))?;
        let mut vm = Vm::new(&source, &self.tools, self.fuel, self.calls).map_err(describe)?;
        loop {
            let (id, name, arguments) = match vm.step().map_err(describe)? {
                Yield::Returned(value) => return Ok(value),
                Yield::Call {
                    id,
                    name,
                    arguments,
                } => (id, name, arguments),
            };
            let subcall = Call {
                id: format!("{}.{id}", call.id),
                name,
                arguments,
            };
            let result = match tools.answer(&subcall) {
                Answer::Done(result) => result,
                Answer::Proposed { .. } => ToolResult::error("June refused: a write waits."),
            };
            subcalls.push(json!({
                "call": record::call(&subcall),
                "result": record::tool_result(&result),
            }));
            if result.is_error {
                return Err(format!("`{}` failed: {}", subcall.name, result.content));
            }
            let value = result
                .structured
                .ok_or_else(|| format!("`{}` returned no structured value", subcall.name))?;
            vm.resume(id, value).map_err(describe)?;
        }
    }
}

/// One program step: an op and the operand it takes, if any.
fn step() -> Value {
    let index = json!({"type": "integer", "minimum": 0});
    json!({
        "type": "object",
        "properties": {
            "op": {"enum": [
                "push", "pop", "get", "len", "array", "object", "load", "store", "add",
                "subtract", "equal", "less", "jump", "jump_if_false", "call", "return",
            ]},
            "value": true,
            "count": index,
            "keys": {"type": "array", "items": {"type": "string"}},
            "slot": {"type": "integer", "minimum": 0, "maximum": 15},
            "to": index,
            "name": {"type": "string"},
        },
        "required": ["op"],
        "additionalProperties": false,
    })
}

fn describe(error: VmError) -> String {
    match error {
        VmError::ProgramSize => "the program is over 64 KiB",
        VmError::InvalidProgram => "the program is not valid",
        VmError::Fuel => "it ran out of steps",
        VmError::CallBudget => "it made too many tool calls",
        VmError::Stack => "the stack ran empty or full",
        VmError::ValueSize => "a value is too large",
        VmError::Type => "a value has the wrong type",
        VmError::MissingValue => "a value is missing",
        VmError::Arithmetic => "a number overflowed",
        VmError::UnavailableTool => "it called a tool scripts cannot use",
        VmError::InvalidArguments => "a call's arguments do not fit the tool",
        VmError::AwaitingResult | VmError::WrongResult | VmError::Finished => {
            "the program was resumed out of order"
        }
    }
    .into()
}
