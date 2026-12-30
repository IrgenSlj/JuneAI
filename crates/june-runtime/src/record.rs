//! The journal's record format: one JSON object per line.
//!
//! The format is written out here by hand, not derived, so the in-memory
//! types can change without changing what journals on disk hold. Each line
//! carries its format version in `"v"`, and a reader refuses a version it
//! does not know. Optional fields are left out when absent and unknown
//! fields are ignored, so adding an optional field needs no new version.
//! Nor does adding a type: an older reader refuses its line by name. Any
//! other change does. A scope record is the exception to ignoring: a field
//! this build does not know refuses it, since dropping one could widen what
//! may see the task. `tests/fixtures/journal/` pins every shape.

use std::collections::BTreeMap;
use std::fmt;

use june_agent::{Call, Entry, Origin, Outcome as RunOutcome, Reason, ToolResult};
use june_harness::prompt::PromptId;
use june_harness::task::{Approval, Commit, Limit, Loaded, Open, Outcome, Record, Remote, Scope};
use june_llm::{Failure, Part, StopReason, Usage};
use serde_json::{Map, Value};

/// The format version this build writes and reads.
const VERSION: u64 = 1;

/// A line that is not a record this build can read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Appends `record` to `out` as one line.
pub fn encode(record: &Record, out: &mut Vec<u8>) {
    let line = Value::from(record_object(record).with("v", VERSION));
    serde_json::to_writer(&mut *out, &line).expect("JSON values always serialize to memory");
    out.push(b'\n');
}

/// Reads one line, given without its newline.
pub fn decode(line: &[u8]) -> Result<Record, Error> {
    let value: Value =
        serde_json::from_slice(line).map_err(|error| Error(format!("not JSON: {error}")))?;
    let fields = Fields::of(&value, "record")?;
    let version = fields.u64("v")?;
    if version != VERSION {
        return Err(Error(format!("record version {version} is not supported")));
    }
    record(&fields)
}

/// A JSON object being written.
struct Object(Map<String, Value>);

impl Object {
    fn plain() -> Self {
        Self(Map::new())
    }

    fn tagged(kind: &str) -> Self {
        Self::plain().with("type", kind)
    }

    fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.0.insert(key.to_owned(), value.into());
        self
    }

    fn maybe(self, key: &str, value: Option<impl Into<Value>>) -> Self {
        match value {
            Some(value) => self.with(key, value),
            None => self,
        }
    }
}

impl From<Object> for Value {
    fn from(object: Object) -> Self {
        Self::Object(object.0)
    }
}

fn record_object(record: &Record) -> Object {
    match record {
        Record::Started {
            target,
            prompt_id,
            variables,
            request,
            loaded,
        } => Object::tagged("started")
            .with("target", target.as_str())
            .with("prompt_id", prompt_id.as_str())
            .with("variables", Map::from_iter(variables.clone()))
            .maybe("request", request.as_deref())
            .maybe("loaded", loaded.as_ref().map(loaded_object)),
        Record::Dispatched { step, calls } => Object::tagged("dispatched")
            .with("step", step.as_str())
            .with("calls", calls.iter().map(call).collect::<Vec<_>>()),
        Record::Result {
            call_id,
            result,
            reason,
        } => Object::tagged("result")
            .with("call_id", call_id.as_str())
            .with("result", tool_result(result))
            .maybe("reason", reason.map(reason_name)),
        Record::Run(entry) => Object::tagged("run").with("entry", entry_value(entry)),
        Record::Checked { check, passed } => Object::tagged("checked")
            .with("check", check.as_str())
            .with("passed", *passed),
        Record::Parked(approval) => {
            Object::tagged("parked").with("approval", approval_value(approval))
        }
        Record::Reopened { preview } => Object::tagged("reopened").with("preview", *preview),
        Record::Changed { proposal } => {
            Object::tagged("changed").with("proposal", proposal.as_str())
        }
        Record::Decided { approved } => Object::tagged("decided").with("approved", *approved),
        Record::Committed(commit) => {
            Object::tagged("committed").with("commit", commit_value(commit))
        }
        Record::End(outcome) => Object::tagged("end").with("outcome", outcome_value(outcome)),
        Record::Scope(scope) => {
            let remote = scope.remote.as_ref();
            Object::tagged("scope")
                .maybe("route", remote.map(|r| r.route.as_str()))
                .maybe("account", remote.map(|r| r.account.as_str()))
                .maybe("profile", scope.profile.as_deref())
        }
    }
}

fn approval_value(approval: &Approval) -> Value {
    Object::plain()
        .with("call_id", approval.call_id.as_str())
        .with("proposal", approval.proposal.as_str())
        .with("target", approval.target.as_str())
        .with("revision", approval.revision)
        .into()
}

fn commit_value(commit: &Commit) -> Value {
    match commit {
        Commit::Done { revision } => Object::tagged("done").with("revision", *revision),
        Commit::Stale { revision } => Object::tagged("stale").with("revision", *revision),
        Commit::Refused { code } => Object::tagged("refused").with("code", code.as_str()),
    }
    .into()
}

pub(crate) fn call(call: &Call) -> Value {
    Object::plain()
        .with("id", call.id.as_str())
        .with("name", call.name.as_str())
        .with("arguments", call.arguments.clone())
        .into()
}

pub(crate) fn tool_result(result: &ToolResult) -> Value {
    Object::plain()
        .with("content", result.content.as_str())
        .with("is_error", result.is_error)
        .maybe("details", result.details.clone())
        .maybe("structured", result.structured.clone())
        .with("terminate", result.terminate)
        .into()
}

fn entry_value(entry: &Entry) -> Value {
    match entry {
        Entry::User { text, origin } => Object::tagged("user")
            .with("text", text.as_str())
            .with("origin", origin_name(*origin)),
        Entry::Assistant { parts, stop, usage } => Object::tagged("assistant")
            .with("parts", parts.iter().map(part).collect::<Vec<_>>())
            .with("stop", stop_name(*stop))
            .with("usage", usage_value(usage)),
        Entry::Dispatched { call_ids } => {
            Object::tagged("dispatched").with("call_ids", call_ids.clone())
        }
        Entry::Result {
            call_id,
            name,
            result,
            reason,
        } => Object::tagged("result")
            .with("call_id", call_id.as_str())
            .with("name", name.as_str())
            .with("result", tool_result(result))
            .maybe("reason", reason.map(reason_name)),
        Entry::Cleared { call_ids } => Object::tagged("cleared").with("call_ids", call_ids.clone()),
        Entry::Summary { text, call_ids } => Object::tagged("summary")
            .with("text", text.as_str())
            .with("call_ids", call_ids.clone()),
        Entry::Refuted { text } => Object::tagged("refuted").with("text", text.as_str()),
        Entry::Withdrawn => Object::tagged("withdrawn"),
        Entry::End(outcome) => Object::tagged("end").with("outcome", run_outcome(outcome)),
    }
    .into()
}

fn part(part: &Part) -> Value {
    match part {
        Part::Text(text) => Object::tagged("text").with("text", text.as_str()),
        Part::Thinking { text, signature } => Object::tagged("thinking")
            .with("text", text.as_str())
            .maybe("signature", signature.as_deref()),
        Part::RedactedThinking(data) => {
            Object::tagged("redacted_thinking").with("data", data.as_str())
        }
        Part::ToolCall {
            id,
            name,
            arguments,
            malformed,
        } => Object::tagged("tool_call")
            .with("id", id.as_str())
            .with("name", name.as_str())
            .with("arguments", arguments.clone())
            .maybe("malformed", malformed.as_deref()),
    }
    .into()
}

fn usage_value(usage: &Usage) -> Value {
    Object::plain()
        .maybe("input_tokens", usage.input_tokens)
        .maybe("output_tokens", usage.output_tokens)
        .maybe("cache_read_tokens", usage.cache_read_tokens)
        .maybe("cache_write_tokens", usage.cache_write_tokens)
        .into()
}

fn run_outcome(outcome: &RunOutcome) -> Value {
    let kind = match outcome {
        RunOutcome::Answered => "answered",
        RunOutcome::Cut => "cut",
        RunOutcome::Refused => "refused",
        RunOutcome::Terminated => "terminated",
        RunOutcome::Budget => "budget",
        RunOutcome::Oversized => "oversized",
        RunOutcome::Aborted => "aborted",
        RunOutcome::Interrupted => "interrupted",
        RunOutcome::Failed(failure) => {
            return Object::tagged("failed")
                .with("failure", failure_value(failure))
                .into();
        }
    };
    Object::tagged(kind).into()
}

fn failure_value(failure: &Failure) -> Value {
    match failure {
        Failure::Incomplete => Object::tagged("incomplete"),
        Failure::Empty => Object::tagged("empty"),
        Failure::Provider(message) => Object::tagged("provider").with("message", message.as_str()),
        Failure::Malformed(message) => {
            Object::tagged("malformed").with("message", message.as_str())
        }
    }
    .into()
}

fn outcome_value(outcome: &Outcome) -> Value {
    match outcome {
        Outcome::Complete => Object::tagged("complete"),
        Outcome::Silent => Object::tagged("silent"),
        Outcome::Open(open) => Object::tagged("open").with("why", open_value(open)),
    }
    .into()
}

fn open_value(open: &Open) -> Value {
    match open {
        Open::Checks(names) => Object::tagged("checks").with("names", names.clone()),
        Open::Missing { step, path } => Object::tagged("missing")
            .with("step", step.as_str())
            .with("path", path.as_str()),
        Open::NotArray { step, name } => Object::tagged("not_array")
            .with("step", step.as_str())
            .with("name", name.as_str()),
        Open::Invalid { step, call_id } => Object::tagged("invalid")
            .with("step", step.as_str())
            .with("call_id", call_id.as_str()),
        Open::Failed { step, call_id } => Object::tagged("failed")
            .with("step", step.as_str())
            .with("call_id", call_id.as_str()),
        Open::EmptyPrompt => Object::tagged("empty_prompt"),
        Open::Run(outcome) => Object::tagged("run").with("outcome", run_outcome(outcome)),
        Open::Budget(limit) => Object::tagged("budget").with("limit", limit_name(*limit)),
        Open::Unmetered => Object::tagged("unmetered"),
        Open::Aborted => Object::tagged("aborted"),
        Open::Interrupted => Object::tagged("interrupted"),
        Open::Declined => Object::tagged("declined"),
        Open::Stale { revision } => Object::tagged("stale").with("revision", *revision),
        Open::Refused { code } => Object::tagged("refused").with("code", code.as_str()),
        Open::Awaiting(approval) => {
            Object::tagged("awaiting").with("approval", approval_value(approval))
        }
        Open::Unsettled(approval) => {
            Object::tagged("unsettled").with("approval", approval_value(approval))
        }
    }
    .into()
}

fn limit_name(limit: Limit) -> &'static str {
    match limit {
        Limit::Turns => "turns",
        Limit::Tokens => "tokens",
        Limit::Money => "money",
        Limit::Wall => "wall",
    }
}

fn origin_name(origin: Origin) -> &'static str {
    match origin {
        Origin::Prompt => "prompt",
        Origin::Steer => "steer",
        Origin::FollowUp => "follow_up",
    }
}

fn stop_name(stop: StopReason) -> &'static str {
    match stop {
        StopReason::Stop => "stop",
        StopReason::Length => "length",
        StopReason::ToolUse => "tool_use",
        StopReason::Refusal => "refusal",
        StopReason::Error => "error",
        StopReason::Aborted => "aborted",
    }
}

fn reason_name(reason: Reason) -> &'static str {
    match reason {
        Reason::Rejected => "rejected",
        Reason::NotRun => "not_run",
        Reason::Aborted => "aborted",
        Reason::Interrupted => "interrupted",
    }
}

/// The fields of a JSON object being read, named in errors by `what`.
struct Fields<'a> {
    map: &'a Map<String, Value>,
    what: &'static str,
}

impl<'a> Fields<'a> {
    fn of(value: &'a Value, what: &'static str) -> Result<Self, Error> {
        match value {
            Value::Object(map) => Ok(Self { map, what }),
            _ => Err(Error(format!("{what} is not an object"))),
        }
    }

    fn fail(&self, message: fmt::Arguments<'_>) -> Error {
        Error(format!("{}: {message}", self.what))
    }

    fn get(&self, key: &str) -> Result<&'a Value, Error> {
        self.map
            .get(key)
            .ok_or_else(|| self.fail(format_args!("missing {key}")))
    }

    fn read<T>(
        &self,
        key: &str,
        read: impl FnOnce(&'a Value) -> Option<T>,
        kind: &str,
    ) -> Result<T, Error> {
        read(self.get(key)?).ok_or_else(|| self.fail(format_args!("{key} is not {kind}")))
    }

    /// An optional field: absent reads as `None`, present must be valid.
    fn maybe<T>(
        &self,
        key: &str,
        read: impl FnOnce(&Self, &str) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        if self.map.contains_key(key) {
            read(self, key).map(Some)
        } else {
            Ok(None)
        }
    }

    fn str(&self, key: &str) -> Result<&'a str, Error> {
        self.read(key, Value::as_str, "a string")
    }

    fn string(&self, key: &str) -> Result<String, Error> {
        self.str(key).map(str::to_owned)
    }

    fn bool(&self, key: &str) -> Result<bool, Error> {
        self.read(key, Value::as_bool, "a boolean")
    }

    fn u64(&self, key: &str) -> Result<u64, Error> {
        self.read(key, Value::as_u64, "an unsigned integer")
    }

    fn value(&self, key: &str) -> Result<Value, Error> {
        self.get(key).cloned()
    }

    fn array(&self, key: &str) -> Result<&'a [Value], Error> {
        self.read(key, |value| value.as_array().map(Vec::as_slice), "an array")
    }

    fn strings(&self, key: &str) -> Result<Vec<String>, Error> {
        let item = |value: &Value| value.as_str().map(str::to_owned);
        let items: Option<Vec<String>> = self.array(key)?.iter().map(item).collect();
        items.ok_or_else(|| self.fail(format_args!("{key} holds a value that is not a string")))
    }

    fn object(&self, key: &str, what: &'static str) -> Result<Self, Error> {
        Self::of(self.get(key)?, what)
    }

    fn kind(&self) -> Result<&'a str, Error> {
        self.str("type")
    }

    fn unknown(&self, key: &str, name: &str) -> Error {
        self.fail(format_args!("unknown {key} {name}"))
    }

    /// Refuses a field outside `known`.
    fn only(&self, known: &[&str]) -> Result<(), Error> {
        match self.map.keys().find(|key| !known.contains(&key.as_str())) {
            Some(key) => Err(self.unknown("field", key)),
            None => Ok(()),
        }
    }
}

fn loaded_object(loaded: &Loaded) -> Object {
    Object::plain()
        .with("nodes", loaded.nodes.clone())
        .with("tools", loaded.tools.clone())
        .with("looks", loaded.looks)
}

fn record(fields: &Fields) -> Result<Record, Error> {
    Ok(match fields.kind()? {
        "started" => Record::Started {
            target: fields.string("target")?,
            prompt_id: PromptId::parse(fields.str("prompt_id")?)
                .ok_or_else(|| fields.fail(format_args!("prompt_id is not a digest")))?,
            variables: fields
                .read("variables", Value::as_object, "an object")?
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect::<BTreeMap<_, _>>(),
            request: fields.maybe("request", Fields::string)?,
            loaded: fields.maybe("loaded", |fields, key| {
                let loaded = fields.object(key, "loaded")?;
                Ok(Loaded {
                    nodes: loaded.strings("nodes")?,
                    tools: loaded.strings("tools")?,
                    looks: loaded.bool("looks")?,
                })
            })?,
        },
        "dispatched" => Record::Dispatched {
            step: fields.string("step")?,
            calls: fields
                .array("calls")?
                .iter()
                .map(|value| call_from(&Fields::of(value, "call")?))
                .collect::<Result<_, _>>()?,
        },
        "result" => Record::Result {
            call_id: fields.string("call_id")?,
            result: tool_result_from(&fields.object("result", "result")?)?,
            reason: fields.maybe("reason", reason_from)?,
        },
        "run" => Record::Run(entry_from(&fields.object("entry", "entry")?)?),
        "checked" => Record::Checked {
            check: fields.string("check")?,
            passed: fields.bool("passed")?,
        },
        "parked" => Record::Parked(approval_from(&fields.object("approval", "approval")?)?),
        "reopened" => Record::Reopened {
            preview: fields.u64("preview")?,
        },
        "changed" => Record::Changed {
            proposal: fields.string("proposal")?,
        },
        "decided" => Record::Decided {
            approved: fields.bool("approved")?,
        },
        "committed" => Record::Committed(commit_from(&fields.object("commit", "commit")?)?),
        "end" => Record::End(outcome_from(&fields.object("outcome", "outcome")?)?),
        "scope" => Record::Scope(scope_from(fields)?),
        other => return Err(fields.unknown("type", other)),
    })
}

/// Route and account come together; neither means this device.
fn scope_from(fields: &Fields) -> Result<Scope, Error> {
    fields.only(&["account", "profile", "route", "type", "v"])?;
    let remote = if fields.map.contains_key("route") || fields.map.contains_key("account") {
        Some(Remote {
            route: fields.string("route")?,
            account: fields.string("account")?,
        })
    } else {
        None
    };
    Ok(Scope {
        remote,
        profile: fields.maybe("profile", Fields::string)?,
    })
}

fn approval_from(fields: &Fields) -> Result<Approval, Error> {
    Ok(Approval {
        call_id: fields.string("call_id")?,
        proposal: fields.string("proposal")?,
        target: fields.string("target")?,
        revision: fields.u64("revision")?,
    })
}

fn commit_from(fields: &Fields) -> Result<Commit, Error> {
    Ok(match fields.kind()? {
        "done" => Commit::Done {
            revision: fields.u64("revision")?,
        },
        "stale" => Commit::Stale {
            revision: fields.u64("revision")?,
        },
        "refused" => Commit::Refused {
            code: fields.string("code")?,
        },
        other => return Err(fields.unknown("type", other)),
    })
}

fn call_from(fields: &Fields) -> Result<Call, Error> {
    Ok(Call {
        id: fields.string("id")?,
        name: fields.string("name")?,
        arguments: fields.value("arguments")?,
    })
}

fn tool_result_from(fields: &Fields) -> Result<ToolResult, Error> {
    Ok(ToolResult {
        content: fields.string("content")?,
        is_error: fields.bool("is_error")?,
        details: fields.maybe("details", Fields::value)?,
        structured: fields.maybe("structured", Fields::value)?,
        terminate: fields.bool("terminate")?,
    })
}

fn entry_from(fields: &Fields) -> Result<Entry, Error> {
    Ok(match fields.kind()? {
        "user" => Entry::User {
            text: fields.string("text")?,
            origin: match fields.str("origin")? {
                "prompt" => Origin::Prompt,
                "steer" => Origin::Steer,
                "follow_up" => Origin::FollowUp,
                other => return Err(fields.unknown("origin", other)),
            },
        },
        "assistant" => Entry::Assistant {
            parts: fields
                .array("parts")?
                .iter()
                .map(|value| part_from(&Fields::of(value, "part")?))
                .collect::<Result<_, _>>()?,
            stop: stop_from(fields)?,
            usage: usage_from(&fields.object("usage", "usage")?)?,
        },
        "dispatched" => Entry::Dispatched {
            call_ids: fields.strings("call_ids")?,
        },
        "result" => Entry::Result {
            call_id: fields.string("call_id")?,
            name: fields.string("name")?,
            result: tool_result_from(&fields.object("result", "result")?)?,
            reason: fields.maybe("reason", reason_from)?,
        },
        "cleared" => Entry::Cleared {
            call_ids: fields.strings("call_ids")?,
        },
        "summary" => Entry::Summary {
            text: fields.string("text")?,
            call_ids: fields.strings("call_ids")?,
        },
        "refuted" => Entry::Refuted {
            text: fields.string("text")?,
        },
        "withdrawn" => Entry::Withdrawn,
        "end" => Entry::End(run_outcome_from(&fields.object("outcome", "outcome")?)?),
        other => return Err(fields.unknown("type", other)),
    })
}

fn part_from(fields: &Fields) -> Result<Part, Error> {
    Ok(match fields.kind()? {
        "text" => Part::Text(fields.string("text")?),
        "thinking" => Part::Thinking {
            text: fields.string("text")?,
            signature: fields.maybe("signature", Fields::string)?,
        },
        "redacted_thinking" => Part::RedactedThinking(fields.string("data")?),
        "tool_call" => Part::ToolCall {
            id: fields.string("id")?,
            name: fields.string("name")?,
            arguments: fields.value("arguments")?,
            malformed: fields.maybe("malformed", Fields::string)?,
        },
        other => return Err(fields.unknown("type", other)),
    })
}

fn stop_from(fields: &Fields) -> Result<StopReason, Error> {
    Ok(match fields.str("stop")? {
        "stop" => StopReason::Stop,
        "length" => StopReason::Length,
        "tool_use" => StopReason::ToolUse,
        "refusal" => StopReason::Refusal,
        "error" => StopReason::Error,
        "aborted" => StopReason::Aborted,
        other => return Err(fields.unknown("stop", other)),
    })
}

fn usage_from(fields: &Fields) -> Result<Usage, Error> {
    Ok(Usage {
        input_tokens: fields.maybe("input_tokens", Fields::u64)?,
        output_tokens: fields.maybe("output_tokens", Fields::u64)?,
        cache_read_tokens: fields.maybe("cache_read_tokens", Fields::u64)?,
        cache_write_tokens: fields.maybe("cache_write_tokens", Fields::u64)?,
    })
}

fn limit_from(fields: &Fields) -> Result<Limit, Error> {
    Ok(match fields.str("limit")? {
        "turns" => Limit::Turns,
        "tokens" => Limit::Tokens,
        "money" => Limit::Money,
        "wall" => Limit::Wall,
        other => return Err(fields.unknown("limit", other)),
    })
}

fn reason_from(fields: &Fields, key: &str) -> Result<Reason, Error> {
    Ok(match fields.str(key)? {
        "rejected" => Reason::Rejected,
        "not_run" => Reason::NotRun,
        "aborted" => Reason::Aborted,
        "interrupted" => Reason::Interrupted,
        other => return Err(fields.unknown(key, other)),
    })
}

fn run_outcome_from(fields: &Fields) -> Result<RunOutcome, Error> {
    Ok(match fields.kind()? {
        "answered" => RunOutcome::Answered,
        "cut" => RunOutcome::Cut,
        "refused" => RunOutcome::Refused,
        "terminated" => RunOutcome::Terminated,
        "budget" => RunOutcome::Budget,
        "oversized" => RunOutcome::Oversized,
        "aborted" => RunOutcome::Aborted,
        "interrupted" => RunOutcome::Interrupted,
        "failed" => RunOutcome::Failed(failure_from(&fields.object("failure", "failure")?)?),
        other => return Err(fields.unknown("type", other)),
    })
}

fn failure_from(fields: &Fields) -> Result<Failure, Error> {
    Ok(match fields.kind()? {
        "incomplete" => Failure::Incomplete,
        "empty" => Failure::Empty,
        "provider" => Failure::Provider(fields.string("message")?),
        "malformed" => Failure::Malformed(fields.string("message")?),
        other => return Err(fields.unknown("type", other)),
    })
}

fn outcome_from(fields: &Fields) -> Result<Outcome, Error> {
    Ok(match fields.kind()? {
        "complete" => Outcome::Complete,
        "silent" => Outcome::Silent,
        "open" => Outcome::Open(open_from(&fields.object("why", "why")?)?),
        other => return Err(fields.unknown("type", other)),
    })
}

fn open_from(fields: &Fields) -> Result<Open, Error> {
    Ok(match fields.kind()? {
        "checks" => Open::Checks(fields.strings("names")?),
        "missing" => Open::Missing {
            step: fields.string("step")?,
            path: fields.string("path")?,
        },
        "not_array" => Open::NotArray {
            step: fields.string("step")?,
            name: fields.string("name")?,
        },
        "invalid" => Open::Invalid {
            step: fields.string("step")?,
            call_id: fields.string("call_id")?,
        },
        "failed" => Open::Failed {
            step: fields.string("step")?,
            call_id: fields.string("call_id")?,
        },
        "empty_prompt" => Open::EmptyPrompt,
        "run" => Open::Run(run_outcome_from(&fields.object("outcome", "outcome")?)?),
        "budget" => Open::Budget(limit_from(fields)?),
        "unmetered" => Open::Unmetered,
        "aborted" => Open::Aborted,
        "interrupted" => Open::Interrupted,
        "declined" => Open::Declined,
        "stale" => Open::Stale {
            revision: fields.u64("revision")?,
        },
        "refused" => Open::Refused {
            code: fields.string("code")?,
        },
        "awaiting" => Open::Awaiting(approval_from(&fields.object("approval", "approval")?)?),
        "unsettled" => Open::Unsettled(approval_from(&fields.object("approval", "approval")?)?),
        other => return Err(fields.unknown("type", other)),
    })
}
