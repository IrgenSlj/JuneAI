//! `node.json`: the closed manifest beside a node's `SKILL.md`.
//!
//! Absent constraints leave a node's ancestors in charge; present ones can
//! only narrow them when the library merges a lineage.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Deserialize;
use serde_json::Value;

/// The manifest version this build reads.
pub const SCHEMA: u64 = 1;

/// One parsed and locally valid `node.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    pub schema: u64,
    pub kind: NodeKind,
    #[serde(default)]
    pub parents: Vec<String>,
    #[serde(default)]
    pub uses: Vec<Use>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    pub tools: Option<ToolScope>,
    pub caveats: Option<Caveats>,
    pub budget: Option<Budget>,
    #[serde(default)]
    pub defaults: BTreeMap<String, Value>,
    /// Read apart from the other fields so step errors keep their type.
    #[serde(skip)]
    pub steps: Vec<Step>,
    #[serde(default)]
    pub tests: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeKind {
    Core,
    Domain,
    Procedure,
    Task,
}

/// Another node this one refers to.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Use {
    pub node: String,
}

/// A prompt rule. `overrides` names an ancestor's rule this one replaces.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    pub text: String,
    pub overrides: Option<String>,
}

/// Tool names a node allows and denies. A missing `allow` leaves the
/// ancestors' list in place; an empty one allows no tools.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolScope {
    pub allow: Option<BTreeSet<String>>,
    #[serde(default)]
    pub deny: BTreeSet<String>,
}

/// Bounds on authority. Each field narrows by meet.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Caveats {
    pub effects: Option<BTreeSet<Effect>>,
    pub data: Option<BTreeSet<DataClass>>,
    pub autonomy: Option<Autonomy>,
    pub egress: Option<BTreeSet<Egress>>,
}

/// What a tool may do; the same classes `june_agent::ToolEffect` declares.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effect {
    Read,
    Write,
    Send,
    Spend,
    Delete,
}

/// Personal data a run may see.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataClass {
    Notes,
    Calendar,
    Mail,
    Money,
}

/// How far a run may act without the person. Ordered from least to most;
/// the meet is the minimum.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Autonomy {
    Ask,
    Outbox,
    Unattended,
}

/// Where a run's model and requests may go.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Egress {
    Local,
    Remote,
}

/// Run limits. Each field narrows to the minimum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub turns: Option<u32>,
    pub tokens: Option<u64>,
    pub usd_micros: Option<u64>,
    pub wall_s: Option<u32>,
}

/// A data step the host runs without the model, or the one model step.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RawStep")]
pub enum Step {
    Tool(ToolStep),
    Model(ModelStep),
}

impl Step {
    pub fn id(&self) -> &str {
        match self {
            Step::Tool(step) => &step.id,
            Step::Model(step) => &step.id,
        }
    }
}

/// Calls `tool` once, or once per element of the `for_each` binding with
/// that element bound as `item`; `bind` names the result.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolStep {
    pub id: String,
    pub tool: String,
    pub args: BTreeMap<String, Arg>,
    pub bind: Option<String>,
    pub for_each: Option<String>,
}

/// Starts the model run with the named bindings as evidence. With `when`,
/// it runs only if that binding is a non-empty array.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelStep {
    pub id: String,
    pub inputs: Vec<String>,
    pub when: Option<String>,
}

/// A top-level argument: literal JSON, or a string with `{name.path}`
/// placeholders. `{{` and `}}` are literal braces.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Value(Value),
    Template(Template),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Template(pub Vec<Piece>);

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Piece {
    Text(String),
    /// A dotted path; the first segment names a default, a host variable,
    /// an earlier binding or `item`.
    Var(Vec<String>),
}

impl Template {
    /// The root names of every placeholder, in order.
    pub fn roots(&self) -> impl Iterator<Item = &str> {
        self.0.iter().filter_map(|piece| match piece {
            Piece::Var(path) => path.first().map(String::as_str),
            Piece::Text(_) => None,
        })
    }
}

/// Why a `node.json` was refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpecError {
    Json(String),
    Schema { found: Option<Value> },
    Duplicate { field: &'static str, id: String },
    Empty { field: &'static str },
    AllowedAndDenied { tool: String },
    StepShape { step: String, reason: &'static str },
    Template { step: String, arg: String },
    UnknownBinding { step: String, name: String },
    ModelStepNotLast { step: String },
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpecError::Json(reason) => write!(f, "{reason}"),
            SpecError::Schema { found: Some(v) } => {
                write!(f, "schema {v} is not supported (expected {SCHEMA})")
            }
            SpecError::Schema { found: None } => write!(f, "missing field `schema`"),
            SpecError::Duplicate { field, id } => write!(f, "duplicate {field} `{id}`"),
            SpecError::Empty { field } => write!(f, "empty {field}"),
            SpecError::AllowedAndDenied { tool } => {
                write!(f, "tool `{tool}` is both allowed and denied")
            }
            SpecError::StepShape { step, reason } => write!(f, "step `{step}`: {reason}"),
            SpecError::Template { step, arg } => {
                write!(
                    f,
                    "step `{step}`: argument `{arg}` has a malformed placeholder"
                )
            }
            SpecError::UnknownBinding { step, name } => {
                write!(
                    f,
                    "step `{step}` reads `{name}`, which no earlier step binds"
                )
            }
            SpecError::ModelStepNotLast { step } => {
                write!(
                    f,
                    "model step `{step}` must be the only model step and the last"
                )
            }
        }
    }
}

impl std::error::Error for SpecError {}

/// Parses and checks one manifest.
pub fn parse(text: &str) -> Result<NodeSpec, SpecError> {
    from_value(serde_json::from_str(text).map_err(json)?)
}

/// Checks a manifest already read as JSON. The version is checked before
/// the fields, so a newer file fails as a version error.
pub fn from_value(mut value: Value) -> Result<NodeSpec, SpecError> {
    match value.get("schema") {
        Some(found) if found.as_u64() == Some(SCHEMA) => {}
        found => {
            return Err(SpecError::Schema {
                found: found.cloned(),
            });
        }
    }
    let steps = value
        .as_object_mut()
        .and_then(|object| object.remove("steps"));
    let mut spec: NodeSpec = serde_json::from_value(value).map_err(json)?;
    if let Some(steps) = steps {
        let raw: Vec<RawStep> = serde_json::from_value(steps).map_err(json)?;
        spec.steps = raw
            .into_iter()
            .map(Step::try_from)
            .collect::<Result<_, _>>()?;
    }
    check(&spec)?;
    Ok(spec)
}

fn json(error: serde_json::Error) -> SpecError {
    SpecError::Json(error.to_string())
}

fn check(spec: &NodeSpec) -> Result<(), SpecError> {
    unique("parent", spec.parents.iter().map(String::as_str))?;
    unique("use", spec.uses.iter().map(|u| u.node.as_str()))?;
    unique("rule", spec.rules.iter().map(|r| r.id.as_str()))?;
    unique("test", spec.tests.iter().map(String::as_str))?;
    unique("step", spec.steps.iter().map(Step::id))?;
    if spec.rules.iter().any(|rule| rule.text.is_empty()) {
        return Err(SpecError::Empty { field: "rule text" });
    }
    if let Some(scope) = &spec.tools
        && let Some(tool) = scope
            .allow
            .iter()
            .flatten()
            .find(|tool| scope.deny.contains(*tool))
    {
        return Err(SpecError::AllowedAndDenied { tool: tool.clone() });
    }

    // Every name a step binds, so a placeholder can be told apart from a
    // default or host variable only by reading ahead.
    let binds: BTreeSet<&str> = spec
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::Tool(tool) => tool.bind.as_deref(),
            Step::Model(_) => None,
        })
        .collect();
    let mut bound = BTreeSet::new();
    for (index, step) in spec.steps.iter().enumerate() {
        let known = |step: &str, name: &str| {
            if bound.contains(name) {
                Ok(())
            } else {
                Err(SpecError::UnknownBinding {
                    step: step.to_owned(),
                    name: name.to_owned(),
                })
            }
        };
        match step {
            Step::Tool(tool) => {
                if let Some(list) = &tool.for_each {
                    known(&tool.id, list)?;
                }
                for arg in tool.args.values() {
                    let Arg::Template(template) = arg else {
                        continue;
                    };
                    for root in template.roots() {
                        if root == ITEM && tool.for_each.is_none() {
                            return Err(SpecError::StepShape {
                                step: tool.id.clone(),
                                reason: "`item` exists only in a `for_each` step",
                            });
                        }
                        if binds.contains(root) {
                            known(&tool.id, root)?;
                        }
                    }
                }
                if let Some(name) = &tool.bind {
                    if name == ITEM || !is_name(name) {
                        return Err(SpecError::StepShape {
                            step: tool.id.clone(),
                            reason: "a binding name uses a-z, 0-9 and _, and is not `item`",
                        });
                    }
                    if !bound.insert(name.as_str()) {
                        return Err(SpecError::Duplicate {
                            field: "binding",
                            id: name.clone(),
                        });
                    }
                }
            }
            Step::Model(model) => {
                if index + 1 != spec.steps.len() {
                    return Err(SpecError::ModelStepNotLast {
                        step: model.id.clone(),
                    });
                }
                for name in model.inputs.iter().chain(&model.when) {
                    known(&model.id, name)?;
                }
            }
        }
    }
    Ok(())
}

/// The name `for_each` binds to each element.
pub(crate) const ITEM: &str = "item";

/// A binding or placeholder segment: `[a-z0-9_]+`.
fn is_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// IDs must be present and unique.
fn unique<'a>(field: &'static str, ids: impl Iterator<Item = &'a str>) -> Result<(), SpecError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.is_empty() {
            return Err(SpecError::Empty { field });
        }
        if !seen.insert(id) {
            return Err(SpecError::Duplicate {
                field,
                id: id.to_owned(),
            });
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStep {
    id: String,
    tool: Option<String>,
    #[serde(default)]
    model: bool,
    #[serde(default)]
    args: BTreeMap<String, Value>,
    bind: Option<String>,
    for_each: Option<String>,
    #[serde(default)]
    inputs: Vec<String>,
    when: Option<String>,
}

impl TryFrom<RawStep> for Step {
    type Error = SpecError;

    fn try_from(raw: RawStep) -> Result<Self, Self::Error> {
        let shape = |reason| SpecError::StepShape {
            step: raw.id.clone(),
            reason,
        };
        match (raw.tool, raw.model) {
            (Some(_), true) | (None, false) => Err(shape("needs exactly one of `tool` or `model`")),
            (Some(tool), false) if tool.is_empty() => Err(shape("empty `tool`")),
            (None, true) => {
                if !raw.args.is_empty() || raw.bind.is_some() || raw.for_each.is_some() {
                    return Err(shape("a model step takes only `inputs` and `when`"));
                }
                Ok(Step::Model(ModelStep {
                    id: raw.id,
                    inputs: raw.inputs,
                    when: raw.when,
                }))
            }
            (Some(tool), false) => {
                if !raw.inputs.is_empty() || raw.when.is_some() {
                    return Err(shape("a tool step takes no `inputs` or `when`"));
                }
                let mut args = BTreeMap::new();
                for (name, value) in raw.args {
                    let arg = match value {
                        Value::String(text) if text.contains(['{', '}']) => {
                            Arg::Template(template(&text).ok_or_else(|| SpecError::Template {
                                step: raw.id.clone(),
                                arg: name.clone(),
                            })?)
                        }
                        value => Arg::Value(value),
                    };
                    args.insert(name, arg);
                }
                Ok(Step::Tool(ToolStep {
                    id: raw.id,
                    tool,
                    args,
                    bind: raw.bind,
                    for_each: raw.for_each,
                }))
            }
        }
    }
}

fn template(text: &str) -> Option<Template> {
    let mut pieces = Vec::new();
    let mut literal = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                literal.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                literal.push('}');
            }
            '}' => return None,
            '{' => {
                let mut name = String::new();
                loop {
                    match chars.next()? {
                        '}' => break,
                        c => name.push(c),
                    }
                }
                let path: Vec<String> = name.split('.').map(str::to_owned).collect();
                if !path.iter().all(|segment| is_name(segment)) {
                    return None;
                }
                if !literal.is_empty() {
                    pieces.push(Piece::Text(std::mem::take(&mut literal)));
                }
                pieces.push(Piece::Var(path));
            }
            c => literal.push(c),
        }
    }
    if !literal.is_empty() {
        pieces.push(Piece::Text(literal));
    }
    Some(Template(pieces))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(value: Value) -> Result<NodeSpec, SpecError> {
        parse(&value.to_string())
    }

    fn var(path: &str) -> Piece {
        Piece::Var(path.split('.').map(str::to_owned).collect())
    }

    #[test]
    fn parses_a_procedure_with_steps_and_templates() {
        let node = spec(json!({
            "schema": 1,
            "kind": "procedure",
            "parents": ["money"],
            "tools": {"allow": ["bills.list", "outbox.hold"]},
            "caveats": {"effects": ["read", "write"], "autonomy": "outbox"},
            "budget": {"turns": 4},
            "defaults": {"window_days": 7},
            "steps": [
                {"id": "due", "tool": "bills.list", "args": {"days": "{window_days}", "limit": 5}, "bind": "due"},
                {"id": "hold", "tool": "outbox.hold", "for_each": "due",
                 "args": {"summary": "{item.payee} {{due}} {item.due}"}},
                {"id": "write", "model": true, "inputs": ["due"], "when": "due"}
            ],
            "tests": ["never-pays"]
        }))
        .unwrap();
        assert_eq!(node.kind, NodeKind::Procedure);
        assert_eq!(node.caveats.unwrap().autonomy, Some(Autonomy::Outbox));
        let Step::Tool(hold) = &node.steps[1] else {
            panic!("tool step")
        };
        assert_eq!(
            hold.args["summary"],
            Arg::Template(Template(vec![
                var("item.payee"),
                Piece::Text(" {due} ".into()),
                var("item.due"),
            ]))
        );
        let Step::Tool(due) = &node.steps[0] else {
            panic!("tool step")
        };
        assert_eq!(due.args["limit"], Arg::Value(json!(5)));
        assert_eq!(
            node.steps[2],
            Step::Model(ModelStep {
                id: "write".into(),
                inputs: vec!["due".into()],
                when: Some("due".into()),
            })
        );
    }

    #[test]
    fn checks_the_version_before_the_fields() {
        assert_eq!(
            spec(json!({"schema": 2, "kind": "core", "new_field": true})),
            Err(SpecError::Schema {
                found: Some(json!(2))
            })
        );
        assert_eq!(
            spec(json!({"schema": "1", "kind": "core"})),
            Err(SpecError::Schema {
                found: Some(json!("1"))
            })
        );
        assert_eq!(
            spec(json!({"kind": "core"})),
            Err(SpecError::Schema { found: None })
        );
        assert_eq!(parse("[1]"), Err(SpecError::Schema { found: None }));
    }

    #[test]
    fn knows_only_the_kinds_in_use() {
        for kind in ["core", "domain", "procedure", "task"] {
            assert!(spec(json!({"schema": 1, "kind": kind})).is_ok(), "{kind}");
        }
        for kind in ["skill", "specialist"] {
            assert!(
                matches!(
                    spec(json!({"schema": 1, "kind": kind})),
                    Err(SpecError::Json(_))
                ),
                "{kind}"
            );
        }
    }

    #[test]
    fn refuses_unknown_fields_at_every_level() {
        for value in [
            json!({"schema": 1, "kind": "core", "extra": 1}),
            json!({"schema": 1, "kind": "core", "caveats": {"effects": ["read"], "mood": "x"}}),
            json!({"schema": 1, "kind": "core", "caveats": {"effects": ["draft"]}}),
            json!({"schema": 1, "kind": "core", "steps": [{"id": "a", "tool": "t", "retry": 2}]}),
            json!({"schema": 1, "kind": "assistant"}),
        ] {
            assert!(
                matches!(spec(value.clone()), Err(SpecError::Json(_))),
                "{value}"
            );
        }
    }

    #[test]
    fn refuses_duplicate_empty_and_contradictory_entries() {
        let node = |extra: Value| {
            let mut value = json!({"schema": 1, "kind": "domain"});
            value
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            spec(value)
        };
        let duplicate = |field, id: &str| {
            Err(SpecError::Duplicate {
                field,
                id: id.into(),
            })
        };
        assert_eq!(
            node(json!({"parents": ["a", "a"]})),
            duplicate("parent", "a")
        );
        assert_eq!(
            node(json!({"uses": [{"node": "b"}, {"node": "b"}]})),
            duplicate("use", "b")
        );
        assert_eq!(node(json!({"tests": ["t", "t"]})), duplicate("test", "t"));
        assert_eq!(
            node(json!({"rules": [{"id": "r", "text": "a"}, {"id": "r", "text": "b"}]})),
            duplicate("rule", "r")
        );
        assert_eq!(
            node(json!({"parents": [""]})),
            Err(SpecError::Empty { field: "parent" })
        );
        assert_eq!(
            node(json!({"rules": [{"id": "r", "text": ""}]})),
            Err(SpecError::Empty { field: "rule text" })
        );
        assert_eq!(
            node(json!({"tools": {"allow": ["a", "b"], "deny": ["b"]}})),
            Err(SpecError::AllowedAndDenied { tool: "b".into() })
        );
    }

    #[test]
    fn refuses_malformed_steps() {
        let steps = |steps: Value| spec(json!({"schema": 1, "kind": "procedure", "steps": steps}));
        let shape = |step: &str, reason| {
            Err(SpecError::StepShape {
                step: step.into(),
                reason,
            })
        };
        let unknown = |step: &str, name: &str| {
            Err(SpecError::UnknownBinding {
                step: step.into(),
                name: name.into(),
            })
        };
        assert_eq!(
            steps(json!([{"id": "a"}])),
            shape("a", "needs exactly one of `tool` or `model`")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": ""}])),
            shape("a", "empty `tool`")
        );
        assert_eq!(
            steps(json!([{"id": "a", "model": true, "bind": "x"}])),
            shape("a", "a model step takes only `inputs` and `when`")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "when": "x"}])),
            shape("a", "a tool step takes no `inputs` or `when`")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "args": {"x": "{Bad}"}}])),
            Err(SpecError::Template {
                step: "a".into(),
                arg: "x".into()
            })
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "args": {"x": "{item.id}"}}])),
            shape("a", "`item` exists only in a `for_each` step")
        );
        for bind in ["item", "Due", "a.b", ""] {
            assert_eq!(
                steps(json!([{"id": "a", "tool": "t", "bind": bind}])),
                shape("a", "a binding name uses a-z, 0-9 and _, and is not `item`"),
                "{bind}"
            );
        }
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "for_each": "later"},
                          {"id": "b", "tool": "t", "bind": "later"}])),
            unknown("a", "later")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "args": {"x": "{out.id}"}, "bind": "out"}])),
            unknown("a", "out")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "bind": "x"},
                          {"id": "b", "model": true, "inputs": ["x", "y"]}])),
            unknown("b", "y")
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "bind": "x"},
                          {"id": "b", "model": true, "when": "z"}])),
            unknown("b", "z")
        );
        assert_eq!(
            steps(json!([{"id": "a", "model": true}, {"id": "b", "tool": "t"}])),
            Err(SpecError::ModelStepNotLast { step: "a".into() })
        );
        assert_eq!(
            steps(json!([{"id": "a", "model": true}, {"id": "b", "model": true}])),
            Err(SpecError::ModelStepNotLast { step: "a".into() })
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t", "bind": "x"},
                          {"id": "b", "tool": "t", "bind": "x"}])),
            Err(SpecError::Duplicate {
                field: "binding",
                id: "x".into()
            })
        );
        assert_eq!(
            steps(json!([{"id": "a", "tool": "t"}, {"id": "a", "tool": "u"}])),
            Err(SpecError::Duplicate {
                field: "step",
                id: "a".into()
            })
        );
        // A placeholder that is not a binding is a default or host
        // variable, which compiling the lineage resolves.
        assert!(steps(json!([{"id": "a", "tool": "t", "args": {"x": "{home_city}"}}])).is_ok());
    }

    #[test]
    fn templates_parse_escapes_and_reject_open_braces() {
        assert_eq!(
            template("plain"),
            Some(Template(vec![Piece::Text("plain".into())]))
        );
        assert_eq!(template("{a}"), Some(Template(vec![var("a")])));
        assert_eq!(
            template("}}"),
            Some(Template(vec![Piece::Text("}".into())]))
        );
        assert_eq!(
            template("{{{a}"),
            Some(Template(vec![Piece::Text("{".into()), var("a")]))
        );
        for bad in ["{a", "a}", "{}", "{a..b}", "{a-b}"] {
            assert_eq!(template(bad), None, "{bad}");
        }
    }
}
