//! Compiles a node and its ancestors into what one run needs.
//!
//! Each node is merged after its parents. Constraints narrow by meet, so a
//! node can only take authority away; what it asks for beyond its
//! ancestors is dropped with a lint.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use june_agent::{Config, ToolDef, ToolEffect};
use serde_json::Value;

use super::library::{Library, Node};
use super::spec::{Arg, Autonomy, DataClass, Effect, Egress, NodeSpec, Rule, Step};
use crate::prompt::PromptId;
use crate::scope::{ScopeError, ToolRequest, select_tools};

/// What the host offers a run. None of it comes from node files.
#[derive(Clone, Copy, Debug)]
pub struct Host<'a> {
    /// Every installed tool.
    pub registry: &'a [ToolDef],
    /// Tool names the person has granted.
    pub granted: &'a BTreeSet<String>,
    /// Names the host fills at run time, such as `today`.
    pub variables: &'a BTreeSet<String>,
    /// Check names the host can run.
    pub checks: &'a BTreeSet<String>,
}

/// The model choice for one compilation; it does not enter the prompt ID.
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub name: &'a str,
    pub max_tokens: Option<u32>,
}

/// Authority and limits after the merge. Every field is bounded, because
/// the core node sets each one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bounds {
    /// Allowed tool names with every denied name removed.
    pub tools: BTreeSet<String>,
    pub effects: BTreeSet<Effect>,
    pub data: BTreeSet<DataClass>,
    pub autonomy: Autonomy,
    pub egress: BTreeSet<Egress>,
    pub turns: u32,
    pub tokens: u64,
    pub usd_micros: u64,
    pub wall_s: u32,
}

/// A value a node asked for that its ancestors do not allow. The meet
/// dropped it; compilation goes on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Lint {
    pub node: String,
    pub field: &'static str,
}

/// Everything one run of `target` needs, fixed before it starts.
#[derive(Clone, Debug, PartialEq)]
pub struct RunSpec {
    pub target: String,
    /// The loop's configuration: one system string and the selected tools.
    pub config: Config,
    pub prompt_id: PromptId,
    /// `(node, revision)` in merge order, target last.
    pub revisions: Vec<(String, String)>,
    pub bounds: Bounds,
    /// The nearest node's value for each name.
    pub defaults: BTreeMap<String, Value>,
    /// The target's data steps and model step.
    pub steps: Vec<Step>,
    /// Checks that must all pass before the task counts as done.
    pub checks: BTreeSet<String>,
    pub lints: Vec<Lint>,
}

/// Why a node cannot be compiled. `compile` reports every error it finds.
#[derive(Debug, Eq, PartialEq)]
pub enum CompileError {
    UnknownNode {
        id: String,
    },
    /// The node asked for values and none of them survive the meet.
    EmptyMeet {
        node: String,
        field: &'static str,
    },
    /// Two parents give different defaults and the node sets none.
    DefaultConflict {
        node: String,
        name: String,
    },
    DuplicateRule {
        node: String,
        rule: String,
    },
    /// `overrides` names no rule of the node's ancestors.
    UnknownOverride {
        node: String,
        rule: String,
        overrides: String,
    },
    /// Two rules override the same rule.
    OverrideConflict {
        rule: String,
    },
    UnknownCheck {
        node: String,
        check: String,
    },
    /// A placeholder names no default, host variable or earlier binding.
    UnknownVariable {
        step: String,
        name: String,
    },
    /// A binding has the name of a default or host variable.
    Shadowed {
        step: String,
        name: String,
    },
    /// A step's tool does more than the merged effects allow.
    ToolEffects {
        node: String,
        tool: String,
    },
    Scope(ScopeError),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode { id } => write!(f, "no node `{id}`"),
            Self::EmptyMeet { node, field } => {
                write!(
                    f,
                    "node `{node}`: nothing it sets in `{field}` is allowed by its ancestors"
                )
            }
            Self::DefaultConflict { node, name } => {
                write!(f, "node `{node}`: parents disagree on default `{name}`")
            }
            Self::DuplicateRule { node, rule } => {
                write!(f, "node `{node}`: rule `{rule}` is already defined")
            }
            Self::UnknownOverride {
                node,
                rule,
                overrides,
            } => write!(
                f,
                "node `{node}`: rule `{rule}` overrides `{overrides}`, which no ancestor defines"
            ),
            Self::OverrideConflict { rule } => {
                write!(f, "rule `{rule}` is overridden twice")
            }
            Self::UnknownCheck { node, check } => {
                write!(f, "node `{node}`: the host has no check `{check}`")
            }
            Self::UnknownVariable { step, name } => write!(
                f,
                "step `{step}`: `{name}` is no default, host variable or earlier binding"
            ),
            Self::Shadowed { step, name } => write!(
                f,
                "step `{step}` binds `{name}`, which is a default or host variable"
            ),
            Self::ToolEffects { node, tool } => write!(
                f,
                "node `{node}`: tool `{tool}` has effects outside the allowed ones"
            ),
            Self::Scope(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for CompileError {}

/// Merges `target`'s lineage, selects its tools and fixes its prompt.
pub fn compile(
    library: &Library,
    target: &str,
    model: Model<'_>,
    host: Host<'_>,
) -> Result<RunSpec, Vec<CompileError>> {
    let Some(lineage) = library.lineage(target) else {
        return Err(vec![CompileError::UnknownNode {
            id: target.to_owned(),
        }]);
    };
    let mut errors = Vec::new();
    let mut lints = Vec::new();

    // The lineage lists every node after its parents and ends with the
    // target, so each lookup below finds an entry.
    let mut bounds: BTreeMap<&str, Bounds> = BTreeMap::new();
    let mut emptied: BTreeMap<&str, BTreeSet<&'static str>> = BTreeMap::new();
    let mut defaults: BTreeMap<&str, Defaults> = BTreeMap::new();
    let mut ancestors: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for node in &lineage {
        let parents = &node.spec.parents;
        let mut above = BTreeSet::new();
        for parent in parents {
            above.insert(parent.as_str());
            above.extend(&ancestors[parent.as_str()]);
        }
        ancestors.insert(&node.id, above);

        let mut narrow = Narrow {
            node: &node.id,
            emptied: parents
                .iter()
                .flat_map(|p| &emptied[p.as_str()])
                .copied()
                .collect(),
            lints: &mut lints,
            errors: &mut errors,
        };
        let merged = narrow.bounds(&node.spec, parents.iter().map(|p| &bounds[p.as_str()]));
        emptied.insert(&node.id, narrow.emptied);
        bounds.insert(&node.id, merged);

        let inherited: Vec<&Defaults> = parents.iter().map(|p| &defaults[p.as_str()]).collect();
        let merged = merge_defaults(node, &inherited, &ancestors, &mut errors);
        defaults.insert(&node.id, merged);
    }
    let bounds = bounds.remove(target).expect("target merged");
    let emptied = emptied.remove(target).expect("target merged");
    let defaults: BTreeMap<String, Value> = defaults
        .remove(target)
        .expect("target merged")
        .into_iter()
        .map(|(name, (value, _))| (name, value))
        .collect();

    let rules = active_rules(&lineage, &ancestors, &mut errors);
    let mut checks = BTreeSet::new();
    for node in &lineage {
        for check in &node.spec.tests {
            if host.checks.contains(check) {
                checks.insert(check.clone());
            } else {
                errors.push(CompileError::UnknownCheck {
                    node: node.id.clone(),
                    check: check.clone(),
                });
            }
        }
    }

    let node = lineage[lineage.len() - 1];
    check_variables(&node.spec.steps, &defaults, host.variables, &mut errors);
    // With no allowed tools or effects left, every tool would fail again.
    let tools = if emptied.contains(ALLOW) || emptied.contains(EFFECTS) {
        Vec::new()
    } else {
        tools(node, &bounds, host, &mut errors)
    };

    if !errors.is_empty() {
        return Err(errors);
    }
    let config = Config {
        model: model.name.to_owned(),
        system: Some(system(&lineage, &rules)),
        tools,
        max_tokens: model.max_tokens,
        turn_limit: Some(bounds.turns),
    };
    Ok(RunSpec {
        target: target.to_owned(),
        prompt_id: PromptId::from_config(&config),
        config,
        revisions: lineage
            .iter()
            .map(|n| (n.id.clone(), n.revision.clone()))
            .collect(),
        bounds,
        defaults,
        steps: node.spec.steps.clone(),
        checks,
        lints,
    })
}

impl Bounds {
    /// A node without parents bounds only itself. The library ensures that
    /// is the core node and that it sets every field.
    fn root(spec: &NodeSpec) -> Bounds {
        let caveats = spec.caveats.clone().unwrap_or_default();
        let budget = spec.budget.unwrap_or_default();
        let mut tools = spec
            .tools
            .as_ref()
            .and_then(|t| t.allow.clone())
            .unwrap_or_default();
        if let Some(scope) = &spec.tools {
            tools.retain(|tool| !scope.deny.contains(tool));
        }
        Bounds {
            tools,
            effects: caveats.effects.unwrap_or_default(),
            data: caveats.data.unwrap_or_default(),
            autonomy: caveats.autonomy.unwrap_or(Autonomy::Ask),
            egress: caveats.egress.unwrap_or_default(),
            turns: budget.turns.unwrap_or(0),
            tokens: budget.tokens.unwrap_or(0),
            usd_micros: budget.usd_micros.unwrap_or(0),
            wall_s: budget.wall_s.unwrap_or(0),
        }
    }

    fn meet(mut self, other: &Bounds) -> Bounds {
        self.tools.retain(|x| other.tools.contains(x));
        self.effects.retain(|x| other.effects.contains(x));
        self.data.retain(|x| other.data.contains(x));
        self.egress.retain(|x| other.egress.contains(x));
        self.autonomy = self.autonomy.min(other.autonomy);
        self.turns = self.turns.min(other.turns);
        self.tokens = self.tokens.min(other.tokens);
        self.usd_micros = self.usd_micros.min(other.usd_micros);
        self.wall_s = self.wall_s.min(other.wall_s);
        self
    }
}

const ALLOW: &str = "tools.allow";
const EFFECTS: &str = "caveats.effects";

/// Narrows one node's inherited bounds by what it sets.
struct Narrow<'a, 'e> {
    node: &'a str,
    /// Fields an error left empty here or above; reported once.
    emptied: BTreeSet<&'static str>,
    lints: &'e mut Vec<Lint>,
    errors: &'e mut Vec<CompileError>,
}

impl Narrow<'_, '_> {
    fn bounds<'b>(
        &mut self,
        spec: &NodeSpec,
        mut parents: impl Iterator<Item = &'b Bounds>,
    ) -> Bounds {
        let Some(first) = parents.next() else {
            return Bounds::root(spec);
        };
        let mut b = parents.fold(first.clone(), Bounds::meet);
        let caveats = spec.caveats.clone().unwrap_or_default();
        let budget = spec.budget.unwrap_or_default();
        let allow = spec.tools.as_ref().and_then(|t| t.allow.as_ref());
        b.tools = self.set(ALLOW, b.tools, allow);
        if let Some(scope) = &spec.tools {
            b.tools.retain(|tool| !scope.deny.contains(tool));
        }
        b.effects = self.set(EFFECTS, b.effects, caveats.effects.as_ref());
        b.data = self.set("caveats.data", b.data, caveats.data.as_ref());
        b.egress = self.set("caveats.egress", b.egress, caveats.egress.as_ref());
        b.autonomy = self.min("caveats.autonomy", b.autonomy, caveats.autonomy);
        b.turns = self.min("budget.turns", b.turns, budget.turns);
        b.tokens = self.min("budget.tokens", b.tokens, budget.tokens);
        b.usd_micros = self.min("budget.usd_micros", b.usd_micros, budget.usd_micros);
        b.wall_s = self.min("budget.wall_s", b.wall_s, budget.wall_s);
        b
    }

    fn set<T: Ord + Clone>(
        &mut self,
        field: &'static str,
        inherited: BTreeSet<T>,
        own: Option<&BTreeSet<T>>,
    ) -> BTreeSet<T> {
        let Some(own) = own else {
            return inherited;
        };
        let kept: BTreeSet<T> = own.intersection(&inherited).cloned().collect();
        if kept.is_empty() && !own.is_empty() {
            if self.emptied.insert(field) {
                self.errors.push(CompileError::EmptyMeet {
                    node: self.node.to_owned(),
                    field,
                });
            }
        } else if kept.len() < own.len() {
            self.lint(field);
        }
        kept
    }

    fn min<T: Ord + Copy>(&mut self, field: &'static str, inherited: T, own: Option<T>) -> T {
        match own {
            Some(own) if own > inherited => {
                self.lint(field);
                inherited
            }
            Some(own) => own,
            None => inherited,
        }
    }

    fn lint(&mut self, field: &'static str) {
        self.lints.push(Lint {
            node: self.node.to_owned(),
            field,
        });
    }
}

/// Each default with the node that set it.
type Defaults<'a> = BTreeMap<String, (Value, &'a str)>;

/// The node's own defaults over its parents'. A value set below another
/// setter hides it; values that still differ on a name the node leaves
/// unset are an error.
fn merge_defaults<'a>(
    node: &'a Node,
    parents: &[&Defaults<'a>],
    ancestors: &BTreeMap<&str, BTreeSet<&str>>,
    errors: &mut Vec<CompileError>,
) -> Defaults<'a> {
    let own = &node.spec.defaults;
    let names: BTreeSet<&String> = parents.iter().flat_map(|p| p.keys()).collect();
    let mut merged = Defaults::new();
    for name in names.into_iter().filter(|name| !own.contains_key(*name)) {
        let candidates: Vec<&(Value, &str)> = parents.iter().filter_map(|p| p.get(name)).collect();
        let hidden = |by: &str| candidates.iter().any(|c| ancestors[c.1].contains(by));
        let nearest: Vec<&(Value, &str)> = candidates
            .iter()
            .copied()
            .filter(|c| !hidden(c.1))
            .collect();
        // Ancestry has no cycles, so some candidate is never hidden.
        let (value, by) = nearest[0];
        if nearest.iter().any(|c| c.0 != *value) {
            errors.push(CompileError::DefaultConflict {
                node: node.id.clone(),
                name: name.clone(),
            });
        }
        merged.insert(name.clone(), (value.clone(), by));
    }
    for (name, value) in own {
        merged.insert(name.clone(), (value.clone(), node.id.as_str()));
    }
    merged
}

/// Rule IDs that stay in the prompt: every rule in the lineage except
/// those a later rule overrides.
fn active_rules<'a>(
    lineage: &[&'a Node],
    ancestors: &BTreeMap<&str, BTreeSet<&str>>,
    errors: &mut Vec<CompileError>,
) -> BTreeSet<&'a str> {
    let mut owner: BTreeMap<&str, &str> = BTreeMap::new();
    let mut overridden = BTreeSet::new();
    for node in lineage {
        for Rule { id, overrides, .. } in &node.spec.rules {
            if owner.contains_key(id.as_str()) {
                errors.push(CompileError::DuplicateRule {
                    node: node.id.clone(),
                    rule: id.clone(),
                });
                continue;
            }
            if let Some(target) = overrides {
                let above = &ancestors[node.id.as_str()];
                match owner.get(target.as_str()) {
                    Some(defined_by) if above.contains(defined_by) => {
                        if !overridden.insert(target.as_str()) {
                            errors.push(CompileError::OverrideConflict {
                                rule: target.clone(),
                            });
                        }
                    }
                    _ => errors.push(CompileError::UnknownOverride {
                        node: node.id.clone(),
                        rule: id.clone(),
                        overrides: target.clone(),
                    }),
                }
            }
            owner.insert(id, &node.id);
        }
    }
    owner
        .into_keys()
        .filter(|id| !overridden.contains(id))
        .collect()
}

/// Each node's body, then its active rules, in merge order.
fn system(lineage: &[&Node], rules: &BTreeSet<&str>) -> String {
    let mut sections = Vec::new();
    for node in lineage {
        let mut section = node.body.trim().to_owned();
        for rule in &node.spec.rules {
            if rules.contains(rule.id.as_str()) {
                if !section.is_empty() {
                    section.push('\n');
                }
                section.push_str("- ");
                section.push_str(&rule.text);
            }
        }
        if !section.is_empty() {
            sections.push(section);
        }
    }
    sections.join("\n\n")
}

/// Every placeholder must name a default, a host variable, `item` in a
/// `for_each` step, or an earlier binding; the spec checked the last two.
fn check_variables(
    steps: &[Step],
    defaults: &BTreeMap<String, Value>,
    variables: &BTreeSet<String>,
    errors: &mut Vec<CompileError>,
) {
    let given = |name: &str| defaults.contains_key(name) || variables.contains(name);
    let mut bound = BTreeSet::new();
    for step in steps {
        let Step::Tool(tool) = step else { continue };
        for arg in tool.args.values() {
            let Arg::Template(template) = arg else {
                continue;
            };
            for root in template.roots() {
                let item = root == "item" && tool.for_each.is_some();
                if !item && !bound.contains(root) && !given(root) {
                    errors.push(CompileError::UnknownVariable {
                        step: tool.id.clone(),
                        name: root.to_owned(),
                    });
                }
            }
        }
        if let Some(name) = &tool.bind {
            if given(name) {
                errors.push(CompileError::Shadowed {
                    step: tool.id.clone(),
                    name: name.clone(),
                });
            }
            bound.insert(name.as_str());
        }
    }
}

/// Step tools are required; the rest of the allowed tools are offered if
/// the host has them, the person granted them, and their effects fit.
fn tools(
    node: &Node,
    bounds: &Bounds,
    host: Host<'_>,
    errors: &mut Vec<CompileError>,
) -> Vec<ToolDef> {
    let fits = |tool: &ToolDef| {
        tool.effects()
            .iter()
            .all(|effect| bounds.effects.contains(&effect_of(*effect)))
    };
    let registry: Vec<ToolDef> = host.registry.iter().filter(|t| fits(t)).cloned().collect();
    let mut required: BTreeSet<&str> = node
        .spec
        .steps
        .iter()
        .filter_map(|step| match step {
            Step::Tool(tool) => Some(tool.tool.as_str()),
            Step::Model(_) => None,
        })
        .collect();
    // A step tool the host lacks is left to `select_tools`, which reports
    // it as unavailable.
    required.retain(|name| {
        let installed = host.registry.iter().find(|t| t.spec().name == *name);
        let too_much = installed.is_some_and(|t| !fits(t));
        if too_much {
            errors.push(CompileError::ToolEffects {
                node: node.id.clone(),
                tool: (*name).to_owned(),
            });
        }
        !too_much
    });
    let requests: Vec<ToolRequest<'_>> = bounds
        .tools
        .iter()
        .map(|name| ToolRequest {
            node: &node.id,
            name,
            required: false,
        })
        .chain(required.iter().map(|name| ToolRequest {
            node: &node.id,
            name,
            required: true,
        }))
        .collect();
    select_tools(&registry, &requests, host.granted, &bounds.tools).unwrap_or_else(|error| {
        errors.push(CompileError::Scope(error));
        Vec::new()
    })
}

fn effect_of(effect: ToolEffect) -> Effect {
    match effect {
        ToolEffect::Read => Effect::Read,
        ToolEffect::Write => Effect::Write,
        ToolEffect::Send => Effect::Send,
        ToolEffect::Spend => Effect::Spend,
        ToolEffect::Delete => Effect::Delete,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::testing::{CORE, Files};
    use june_llm::ToolSpec;
    use serde_json::json;

    fn tool(name: &str, effect: ToolEffect) -> ToolDef {
        let spec = ToolSpec {
            name: name.into(),
            description: name.into(),
            parameters: json!({"type": "object", "additionalProperties": false}),
        };
        ToolDef::new(spec, vec![effect]).unwrap()
    }

    fn names(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    struct Fixture {
        registry: Vec<ToolDef>,
        granted: BTreeSet<String>,
        variables: BTreeSet<String>,
        checks: BTreeSet<String>,
    }

    impl Fixture {
        fn new() -> Self {
            Fixture {
                registry: vec![
                    tool("a", ToolEffect::Read),
                    tool("b", ToolEffect::Read),
                    tool("w", ToolEffect::Write),
                ],
                granted: names(&["a", "b", "w"]),
                variables: names(&["today"]),
                checks: names(&["ok"]),
            }
        }

        fn compile(&self, files: &Files, target: &str) -> Result<RunSpec, Vec<CompileError>> {
            let library = files.load().unwrap();
            let host = Host {
                registry: &self.registry,
                granted: &self.granted,
                variables: &self.variables,
                checks: &self.checks,
            };
            let model = Model {
                name: "m",
                max_tokens: Some(512),
            };
            compile(&library, target, model, host)
        }
    }

    fn node(manifest: Value) -> String {
        let mut value = json!({"schema": 1, "kind": "domain", "parents": ["core"]});
        let object = value.as_object_mut().unwrap();
        object.extend(manifest.as_object().unwrap().clone());
        value.to_string()
    }

    fn core(extra: Value) -> String {
        let mut value: Value = serde_json::from_str(CORE).unwrap();
        let object = value.as_object_mut().unwrap();
        object.extend(extra.as_object().unwrap().clone());
        value.to_string()
    }

    fn lint(node: &str, field: &'static str) -> Lint {
        Lint {
            node: node.into(),
            field,
        }
    }

    #[test]
    fn a_node_only_narrows_and_each_dropped_value_is_a_lint() {
        let files = Files::new()
            .node("core", CORE)
            .node(
                "wide",
                &node(json!({
                    "tools": {"allow": ["a", "c"]},
                    "caveats": {"autonomy": "unattended", "effects": ["read"]},
                    "budget": {"turns": 10, "tokens": 500},
                })),
            )
            .node(
                "task",
                &node(json!({"kind": "task", "parents": ["wide"], "budget": {"turns": 2}})),
            );
        let run = Fixture::new().compile(&files, "task").unwrap();
        assert_eq!(
            run.bounds,
            Bounds {
                tools: names(&["a"]),
                effects: [Effect::Read].into(),
                data: [DataClass::Notes].into(),
                autonomy: Autonomy::Ask,
                egress: [Egress::Local].into(),
                turns: 2,
                tokens: 500,
                usd_micros: 0,
                wall_s: 60,
            }
        );
        assert_eq!(
            run.lints,
            [
                lint("wide", "tools.allow"),
                lint("wide", "caveats.autonomy"),
                lint("wide", "budget.turns"),
            ]
        );
        assert_eq!(run.config.turn_limit, Some(2));
        assert_eq!(run.config.max_tokens, Some(512));
        let tools: Vec<&str> = run
            .config
            .tools
            .iter()
            .map(|t| t.spec().name.as_str())
            .collect();
        assert_eq!(tools, ["a"]);
    }

    #[test]
    fn deny_accumulates_and_an_empty_meet_fails() {
        let files = Files::new()
            .node("core", CORE)
            .node("no-b", &node(json!({"tools": {"deny": ["b"]}})))
            .node(
                "task",
                &node(
                    json!({"kind": "task", "parents": ["no-b"], "tools": {"allow": ["b"]},
                             "caveats": {"effects": ["write"], "data": []}}),
                ),
            );
        assert_eq!(
            Fixture::new().compile(&files, "task"),
            Err(vec![
                CompileError::EmptyMeet {
                    node: "task".into(),
                    field: "tools.allow"
                },
                CompileError::EmptyMeet {
                    node: "task".into(),
                    field: "caveats.effects"
                },
            ])
        );
        let run = Fixture::new().compile(&files, "no-b").unwrap();
        assert_eq!(run.bounds.tools, names(&["a"]));
    }

    #[test]
    fn two_parents_meet_and_must_agree_on_defaults() {
        let files = |task: Value| {
            Files::new()
                .node("core", CORE)
                .node(
                    "x",
                    &node(
                        json!({"tools": {"allow": ["a", "b"]}, "defaults": {"k": 1, "same": true}}),
                    ),
                )
                .node(
                    "y",
                    &node(json!({"tools": {"allow": ["b"]}, "defaults": {"k": 2, "same": true}})),
                )
                .node("task", &node(task))
        };
        let conflict = Err(vec![CompileError::DefaultConflict {
            node: "task".into(),
            name: "k".into(),
        }]);
        let both = json!({"kind": "task", "parents": ["x", "y"]});
        assert_eq!(Fixture::new().compile(&files(both), "task"), conflict);
        let three = files(json!({"kind": "task", "parents": ["x", "y", "z"]}))
            .node("z", &node(json!({"defaults": {"k": 1}})));
        assert_eq!(Fixture::new().compile(&three, "task"), conflict);
        let settled = json!({"kind": "task", "parents": ["x", "y"], "defaults": {"k": 3}});
        let run = Fixture::new().compile(&files(settled), "task").unwrap();
        assert_eq!(run.bounds.tools, names(&["b"]));
        assert_eq!(run.defaults["k"], json!(3));
        assert_eq!(run.defaults["same"], json!(true));
    }

    #[test]
    fn a_diamond_meets_its_branches_and_a_nearer_default_hides_an_inherited_one() {
        let files = Files::new()
            .node("core", &core(json!({"defaults": {"k": 1, "j": 1}})))
            .node(
                "x",
                &node(json!({"tools": {"deny": ["b"]}, "defaults": {"k": 2},
                             "caveats": {"data": ["notes", "mail"]}})),
            )
            .node(
                "y",
                &node(json!({"tools": {"allow": ["a", "b"]},
                             "caveats": {"egress": ["local", "remote"]}})),
            )
            .node(
                "task",
                &node(
                    json!({"kind": "task", "parents": ["x", "y"], "tools": {"allow": ["a", "b"]}}),
                ),
            );
        let run = Fixture::new().compile(&files, "task").unwrap();
        assert_eq!(run.bounds.tools, names(&["a"]));
        assert_eq!(run.defaults["k"], json!(2), "x hides the value y inherits");
        assert_eq!(run.defaults["j"], json!(1));
        assert_eq!(
            run.lints,
            [
                lint("x", "caveats.data"),
                lint("y", "caveats.egress"),
                lint("task", "tools.allow"),
            ]
        );
    }

    #[test]
    fn a_field_an_error_empties_is_reported_once() {
        let files = Files::new()
            .node("core", CORE)
            .node("x", &node(json!({"tools": {"allow": ["c"]}})))
            .node(
                "task",
                &node(
                    json!({"kind": "procedure", "parents": ["x"], "tools": {"allow": ["a"]},
                             "steps": [{"id": "read", "tool": "a"}]}),
                ),
            );
        assert_eq!(
            Fixture::new().compile(&files, "task"),
            Err(vec![CompileError::EmptyMeet {
                node: "x".into(),
                field: "tools.allow"
            }])
        );
    }

    #[test]
    fn an_override_holds_down_a_chain_and_applies_once() {
        let files = Files::new()
            .node(
                "core",
                &core(json!({"rules": [{"id": "brief", "text": "Be brief."}]})),
            )
            .node(
                "long",
                &node(json!({"rules": [{"id": "long", "text": "Be thorough.", "overrides": "brief"}]})),
            )
            .node(
                "terse",
                &node(json!({"kind": "task", "parents": ["long"],
                             "rules": [{"id": "terse", "text": "Be terse.", "overrides": "long"}]})),
            )
            .node(
                "again",
                &node(json!({"kind": "task", "parents": ["long"],
                             "rules": [{"id": "again", "text": "Be brief.", "overrides": "brief"}]})),
            );
        let run = Fixture::new().compile(&files, "terse").unwrap();
        assert_eq!(
            run.config.system.as_deref(),
            Some("# core\n\n# long\n\n# terse\n- Be terse.")
        );
        assert_eq!(
            Fixture::new().compile(&files, "again"),
            Err(vec![CompileError::OverrideConflict {
                rule: "brief".into()
            }])
        );
    }

    #[test]
    fn rules_follow_merge_order_and_override_only_ancestors() {
        let core = json!({"schema": 1, "kind": "core",
            "rules": [{"id": "brief", "text": "Be brief."}, {"id": "cite", "text": "Cite sources."}],
            "tools": {"allow": ["a"]},
            "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local"]},
            "budget": {"turns": 4, "tokens": 1000, "usd_micros": 0, "wall_s": 60}});
        let files = Files::new()
            .node("core", &core.to_string())
            .node(
                "long",
                &node(json!({"rules": [{"id": "long", "text": "Be thorough.", "overrides": "brief"}]})),
            )
            .node("task", &node(json!({"kind": "task", "parents": ["long"]})));
        let run = Fixture::new().compile(&files, "task").unwrap();
        assert_eq!(
            run.config.system.as_deref(),
            Some("# core\n- Cite sources.\n\n# long\n- Be thorough.\n\n# task")
        );
        assert_eq!(
            run.revisions
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            ["core", "long", "task"]
        );

        let files = files
            .node(
                "side",
                &node(
                    json!({"rules": [{"id": "side", "text": "x", "overrides": "long"},
                                       {"id": "cite", "text": "y"}]}),
                ),
            )
            .node(
                "twice",
                &node(json!({"rules": [{"id": "short", "text": "z", "overrides": "brief"}]})),
            )
            .node(
                "all",
                &node(json!({"kind": "task", "parents": ["long", "side", "twice"]})),
            );
        assert_eq!(
            Fixture::new().compile(&files, "all"),
            Err(vec![
                CompileError::UnknownOverride {
                    node: "side".into(),
                    rule: "side".into(),
                    overrides: "long".into()
                },
                CompileError::DuplicateRule {
                    node: "side".into(),
                    rule: "cite".into()
                },
                CompileError::OverrideConflict {
                    rule: "brief".into()
                },
            ])
        );
    }

    #[test]
    fn checks_and_variables_resolve_against_the_host() {
        let files = Files::new().node("core", CORE).node(
            "proc",
            &node(json!({
                "kind": "procedure",
                "defaults": {"days": 7, "limit": 3},
                "steps": [
                    {"id": "one", "tool": "a", "args": {"from": "{today}", "n": "{limit}"}, "bind": "found"},
                    {"id": "two", "tool": "b", "args": {"q": "{found.0} {nowhere}"}, "bind": "days"},
                ],
                "tests": ["ok", "typo"],
            })),
        );
        assert_eq!(
            Fixture::new().compile(&files, "proc"),
            Err(vec![
                CompileError::UnknownCheck {
                    node: "proc".into(),
                    check: "typo".into()
                },
                CompileError::UnknownVariable {
                    step: "two".into(),
                    name: "nowhere".into()
                },
                CompileError::Shadowed {
                    step: "two".into(),
                    name: "days".into()
                },
            ])
        );
        assert_eq!(
            Fixture::new().compile(&files, "absent"),
            Err(vec![CompileError::UnknownNode {
                id: "absent".into()
            }])
        );
    }

    #[test]
    fn step_tools_are_required_and_must_fit_the_effects() {
        let files = Files::new()
            .node("core", &CORE.replace(r#"["a", "b"]"#, r#"["a", "b", "w"]"#))
            .node(
                "proc",
                &node(json!({"kind": "procedure", "steps": [
                    {"id": "write", "tool": "w"},
                    {"id": "read", "tool": "a"},
                ]})),
            );
        let mut fixture = Fixture::new();
        fixture.granted = names(&["b", "w"]);
        assert_eq!(
            fixture.compile(&files, "proc"),
            Err(vec![
                CompileError::ToolEffects {
                    node: "proc".into(),
                    tool: "w".into()
                },
                CompileError::Scope(ScopeError::RequiredToolUnavailable {
                    node: "proc".into(),
                    name: "a".into()
                }),
            ])
        );
        let run = fixture.compile(&files, "core").unwrap();
        let tools: Vec<&str> = run
            .config
            .tools
            .iter()
            .map(|t| t.spec().name.as_str())
            .collect();
        assert_eq!(tools, ["b"], "ungranted and write tools are left out");
    }
}
