//! Compiles a node and its ancestors into what one run needs.
//!
//! Each node is merged after its parents, and an agent profile after the
//! target. Constraints narrow by meet, so a node or profile can only take
//! authority away; what it asks for beyond its ancestors is dropped with a
//! lint.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use june_agent::{Config, ToolDef, ToolEffect};
use serde_json::Value;

use super::library::{Library, Node};
use super::profile::Profile;
use super::spec::{
    Arg, Autonomy, Budget, Caveats, DataClass, Effect, Egress, NodeSpec, Rule, Step,
};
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
    /// Sources the person authorised, such as calendars.
    pub sources: &'a BTreeSet<String>,
}

/// The model choice for one compilation; it does not enter the prompt ID.
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub name: &'a str,
    pub max_tokens: Option<u32>,
    pub disable_thinking: bool,
    /// Most tokens one request may take: the model's window less room for
    /// the output. `None` means no limit.
    pub context: Option<u32>,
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
    /// The node, or for the profile's own fields the profile.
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
    /// Only the target supplies steps. Selecting a child as a new target
    /// does not preserve the parent's procedure.
    pub steps: Vec<Step>,
    /// Checks that must all pass before the task counts as done.
    pub checks: BTreeSet<String>,
    /// The sources the run's tool handlers may read: the host's, narrowed
    /// by the profile.
    pub sources: BTreeSet<String>,
    pub lints: Vec<Lint>,
}

/// Why a node cannot be compiled. `compile` reports every error it finds.
#[derive(Debug, Eq, PartialEq)]
pub enum CompileError {
    UnknownNode {
        id: String,
    },
    /// The profile does not run this target.
    Ineligible {
        profile: String,
        target: String,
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
            Self::Ineligible { profile, target } => {
                write!(f, "profile `{profile}` does not run `{target}`")
            }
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

/// Merges `target`'s lineage, then `profile`, selects its tools and fixes
/// its prompt. Without a profile the run keeps the procedure's limits and
/// every source the host authorised.
pub fn compile(
    library: &Library,
    target: &str,
    profile: Option<&Profile>,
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
    let mut bounds = bounds.remove(target).expect("target merged");
    let mut emptied = emptied.remove(target).expect("target merged");
    let mut sources = host.sources.clone();
    if let Some(profile) = profile {
        if !profile.targets.contains(target) {
            errors.push(CompileError::Ineligible {
                profile: profile.id.clone(),
                target: target.to_owned(),
            });
        }
        let mut narrow = Narrow {
            node: &profile.id,
            emptied,
            lints: &mut lints,
            errors: &mut errors,
        };
        let allow = profile.tools.as_ref();
        bounds = narrow.limits(bounds, allow, None, &profile.caveats, profile.budget);
        sources = narrow.set("sources", sources, profile.sources.as_ref());
        emptied = narrow.emptied;
    }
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
        system: Some(system(
            &lineage,
            &rules,
            profile.and_then(|p| p.style.as_deref()),
        )),
        tools,
        max_tokens: model.max_tokens,
        disable_thinking: model.disable_thinking,
        turn_limit: Some(bounds.turns),
        context: model.context,
        earlier: None,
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
        sources,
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
        let inherited = parents.fold(first.clone(), Bounds::meet);
        let allow = spec.tools.as_ref().and_then(|t| t.allow.as_ref());
        let deny = spec.tools.as_ref().map(|t| &t.deny);
        let caveats = spec.caveats.clone().unwrap_or_default();
        let budget = spec.budget.unwrap_or_default();
        self.limits(inherited, allow, deny, &caveats, budget)
    }

    /// Narrows `b` by what one node or profile sets.
    fn limits(
        &mut self,
        mut b: Bounds,
        allow: Option<&BTreeSet<String>>,
        deny: Option<&BTreeSet<String>>,
        caveats: &Caveats,
        budget: Budget,
    ) -> Bounds {
        b.tools = self.set(ALLOW, b.tools, allow);
        if let Some(deny) = deny {
            b.tools.retain(|tool| !deny.contains(tool));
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
/// Each node's body and active rules, target last, then the style.
fn system(lineage: &[&Node], rules: &BTreeSet<&str>, style: Option<&str>) -> String {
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
    sections.extend(
        style
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    );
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
mod tests;
