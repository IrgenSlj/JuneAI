//! The synthetic node library in `tests/fixtures/nodes/`.

use std::collections::BTreeSet;

use june_agent::{ToolDef, ToolEffect};
use june_harness::node::spec::Autonomy;
use june_harness::node::{CompileError, Host, Library, Lint, Model, RunSpec, compile};
use june_harness::scope::ScopeError;
use june_llm::ToolSpec;
use serde_json::json;

macro_rules! node_files {
    ($($id:literal),*) => {
        [$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("fixtures/nodes/", $id, "/node.json"))),
        )*]
    };
}

const FILES: [(&str, &str); 12] = node_files!(
    "bills",
    "core",
    "days",
    "money",
    "morning-brief",
    "week-planning"
);

fn ids<'a>(nodes: impl IntoIterator<Item = &'a june_harness::node::Node>) -> Vec<&'a str> {
    nodes.into_iter().map(|n| n.id.as_str()).collect()
}

#[test]
fn fixture_library_loads_in_any_file_order() {
    let library = Library::load(&FILES).unwrap();
    assert_eq!(
        ids(library.nodes()),
        [
            "bills",
            "core",
            "days",
            "money",
            "morning-brief",
            "week-planning"
        ]
    );
    assert_eq!(
        ids(library.lineage("morning-brief").unwrap()),
        ["core", "days", "morning-brief"]
    );
    assert_eq!(
        ids(library.lineage("bills").unwrap()),
        ["core", "money", "bills"]
    );

    let mut files = FILES;
    files.reverse();
    for _ in 0..files.len() {
        files.rotate_left(5);
        assert_eq!(Library::load(&files).unwrap(), library);
    }
}

fn tool(name: &str, effect: ToolEffect) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("Synthetic {name}."),
        parameters: json!({"type": "object", "additionalProperties": false}),
    };
    ToolDef::new(spec, vec![effect]).unwrap()
}

fn names(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

struct World {
    registry: Vec<ToolDef>,
    granted: BTreeSet<String>,
    variables: BTreeSet<String>,
    checks: BTreeSet<String>,
}

impl World {
    fn new() -> Self {
        let registry = vec![
            tool("bank.pay", ToolEffect::Spend),
            tool("bills.list", ToolEffect::Read),
            tool("calendar.list", ToolEffect::Read),
            tool("notes.search", ToolEffect::Read),
            tool("outbox.hold", ToolEffect::Write),
            tool("weather.get", ToolEffect::Read),
        ];
        let granted = registry.iter().map(|t| t.spec().name.clone()).collect();
        World {
            registry,
            granted,
            variables: names(&["home_city", "today"]),
            checks: names(&[
                "amounts-exact",
                "brief-cites-events",
                "brief-under-120-words",
                "cites-results",
                "keeps-free-evenings",
                "never-pays",
            ]),
        }
    }

    fn compile(&self, files: &[(&str, &str)], target: &str) -> Result<RunSpec, Vec<CompileError>> {
        let host = Host {
            registry: &self.registry,
            granted: &self.granted,
            variables: &self.variables,
            checks: &self.checks,
        };
        let model = Model {
            name: "local",
            max_tokens: None,
        };
        compile(&Library::load(files).unwrap(), target, model, host)
    }
}

fn tool_names(run: &RunSpec) -> Vec<&str> {
    run.config
        .tools
        .iter()
        .map(|t| t.spec().name.as_str())
        .collect()
}

#[test]
fn the_morning_brief_stays_at_ask_and_names_the_widening_node() {
    let run = World::new().compile(&FILES, "morning-brief").unwrap();
    assert_eq!(run.bounds.autonomy, Autonomy::Ask);
    assert_eq!(
        run.lints,
        [Lint {
            node: "morning-brief".into(),
            field: "caveats.autonomy"
        }]
    );
    assert_eq!(tool_names(&run), ["calendar.list", "weather.get"]);
    assert_eq!(
        run.checks,
        names(&[
            "brief-cites-events",
            "brief-under-120-words",
            "cites-results"
        ])
    );
    let order: Vec<&str> = run.revisions.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(order, ["core", "days", "morning-brief"]);
    assert_eq!(run.config.turn_limit, Some(4));
    assert_eq!(run.defaults["locale"], json!("en-GB"));
    assert_eq!(run.steps.len(), 3);
}

#[test]
fn bills_never_reach_the_payment_tool() {
    let run = World::new().compile(&FILES, "bills").unwrap();
    assert_eq!(tool_names(&run), ["bills.list", "outbox.hold"]);
    assert!(!run.bounds.tools.contains("bank.pay"));
    assert_eq!(run.defaults["window_days"], json!(7));
    assert_eq!(run.defaults["currency"], json!("EUR"));
}

#[test]
fn the_prompt_id_follows_content_not_file_order() {
    let world = World::new();
    let first = world.compile(&FILES, "week-planning").unwrap();
    let mut files = FILES;
    files.reverse();
    assert_eq!(world.compile(&files, "week-planning").unwrap(), first);

    let edited = FILES[3]
        .1
        .replace("Report only steps", "Report only the steps");
    assert_ne!(edited, FILES[3].1, "the core rule text changed");
    files = FILES;
    files[3].1 = &edited;
    let changed = world.compile(&files, "week-planning").unwrap();
    assert_ne!(changed.prompt_id, first.prompt_id);
    assert_ne!(changed.revisions[0], first.revisions[0]);
    assert_eq!(changed.revisions[1], first.revisions[1]);
}

#[test]
fn a_missing_grant_or_variable_fails_with_its_source() {
    let mut world = World::new();
    world.granted.remove("weather.get");
    world.variables.remove("home_city");
    assert_eq!(
        world.compile(&FILES, "morning-brief"),
        Err(vec![
            CompileError::UnknownVariable {
                step: "weather".into(),
                name: "home_city".into()
            },
            CompileError::Scope(ScopeError::RequiredToolUnavailable {
                node: "morning-brief".into(),
                name: "weather.get".into()
            }),
        ])
    );
}
