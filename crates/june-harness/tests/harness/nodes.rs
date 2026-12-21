//! The synthetic node library in `tests/fixtures/nodes/`, compiled and
//! run as tasks.

use std::collections::{BTreeMap, BTreeSet};

use june_agent::{Entry, ToolDef, ToolEffect, ToolResult};
use june_harness::node::spec::Autonomy;
use june_harness::node::{CompileError, Host, Library, Lint, Model, RunSpec, compile};
use june_harness::scope::ScopeError;
use june_harness::task::{Effect, Input, Meter, Open, Outcome, Pricing, Record, Task};
use june_llm::{Message, Part, Protocol, StopReason, ToolSpec, Usage};
use serde_json::{Value, json};

macro_rules! node_files {
    ($($id:literal),*) => {
        [$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("../fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("../fixtures/nodes/", $id, "/node.json"))),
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

fn tool(name: &str, effect: ToolEffect, properties: Value) -> ToolDef {
    let spec = ToolSpec {
        name: name.into(),
        description: format!("Synthetic {name}."),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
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
            tool("bank.pay", ToolEffect::Spend, json!({})),
            tool(
                "bills.list",
                ToolEffect::Read,
                json!({"days": {"type": "integer"}}),
            ),
            tool(
                "calendar.list",
                ToolEffect::Read,
                json!({"from": {"type": "string"}, "to": {"type": "string"}}),
            ),
            tool("notes.search", ToolEffect::Read, json!({})),
            tool(
                "outbox.hold",
                ToolEffect::Write,
                json!({"summary": {"type": "string"}}),
            ),
            tool(
                "weather.get",
                ToolEffect::Read,
                json!({"city": {"type": "string"}}),
            ),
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
            disable_thinking: false,
            context: None,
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

fn feed(task: &mut Task, input: Input) -> Vec<Effect> {
    let mut out = Vec::new();
    task.step(input, &mut out);
    out
}

fn start(task: &mut Task) -> Vec<Effect> {
    let variables: BTreeMap<String, Value> = [
        ("home_city".to_owned(), json!("Lisbon")),
        ("today".to_owned(), json!("2026-12-15")),
    ]
    .into();
    feed(
        task,
        Input::Start {
            variables,
            request: None,
        },
    )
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

fn calls(effects: &[Effect]) -> Vec<(&str, &Value)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::RunTools(calls) => Some(calls),
            _ => None,
        })
        .flatten()
        .map(|call| (call.name.as_str(), &call.arguments))
        .collect()
}

const LOCAL: Meter = Meter {
    protocol: Protocol::OpenAiCompatible,
    price: Pricing::Free,
};

fn ended(effects: &[Effect]) -> Option<&Outcome> {
    effects.iter().find_map(|effect| match effect {
        Effect::Done(outcome) => Some(outcome),
        _ => None,
    })
}

#[test]
fn the_morning_brief_reads_then_writes_and_waits_on_its_checks() {
    let mut task = Task::new(
        World::new().compile(&FILES, "morning-brief").unwrap(),
        LOCAL,
    );
    let out = start(&mut task);
    assert_eq!(
        calls(&out),
        [(
            "calendar.list",
            &json!({"from": "2026-12-15", "to": "2026-12-15"})
        )]
    );
    let events = json!([
        {"id": "e2", "at": "15:00", "title": "Review"},
        {"id": "e1", "at": "09:00", "title": "Stand-up <b>"},
    ]);
    let out = feed(&mut task, done("events", events));
    assert_eq!(calls(&out), [("weather.get", &json!({"city": "Lisbon"}))]);

    let out = feed(&mut task, done("weather", json!({"high": 17})));
    let prompt = out
        .iter()
        .find_map(|effect| match effect {
            Effect::Append(Record::Run(Entry::User { text, .. })) => Some(text.as_str()),
            _ => None,
        })
        .unwrap();
    let events_at = prompt.find("<events>").unwrap();
    assert!(events_at < prompt.find("<weather>").unwrap());
    assert!(prompt.contains("Stand-up \\u003cb>"), "{prompt}");
    assert!(out.iter().any(|e| matches!(e, Effect::CallModel(_))));

    let reply = Input::ModelDone(Message {
        parts: vec![Part::Text("09:00 Stand-up [e1], 15:00 Review [e2].".into())],
        stop: StopReason::Stop,
        usage: Usage::default(),
        failure: None,
    });
    let out = feed(&mut task, reply);
    let Some(Effect::Check(checks)) = out.last() else {
        panic!("{out:?}")
    };
    assert_eq!(
        checks.names,
        [
            "brief-cites-events",
            "brief-under-120-words",
            "cites-results"
        ]
    );
    assert_eq!(checks.bindings["weather"], json!({"high": 17}));
    let checked = |pairs: &[(&str, bool)]| {
        let results = pairs
            .iter()
            .map(|(name, passed)| (name.to_string(), *passed));
        Input::Checked(results.collect())
    };
    let out = feed(
        &mut task,
        checked(&[("cites-results", true), ("unknown", false)]),
    );
    assert_eq!(out.len(), 1, "one record, and the task still waits");
    let out = feed(
        &mut task,
        checked(&[
            ("brief-cites-events", false),
            ("brief-under-120-words", true),
            ("cites-results", false),
        ]),
    );
    assert_eq!(out.len(), 4, "two records, the end and done");
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Checks(vec![
            "brief-cites-events".into()
        ])))
    );
    assert!(task.is_done());
}

#[test]
fn an_empty_calendar_ends_the_brief_silently_without_a_model_call() {
    let mut task = Task::new(
        World::new().compile(&FILES, "morning-brief").unwrap(),
        LOCAL,
    );
    let mut effects = start(&mut task);
    effects.extend(feed(&mut task, done("events", json!([]))));
    effects.extend(feed(&mut task, done("weather", json!({"high": 17}))));
    assert_eq!(ended(&effects), Some(&Outcome::Silent));
    assert!(!effects.iter().any(|e| matches!(e, Effect::CallModel(_))));
    assert!(matches!(
        effects.last(),
        Some(Effect::Done(Outcome::Silent))
    ));
}

#[test]
fn bills_are_held_one_at_a_time_with_typed_arguments() {
    let mut task = Task::new(World::new().compile(&FILES, "bills").unwrap(), LOCAL);
    let out = start(&mut task);
    assert_eq!(calls(&out), [("bills.list", &json!({"days": 7}))]);
    let due = json!([
        {"payee": "Water", "amount": "21.40", "due": "2026-12-18"},
        {"payee": "Power", "amount": "64.10", "due": "2026-12-20"},
    ]);
    let out = feed(&mut task, done("due", due));
    assert_eq!(
        calls(&out),
        [(
            "outbox.hold",
            &json!({"summary": "Water 21.40 due 2026-12-18"})
        )]
    );
    let out = feed(&mut task, done("hold.0", json!(null)));
    assert_eq!(calls(&out).len(), 1);
    let out = feed(&mut task, done("hold.1", json!(null)));
    let Some(Effect::Check(checks)) = out.last() else {
        panic!("{out:?}")
    };
    assert_eq!(checks.answer, "", "a procedure without a model step");
}
