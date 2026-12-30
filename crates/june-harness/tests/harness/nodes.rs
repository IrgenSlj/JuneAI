//! The synthetic node library in `tests/fixtures/nodes/`, compiled and
//! run as tasks.

use std::collections::{BTreeMap, BTreeSet};

use june_agent::{Entry, ToolDef, ToolEffect, ToolResult};
use june_harness::node::profile::Profile;
use june_harness::node::spec::{Autonomy, Budget, Caveats, Egress};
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
    sources: BTreeSet<String>,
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
            sources: names(&["course-calendar", "personal-calendar"]),
        }
    }

    fn compile(&self, files: &[(&str, &str)], target: &str) -> Result<RunSpec, Vec<CompileError>> {
        self.compile_as(files, target, None)
    }

    fn compile_as(
        &self,
        files: &[(&str, &str)],
        target: &str,
        profile: Option<&Profile>,
    ) -> Result<RunSpec, Vec<CompileError>> {
        let host = Host {
            registry: &self.registry,
            granted: &self.granted,
            variables: &self.variables,
            checks: &self.checks,
            sources: &self.sources,
        };
        let model = Model {
            name: "local",
            max_tokens: None,
            disable_thinking: false,
            context: None,
        };
        compile(&Library::load(files).unwrap(), target, profile, model, host)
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

/// Daily planning: both calendars, the brief's own limits.
fn daily() -> Profile {
    Profile {
        id: "daily".into(),
        targets: names(&["morning-brief", "week-planning"]),
        style: Some("Keep it short and plain.".into()),
        sources: None,
        tools: None,
        caveats: Caveats::default(),
        budget: Budget::default(),
    }
}

/// Study: the course calendar only, and fewer turns.
fn study() -> Profile {
    Profile {
        id: "study".into(),
        targets: names(&["morning-brief"]),
        style: Some("Lead with classes and deadlines.".into()),
        sources: Some(names(&["course-calendar"])),
        tools: None,
        caveats: Caveats::default(),
        budget: Budget {
            turns: Some(2),
            ..Budget::default()
        },
    }
}

fn brief_as(profile: &Profile) -> Result<RunSpec, Vec<CompileError>> {
    World::new().compile_as(&FILES, "morning-brief", Some(profile))
}

#[test]
fn both_profiles_keep_the_briefs_steps_checks_and_silence() {
    let plain = World::new().compile(&FILES, "morning-brief").unwrap();
    for profile in [daily(), study()] {
        let run = brief_as(&profile).unwrap();
        assert_eq!(run.steps, plain.steps, "{}", profile.id);
        assert_eq!(run.checks, plain.checks, "{}", profile.id);
        let mut task = Task::new(run, LOCAL);
        let mut effects = start(&mut task);
        effects.extend(feed(&mut task, done("events", json!([]))));
        effects.extend(feed(&mut task, done("weather", json!({"high": 17}))));
        assert_eq!(ended(&effects), Some(&Outcome::Silent), "{}", profile.id);
        assert!(!effects.iter().any(|e| matches!(e, Effect::CallModel(_))));
    }
}

#[test]
fn the_study_profile_loses_the_personal_calendar_and_turns() {
    let plain = World::new().compile(&FILES, "morning-brief").unwrap();
    let daily = brief_as(&daily()).unwrap();
    let study = brief_as(&study()).unwrap();
    assert_eq!(
        plain.sources,
        names(&["course-calendar", "personal-calendar"])
    );
    assert_eq!(daily.sources, plain.sources);
    assert_eq!(daily.bounds, plain.bounds);
    assert_eq!(study.sources, names(&["course-calendar"]));
    assert_eq!((study.bounds.turns, study.config.turn_limit), (2, Some(2)));
    assert_eq!(tool_names(&study), tool_names(&daily));
    assert!(study.lints.iter().all(|lint| lint.node != "study"));
}

#[test]
fn a_profile_cannot_widen_what_the_brief_and_host_allow() {
    let wide = Profile {
        sources: Some(names(&["course-calendar", "work-calendar"])),
        tools: Some(names(&["calendar.list", "notes.search", "weather.get"])),
        caveats: Caveats {
            egress: Some([Egress::Local, Egress::Remote].into()),
            autonomy: Some(Autonomy::Unattended),
            ..Caveats::default()
        },
        budget: Budget {
            turns: Some(40),
            ..Budget::default()
        },
        ..study()
    };
    let run = brief_as(&wide).unwrap();
    let plain = World::new().compile(&FILES, "morning-brief").unwrap();
    assert_eq!(run.bounds, plain.bounds);
    assert_eq!(tool_names(&run), ["calendar.list", "weather.get"]);
    assert_eq!(run.sources, names(&["course-calendar"]));
    let mut dropped: Vec<&str> = run
        .lints
        .iter()
        .filter(|lint| lint.node == "study")
        .map(|lint| lint.field)
        .collect();
    dropped.sort_unstable();
    assert_eq!(
        dropped,
        [
            "budget.turns",
            "caveats.autonomy",
            "caveats.egress",
            "sources",
            "tools.allow"
        ]
    );

    let elsewhere = Profile {
        sources: Some(names(&["work-calendar"])),
        ..study()
    };
    assert_eq!(
        brief_as(&elsewhere).unwrap_err(),
        [CompileError::EmptyMeet {
            node: "study".into(),
            field: "sources"
        }]
    );
}

#[test]
fn a_style_edit_changes_the_prompt_and_nothing_the_run_may_do() {
    let before = brief_as(&study()).unwrap();
    let edited = Profile {
        style: Some("Use bullet points.".into()),
        ..study()
    };
    let after = brief_as(&edited).unwrap();
    assert_ne!(after.prompt_id, before.prompt_id);
    let system = after.config.system.as_deref().unwrap();
    assert!(
        system.ends_with("At most 120 words.\n\nUse bullet points."),
        "{system}"
    );
    assert_eq!(after.bounds, before.bounds);
    assert_eq!(after.sources, before.sources);
    assert_eq!(after.steps, before.steps);
    assert_eq!(after.checks, before.checks);
    assert_eq!(tool_names(&after), tool_names(&before));
}

#[test]
fn a_profile_without_a_required_tool_stops_before_inference() {
    let no_calendar = Profile {
        tools: Some(names(&["weather.get"])),
        ..study()
    };
    assert_eq!(
        brief_as(&no_calendar).unwrap_err(),
        [CompileError::Scope(ScopeError::RequiredToolUnavailable {
            node: "morning-brief".into(),
            name: "calendar.list".into()
        })]
    );
}

#[test]
fn a_profile_runs_only_its_own_targets() {
    let errors = World::new()
        .compile_as(&FILES, "bills", Some(&study()))
        .unwrap_err();
    assert_eq!(
        errors,
        [CompileError::Ineligible {
            profile: "study".into(),
            target: "bills".into()
        }]
    );
    assert_eq!(
        errors[0].to_string(),
        "profile `study` does not run `bills`"
    );
}
