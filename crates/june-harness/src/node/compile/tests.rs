use super::*;
use crate::node::testing::{CORE, Files, Fixture, core, names, node};
use serde_json::json;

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
    assert_eq!(run.config.context, Some(30_000));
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
                &node(json!({"tools": {"allow": ["a", "b"]}, "defaults": {"k": 1, "same": true}})),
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
            &node(json!({"kind": "task", "parents": ["x", "y"], "tools": {"allow": ["a", "b"]}})),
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
