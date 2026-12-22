use crate::support;

use june_agent::{
    Call, Config, Effect, Entry, Input, Origin, Outcome, Pending, Reason, Run, ToolEffect,
    ToolResult, resume, text,
};
use june_llm::{Failure, Input as Wire, Part, Script, StopReason, Usage};
use serde_json::{Value, json};
use support::{Driver, Order, Trigger, config, def, ok_tool};

fn call(id: &str, name: &str) -> Part {
    call_with(id, name, json!({}))
}

fn call_with(id: &str, name: &str, arguments: Value) -> Part {
    Part::ToolCall {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments,
        malformed: None,
    }
}

fn reply(parts: Vec<Part>) -> Script {
    Script {
        parts,
        ..Script::text("")
    }
}

fn stop(parts: Vec<Part>, stop: StopReason) -> Script {
    Script {
        parts,
        stop,
        ..Script::text("")
    }
}

fn text_reply(text: &str) -> Script {
    Script::text(text)
}

fn tools() -> Vec<june_agent::ToolDef> {
    vec![
        def("read", vec![ToolEffect::Read]),
        def("write", vec![ToolEffect::Write]),
        def("plain", vec![]),
    ]
}

fn driver(config: Config, replies: Vec<Script>) -> Driver {
    let mut d = Driver::new(config, Vec::new(), replies);
    d.tool("read", ok_tool("read"));
    d.tool("write", ok_tool("write"));
    d.tool("plain", ok_tool("plain"));
    d
}

fn result_ids(entries: &[Entry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Result { call_id, .. } => Some(call_id.clone()),
            _ => None,
        })
        .collect()
}

fn outcome(d: &Driver) -> Outcome {
    d.end.clone().expect("the run ended").outcome
}

fn tool_result_ids(request: &june_llm::Request) -> Vec<String> {
    request
        .messages
        .iter()
        .filter_map(|message| match message {
            Wire::ToolResult { call_id, .. } => Some(call_id.clone()),
            _ => None,
        })
        .collect()
}

fn model_calls(d: &Driver) -> usize {
    d.effects
        .iter()
        .filter(|effect| matches!(effect, Effect::CallModel(_)))
        .count()
}

#[test]
fn a_call_then_an_answer() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("done")],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
    assert_eq!(d.requests.len(), 2);
    let second = &d.requests[1].messages;
    assert_eq!(second.len(), 3);
    assert!(matches!(&second[1], Wire::Assistant(parts) if parts.len() == 1));
    assert_eq!(
        second[2],
        Wire::ToolResult {
            call_id: "c1".into(),
            name: "read".into(),
            content: "read ok".into(),
            is_error: false
        }
    );
    assert_eq!(d.done_count(), 1);
    assert!(d.run.is_done());
}

#[test]
fn groups_follow_declared_effects_and_requests_keep_model_order() {
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![
                call("A", "read"),
                call("B", "read"),
                call("C", "write"),
                call("D", "read"),
            ]),
            text_reply("done"),
        ],
    );
    d.order = Order::Reverse;
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        d.run_tools_calls(),
        vec![vec!["A", "B"], vec!["C"], vec!["D"]]
    );
    assert_eq!(result_ids(d.run.entries()), vec!["B", "A", "C", "D"]);
    assert_eq!(tool_result_ids(&d.requests[1]), vec!["A", "B", "C", "D"]);
    let dispatches = d
        .run
        .entries()
        .iter()
        .filter(|entry| matches!(entry, Entry::Dispatched { .. }))
        .count();
    assert_eq!(dispatches, 3);
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn a_tool_with_no_declared_effects_runs_alone() {
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![
                call("A", "read"),
                call("P", "plain"),
                call("Q", "plain"),
                call("B", "read"),
            ]),
            text_reply("done"),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        d.run_tools_calls(),
        vec![vec!["A"], vec!["P"], vec!["Q"], vec!["B"]]
    );
}

#[test]
fn a_cut_reply_runs_nothing() {
    let mut d = driver(
        config(tools()),
        vec![
            stop(vec![call("c1", "read")], StopReason::Length),
            text_reply("again"),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    assert!(d.run_tools_calls().is_empty());
    assert_eq!(outcome(&d), Outcome::Answered);
    assert!(d.run.entries().iter().any(|entry| matches!(
        entry,
        Entry::Result { result, reason: Some(Reason::NotRun), .. }
            if result.content == text::NOT_RUN_CUT && result.is_error
    )));
    assert_eq!(model_calls(&d), 2);

    let mut d = driver(
        config(tools()),
        vec![stop(vec![Part::Text("half".into())], StopReason::Length)],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Cut);
    assert_eq!(model_calls(&d), 1);
}

#[test]
fn the_turn_limit_ends_the_run_without_a_model_call() {
    let mut cfg = config(tools());
    cfg.turn_limit = Some(1);
    let mut d = driver(cfg, vec![reply(vec![call("c1", "read")]), text_reply("x")]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Budget);
    assert_eq!(model_calls(&d), 1);
    assert_eq!(result_ids(d.run.entries()), vec!["c1"]);
}

#[test]
fn steering_lands_after_results_and_before_the_next_request() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("done")],
    );
    d.hook(
        Trigger::Tools(0),
        vec![Input::Steer("change course".into())],
    );
    d.run_all(Input::Prompt("go".into()));
    let kinds: Vec<&str> = d
        .run
        .entries()
        .iter()
        .map(|entry| match entry {
            Entry::User {
                origin: Origin::Prompt,
                ..
            } => "prompt",
            Entry::User {
                origin: Origin::Steer,
                ..
            } => "steer",
            Entry::Assistant { .. } => "assistant",
            Entry::Dispatched { .. } => "dispatched",
            Entry::Result { .. } => "result",
            Entry::Cleared { .. } => "cleared",
            Entry::Summary { .. } => "summary",
            Entry::Refuted { .. } => "refuted",
            Entry::End(_) => "end",
            Entry::User { .. } => "user",
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            "prompt",
            "assistant",
            "dispatched",
            "result",
            "steer",
            "assistant",
            "end"
        ]
    );
    assert!(matches!(
        d.requests[1].messages.last(),
        Some(Wire::User(text)) if text == "change course"
    ));
}

#[test]
fn steering_during_a_final_answer_makes_one_more_model_call() {
    let mut d = driver(
        config(tools()),
        vec![text_reply("first"), text_reply("second")],
    );
    d.hook(Trigger::Model(0), vec![Input::Steer("also".into())]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(model_calls(&d), 2);
    assert_eq!(outcome(&d), Outcome::Answered);
    assert!(d.end.as_ref().is_some_and(|end| end.pending.is_empty()));
}

#[test]
fn abort_during_the_model_keeps_partial_text() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![
            Part::Text("partial".into()),
            call("c1", "read"),
        ])],
    );
    d.hook(Trigger::Model(0), vec![Input::Abort]);
    d.run_all(Input::Prompt("go".into()));
    assert!(d.effects.contains(&Effect::CancelModel));
    assert_eq!(outcome(&d), Outcome::Aborted);
    assert!(d.run_tools_calls().is_empty());
    let assistant = d
        .run
        .entries()
        .iter()
        .find_map(|entry| match entry {
            Entry::Assistant { parts, stop, .. } => Some((parts.clone(), *stop)),
            _ => None,
        })
        .expect("an assistant entry");
    assert_eq!(
        assistant,
        (vec![Part::Text("partial".into())], StopReason::Aborted)
    );
}

#[test]
fn abort_without_text_appends_no_assistant() {
    let mut d = driver(config(tools()), vec![reply(vec![call("c1", "read")])]);
    d.hook(Trigger::Model(0), vec![Input::Abort]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Aborted);
    assert!(
        !d.run
            .entries()
            .iter()
            .any(|entry| matches!(entry, Entry::Assistant { .. }))
    );
}

#[test]
fn abort_during_tools_keeps_real_results_and_marks_the_rest() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![
            call("A", "read"),
            call("B", "read"),
            call("C", "write"),
        ])],
    );
    d.tool(
        "read",
        Box::new(|call| {
            if call.id == "A" {
                Some(ToolResult::ok("a real result"))
            } else {
                None
            }
        }),
    );
    d.hook(Trigger::Tools(0), vec![Input::Abort]);
    d.hook(Trigger::CancelTools, vec![Input::GraceOver]);
    d.run_all(Input::Prompt("go".into()));
    assert!(
        d.effects
            .contains(&Effect::CancelTools(vec!["A".into(), "B".into()]))
    );
    assert_eq!(outcome(&d), Outcome::Aborted);
    let results: Vec<(String, Option<Reason>, String)> = d
        .run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Result {
                call_id,
                result,
                reason,
                ..
            } => Some((call_id.clone(), *reason, result.content.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        results,
        vec![
            ("A".to_owned(), None, "a real result".to_owned()),
            (
                "B".to_owned(),
                Some(Reason::Aborted),
                text::ABORTED.to_owned()
            ),
            (
                "C".to_owned(),
                Some(Reason::NotRun),
                text::NOT_RUN_ABORT.to_owned()
            ),
        ]
    );
    assert_eq!(d.run_tools_calls(), vec![vec!["A", "B"]]);
}

#[test]
fn abort_ends_early_when_every_running_call_reports() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("A", "read"), call("C", "write")])],
    );
    d.hook(Trigger::Tools(0), vec![Input::Abort]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Aborted);
    assert_eq!(result_ids(d.run.entries()), vec!["A", "C"]);
    assert_eq!(d.run_tools_calls(), vec![vec!["A"]]);
}

#[test]
fn bad_calls_are_rejected_and_the_model_sees_them() {
    let malformed = Part::ToolCall {
        id: "m".into(),
        name: "read".into(),
        arguments: json!({}),
        malformed: Some("{\"a\":".into()),
    };
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![
                call("u", "ghost"),
                malformed,
                call_with("n", "read", json!([1, 2])),
                call("ok", "read"),
            ]),
            text_reply("done"),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(d.run_tools_calls(), vec![vec!["ok"]]);
    let reasons: Vec<(String, Option<Reason>, String)> = d
        .run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Result {
                call_id,
                result,
                reason,
                ..
            } => Some((call_id.clone(), *reason, result.content.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasons,
        vec![
            (
                "u".to_owned(),
                Some(Reason::Rejected),
                "There is no tool named \"ghost\". The tool did not run. Tools offered: \"read\", \"write\", \"plain\".".to_owned()
            ),
            (
                "m".to_owned(),
                Some(Reason::Rejected),
                "Arguments for tool \"read\" are not valid JSON: EOF while parsing a value at line 1 column 5. The tool did not run.\nReceived: {\"a\":".to_owned()
            ),
            (
                "n".to_owned(),
                Some(Reason::Rejected),
                "Invalid arguments for tool \"read\". The tool did not run.\n- (root): expected object, got array\nReceived: [1,2]".to_owned()
            ),
            ("ok".to_owned(), None, "read ok".to_owned()),
        ]
    );
    assert_eq!(tool_result_ids(&d.requests[1]), vec!["u", "m", "n", "ok"]);
    assert!(d.requests[1].messages.iter().any(|message| matches!(
        message,
        Wire::ToolResult { call_id, is_error: true, .. } if call_id == "u"
    )));
}

#[test]
fn refusal_and_failure_are_not_appended() {
    let mut d = driver(
        config(tools()),
        vec![stop(vec![Part::Text("no".into())], StopReason::Refusal)],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Refused);
    assert!(
        !d.run
            .entries()
            .iter()
            .any(|entry| matches!(entry, Entry::Assistant { .. }))
    );

    let mut d = driver(config(tools()), Vec::new());
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        outcome(&d),
        Outcome::Failed(Failure::Provider("faux: no scripted reply".into()))
    );

    let mut cut = text_reply("abc");
    cut.cut = true;
    let mut d = driver(config(tools()), vec![cut]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Failed(Failure::Incomplete));
}

#[test]
fn pending_messages_come_back_in_arrival_order() {
    let mut d = driver(config(tools()), vec![stop(vec![], StopReason::Refusal)]);
    d.hook(
        Trigger::Model(0),
        vec![
            Input::FollowUp("later".into()),
            Input::Steer("now".into()),
            Input::FollowUp("much later".into()),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        d.end.expect("end").pending,
        vec![
            Pending::FollowUp("later".into()),
            Pending::Steer("now".into()),
            Pending::FollowUp("much later".into()),
        ]
    );
}

#[test]
fn resume_closes_an_open_run() {
    let user = Entry::User {
        text: "go".into(),
        origin: Origin::Prompt,
    };
    let assistant = Entry::Assistant {
        parts: vec![call("a", "read"), call("b", "write")],
        stop: StopReason::ToolUse,
        usage: Default::default(),
    };
    let dispatched = Entry::Dispatched {
        call_ids: vec!["a".into()],
    };
    let entries = vec![user, assistant, dispatched];
    let closing = resume(&entries);
    assert_eq!(closing.len(), 3);
    assert!(matches!(
        &closing[0],
        Entry::Result { call_id, reason: Some(Reason::Interrupted), result, .. }
            if call_id == "a" && result.content == text::INTERRUPTED
    ));
    assert!(matches!(
        &closing[1],
        Entry::Result { call_id, reason: Some(Reason::NotRun), result, .. }
            if call_id == "b" && result.content == text::NOT_RUN_RESUME
    ));
    assert_eq!(closing[2], Entry::End(Outcome::Interrupted));

    let mut closed = entries;
    closed.extend(closing);
    assert!(resume(&closed).is_empty());
    assert!(resume(&[]).is_empty());
}

#[test]
fn ids_are_kept_when_good_and_minted_when_not() {
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![call("call_0", "read")]),
            reply(vec![
                call("call_0", "read"),
                call("a.b", "read"),
                call("", "read"),
            ]),
            text_reply("done"),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    let mut ids: Vec<String> = d
        .run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Assistant { parts, .. } => Some(parts.clone()),
            _ => None,
        })
        .flatten()
        .filter_map(|part| match part {
            Part::ToolCall { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec!["call_0", "june_1", "june_2", "june_3"]);
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
    assert_eq!(result_ids(d.run.entries()).len(), 4);
}

#[test]
fn terminating_results_end_the_run_unless_steering_is_queued() {
    let terminate = || -> support::ToolFn {
        Box::new(|_| {
            Some(ToolResult {
                terminate: true,
                ..ToolResult::ok("stop here")
            })
        })
    };
    let mut d = driver(config(tools()), vec![reply(vec![call("c1", "write")])]);
    d.tool("write", terminate());
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Terminated);
    assert_eq!(model_calls(&d), 1);

    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "write")]), text_reply("ok")],
    );
    d.tool("write", terminate());
    d.hook(Trigger::Tools(0), vec![Input::Steer("wait".into())]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
    assert_eq!(model_calls(&d), 2);

    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![call("c1", "write"), call("c2", "ghost")]),
            text_reply("ok"),
        ],
    );
    d.tool("write", terminate());
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn call_shaped_text_stays_text() {
    let mut d = driver(
        config(tools()),
        vec![text_reply(
            r#"{"name":"multiply","parameters":{"a":17,"b":3}}"#,
        )],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
    assert!(d.run_tools_calls().is_empty());
}

#[test]
fn inputs_that_do_not_fit_are_ignored() {
    let mut d = driver(config(tools()), vec![text_reply("done")]);
    d.send(Input::Abort);
    d.send(Input::GraceOver);
    d.send(Input::ToolDone {
        call_id: "x".into(),
        result: ToolResult::ok("late"),
    });
    assert!(d.effects.is_empty());
    d.run_all(Input::Prompt("go".into()));
    let count = d.effects.len();
    d.send(Input::Prompt("again".into()));
    d.send(Input::Abort);
    d.send(Input::Steer("x".into()));
    assert_eq!(d.effects.len(), count);
}

fn user_origins(d: &Driver) -> Vec<Origin> {
    d.run
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::User { origin, .. } => Some(*origin),
            _ => None,
        })
        .collect()
}

#[test]
fn steer_and_follow_up_can_start_a_run() {
    let mut d = driver(config(tools()), vec![text_reply("done")]);
    d.run_all(Input::Steer("go".into()));
    assert_eq!(user_origins(&d), vec![Origin::Steer]);
    let mut d = driver(config(tools()), vec![text_reply("done")]);
    d.run_all(Input::FollowUp("go".into()));
    assert_eq!(user_origins(&d), vec![Origin::FollowUp]);
}

#[test]
fn a_prompt_during_a_run_is_queued_as_a_follow_up() {
    let mut d = driver(config(tools()), vec![stop(vec![], StopReason::Refusal)]);
    d.hook(Trigger::Model(0), vec![Input::Prompt("p2".into())]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        d.end.expect("end").pending,
        vec![Pending::FollowUp("p2".into())]
    );

    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("done")],
    );
    d.hook(Trigger::Tools(0), vec![Input::Prompt("p2".into())]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
    assert_eq!(
        d.end.expect("end").pending,
        vec![Pending::FollowUp("p2".into())]
    );
}

#[test]
fn a_turn_limit_of_zero_makes_no_model_call() {
    let mut cfg = config(tools());
    cfg.turn_limit = Some(0);
    let mut d = driver(cfg, vec![text_reply("x")]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Budget);
    assert_eq!(model_calls(&d), 0);
}

#[test]
fn an_error_stop_without_a_failure_is_a_provider_failure() {
    let mut d = driver(config(tools()), vec![stop(vec![], StopReason::Error)]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(
        outcome(&d),
        Outcome::Failed(Failure::Provider(
            "the provider stopped with an error".into()
        ))
    );
}

#[test]
fn abort_wins_over_a_failure_in_the_reply() {
    let mut cut = text_reply("abc");
    cut.cut = true;
    let mut d = driver(config(tools()), vec![cut]);
    d.hook(Trigger::Model(0), vec![Input::Abort]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Aborted);
    assert!(d.run.entries().iter().any(|entry| matches!(
        entry,
        Entry::Assistant { parts, .. } if parts == &vec![Part::Text("abc".into())]
    )));
}

#[test]
fn a_duplicate_tool_done_is_ignored() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("done")],
    );
    d.hook(
        Trigger::Tools(0),
        vec![Input::ToolDone {
            call_id: "c1".into(),
            result: ToolResult::ok("first"),
        }],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(result_ids(d.run.entries()), vec!["c1"]);
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn grace_over_without_an_abort_is_ignored() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("done")],
    );
    d.hook(Trigger::Tools(0), vec![Input::GraceOver]);
    d.run_all(Input::Prompt("go".into()));
    assert!(d.run.entries().iter().any(|entry| matches!(
        entry,
        Entry::Result { reason: None, result, .. } if result.content == "read ok"
    )));
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn a_late_tool_done_for_a_waiting_call_is_ignored() {
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![call("A", "read"), call("C", "write")]),
            text_reply("done"),
        ],
    );
    d.hook(
        Trigger::Tools(0),
        vec![Input::ToolDone {
            call_id: "C".into(),
            result: ToolResult::ok("too early"),
        }],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(result_ids(d.run.entries()), vec!["A", "C"]);
    assert!(d.run.entries().iter().any(|entry| matches!(
        entry,
        Entry::Result { call_id, result, .. } if call_id == "C" && result.content == "write ok"
    )));
}

#[test]
fn a_cut_reply_with_calls_at_the_turn_limit_ends_in_budget() {
    let mut cfg = config(tools());
    cfg.turn_limit = Some(1);
    let mut d = driver(
        cfg,
        vec![stop(vec![call("c1", "read")], StopReason::Length)],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Budget);
    assert_eq!(model_calls(&d), 1);
    assert_eq!(result_ids(d.run.entries()), vec!["c1"]);
}

#[test]
fn an_exhausted_budget_runs_the_batch_and_sends_nothing_more() {
    let mut d = driver(
        config(tools()),
        vec![reply(vec![call("c1", "read")]), text_reply("unsent")],
    );
    d.hook(Trigger::Model(0), vec![Input::Exhausted]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Budget);
    assert_eq!(model_calls(&d), 1);
    assert_eq!(result_ids(d.run.entries()), vec!["c1"]);
}

#[test]
fn an_answer_after_the_budget_is_exhausted_still_counts() {
    let mut d = driver(config(tools()), vec![text_reply("done")]);
    d.hook(Trigger::Model(0), vec![Input::Exhausted]);
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn a_rejected_call_does_not_split_read_only_calls() {
    let mut d = driver(
        config(tools()),
        vec![
            reply(vec![
                call("A", "read"),
                call("g", "ghost"),
                call("B", "read"),
            ]),
            text_reply("done"),
        ],
    );
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(d.run_tools_calls(), vec![vec!["A", "B"]]);
}

fn log_water() -> june_agent::ToolDef {
    june_agent::ToolDef::new(
        june_llm::ToolSpec {
            name: "log_water".to_owned(),
            description: "Log water.".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {"ml": {"type": "integer", "minimum": 1}},
                "required": ["ml"],
                "additionalProperties": false
            }),
        },
        vec![ToolEffect::Write],
    )
    .expect("the schema compiles")
}

#[test]
fn invalid_arguments_are_rejected_with_the_exact_text_and_corrected() {
    let mut d = Driver::new(
        config(vec![log_water()]),
        Vec::new(),
        vec![
            reply(vec![call_with("a", "log_water", json!({"ml": "250"}))]),
            reply(vec![call_with("b", "log_water", json!({"ml": 250}))]),
            text_reply("done"),
        ],
    );
    d.tool("log_water", ok_tool("log_water"));
    d.run_all(Input::Prompt("go".into()));
    assert_eq!(d.run_tools_calls(), vec![vec!["b"]]);
    let expected = "Invalid arguments for tool \"log_water\". The tool did not run.\n- /ml: expected integer, got string \"250\"\nReceived: {\"ml\":\"250\"}";
    let rejected = d.run.entries().iter().find_map(|entry| match entry {
        Entry::Result {
            call_id,
            result,
            reason,
            ..
        } if call_id == "a" => Some((result.clone(), *reason)),
        _ => None,
    });
    let (result, reason) = rejected.expect("a result for the rejected call");
    assert_eq!(result.content, expected);
    assert!(result.is_error);
    assert_eq!(reason, Some(Reason::Rejected));
    assert!(d.requests[1].messages.iter().any(|message| matches!(
        message,
        Wire::ToolResult { call_id, is_error: true, content, .. }
            if call_id == "a" && content == expected
    )));
    assert_eq!(outcome(&d), Outcome::Answered);
}

#[test]
fn the_hosts_opening_call_is_answered_before_the_first_request() {
    let mut config = config(tools());
    config.turn_limit = Some(1);
    let call = Call {
        id: String::new(),
        name: "read".to_owned(),
        arguments: json!({}),
    };
    let mut run = Run::new(config, Vec::new()).opening(vec![call]);
    let mut out = Vec::new();
    run.step(Input::Prompt("Where is it?".into()), &mut out);
    let Some(Effect::RunTools(calls)) = out.last() else {
        panic!("{out:?}");
    };
    assert_eq!((&calls[0].id[..], &calls[0].name[..]), ("june_1", "read"));
    let written = |entry: &Entry| match entry {
        Entry::Assistant { usage, .. } => *usage == Usage::default(),
        _ => false,
    };
    assert!(run.entries().iter().any(written));

    out.clear();
    let call_id = "june_1".to_owned();
    let result = ToolResult::ok("Under the pot.");
    run.step(Input::ToolDone { call_id, result }, &mut out);
    let Some(Effect::CallModel(request)) = out.last() else {
        panic!("{out:?}");
    };
    assert!(format!("{:?}", request.messages).contains("Under the pot."));
}

#[test]
fn a_reply_the_host_refutes_is_asked_for_once_more_without_it() {
    let said = |text: &str| {
        Input::ModelDone(june_llm::Message {
            parts: vec![Part::Text(text.into())],
            stop: StopReason::Stop,
            usage: Usage::default(),
            failure: None,
        })
    };
    let begin = |turns: u32| {
        let mut config = config(tools());
        config.turn_limit = Some(turns);
        let history = vec![Entry::End(Outcome::Answered)];
        let mut run = Run::new(config, history).refute(Box::new(|own| {
            assert!(matches!(own.first(), Some(Entry::User { .. })));
            let last = format!("{:?}", own.last());
            last.contains("I saved it")
                .then(|| "Nothing was saved.".into())
        }));
        run.step(Input::Prompt("I swam.".into()), &mut Vec::new());
        run
    };
    let mut out = Vec::new();
    let mut run = begin(9);
    run.step(said("I saved it."), &mut out);
    let refuted = Effect::Append(Entry::Refuted {
        text: "Nothing was saved.".into(),
    });
    assert!(out.contains(&refuted));
    let Some(Effect::CallModel(request)) = out.last() else {
        panic!("{out:?}");
    };
    let read = format!("{:?}", request.messages);
    assert!(read.contains("I swam.") && !read.contains("I saved it"));

    // The same again: the person is told, and the run ends.
    out.clear();
    run.step(said("I saved it!"), &mut out);
    assert!(out.contains(&refuted) && run.is_done());

    // A true reply ends the run at once.
    let mut run = begin(9);
    out.clear();
    run.step(said("Well done."), &mut out);
    assert!(!out.contains(&refuted) && run.is_done());

    // No further request is allowed: told, and answered all the same.
    let mut run = begin(1);
    out.clear();
    run.step(said("I saved it."), &mut out);
    assert!(out.contains(&refuted));
    assert!(matches!(out.last(), Some(Effect::Done(end)) if end.outcome == Outcome::Answered));
}
