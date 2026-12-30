use super::*;
use june_llm::{Price, Rates};

/// The model asks for read tool `a`, having read `input` and written `output`.
fn asks(input: Option<u64>, output: Option<u64>) -> Input {
    Input::ModelDone(Message {
        parts: vec![Part::ToolCall {
            id: "c1".into(),
            name: "a".into(),
            arguments: json!({"q": "x"}),
            malformed: None,
        }],
        stop: StopReason::ToolUse,
        usage: Usage {
            input_tokens: input,
            output_tokens: output,
            ..Usage::default()
        },
        failure: None,
    })
}

fn requests(effects: &[Effect]) -> usize {
    effects
        .iter()
        .filter(|effect| matches!(effect, Effect::CallModel(_)))
        .count()
}

/// Starts a task on `meter`, answers its first request with `reply`, runs
/// the tool and returns what followed.
fn after_one_call(extra: Value, meter: Meter, reply: Input) -> (Task, Vec<Effect>) {
    let mut task = task_with(extra, json!({"kind": "task"}), meter);
    assert_eq!(requests(&start(&mut task, Some("Find x."))), 1);
    feed(&mut task, reply);
    let out = feed(&mut task, done("c1", json!({})));
    (task, out)
}

#[test]
fn a_request_that_would_exceed_the_tokens_is_not_sent() {
    // The core allows 1000 tokens, and the next prompt holds the last one.
    let cases = [
        (600, 50, Some(Open::Budget(Limit::Tokens))),
        (500, 0, None),
        (500, 1, Some(Open::Budget(Limit::Tokens))),
    ];
    for (input, output, stopped) in cases {
        let (task, out) = after_one_call(json!({}), LOCAL, asks(Some(input), Some(output)));
        assert_eq!(
            requests(&out),
            usize::from(stopped.is_none()),
            "{input} {output}"
        );
        let ended = ended(&out).cloned();
        assert_eq!(ended, stopped.map(Outcome::Open));
        assert_eq!(task.spent().tokens, Some(input + output));
    }
    let (_, out) = after_one_call(json!({}), LOCAL, asks(Some(600), Some(50)));
    let run_end = Effect::Append(Record::Run(Entry::End(RunOutcome::Budget)));
    assert!(out.contains(&run_end), "{out:?}");
}

#[test]
fn a_missing_count_stops_the_next_request_and_a_reported_zero_does_not() {
    let (task, out) = after_one_call(json!({}), LOCAL, asks(Some(10), None));
    assert_eq!(requests(&out), 0);
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Unmetered)));
    assert_eq!(task.spent().tokens, None);

    let (task, out) = after_one_call(json!({}), LOCAL, asks(Some(0), Some(0)));
    assert_eq!(requests(&out), 1);
    assert_eq!(task.spent().tokens, Some(0));
}

#[test]
fn a_priced_route_is_held_to_the_money_budget() {
    let priced = Meter {
        protocol: Protocol::OpenAiCompatible,
        price: Pricing::Priced(Rates::flat(Price {
            input: 1_000_000,
            output: 5_000_000,
            cache_read: 100_000,
            cache_write: 0,
        })),
    };
    // The core fixture allows no money, so nothing is sent at all.
    let mut task = task_with(json!({}), json!({"kind": "task"}), priced);
    let out = start(&mut task, Some("Find x."));
    assert_eq!(requests(&out), 0);
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Budget(Limit::Money)))
    );
    assert!(task.charges().is_empty());

    // 100 in and 10 out cost 150; the next 100-token prompt costs at
    // least 10, at the cache-read price.
    let budget = |usd_micros: u64| json!({"budget": {"turns": 4, "tokens": 1000, "usd_micros": usd_micros, "wall_s": 60}});
    let reply = || asks(Some(100), Some(10));
    let (task, out) = after_one_call(budget(160), priced, reply());
    assert_eq!(requests(&out), 1);
    assert_eq!(task.spent().usd_micros, Some(150));
    let (_, out) = after_one_call(budget(159), priced, reply());
    assert_eq!(
        ended(&out),
        Some(&Outcome::Open(Open::Budget(Limit::Money)))
    );
}

/// A remote model without a known price cannot be held to a money limit,
/// however large, so the task sends nothing.
#[test]
fn a_route_without_a_known_price_sends_nothing() {
    let unknown = Meter {
        protocol: Protocol::Anthropic,
        price: Pricing::Unknown,
    };
    let roomy =
        json!({"budget": {"turns": 4, "tokens": 1000, "usd_micros": 1_000_000, "wall_s": 60}});
    let mut task = task_with(roomy, json!({"kind": "task"}), unknown);
    let out = start(&mut task, Some("Find x."));
    assert_eq!(requests(&out), 0);
    assert_eq!(ended(&out), Some(&Outcome::Open(Open::Unmetered)));
}

#[test]
fn each_request_records_whether_it_extends_the_last_one() {
    let (mut task, out) = after_one_call(json!({}), LOCAL, asks(Some(100), Some(10)));
    assert_eq!(requests(&out), 1);
    feed(&mut task, reply("Found x.", StopReason::Stop));
    let extends: Vec<bool> = task.charges().iter().map(|c| c.extends_prefix).collect();
    assert_eq!(extends, [false, true]);
    let spent = task.spent();
    assert_eq!((spent.calls, spent.tokens), (2, Some(125)));
}

#[test]
fn the_wall_time_cuts_the_model_step_where_an_abort_keeps_its_name() {
    let wall = Outcome::Open(Open::Budget(Limit::Wall));
    let aborted = Outcome::Open(Open::Run(RunOutcome::Aborted));
    for (input, outcome) in [(Input::Expired, wall), (Input::Abort, aborted)] {
        let mut task = new_task(json!({"kind": "task"}));
        start(&mut task, Some("Find x."));
        assert_eq!(feed(&mut task, input), [Effect::CancelModel]);
        let out = feed(&mut task, asks(Some(10), Some(5)));
        assert!(
            !out.iter()
                .any(|e| matches!(e, Effect::RunTools(_) | Effect::CallModel(_)))
        );
        assert_eq!(ended(&out), Some(&outcome));
    }
}

#[test]
fn a_summary_is_charged_like_every_request() {
    let extra =
        json!({"budget": {"turns": 9, "tokens": 9_000_000, "usd_micros": 1_000_000, "wall_s": 60}});
    let mut task = task_with(extra, json!({"kind": "task"}), LOCAL);
    let mut out = start(&mut task, Some("Find x."));
    let mut replies = 0;
    while requests(&out) == 1 {
        assert!(replies < 8, "no summary came");
        let id = format!("c{replies}");
        let call = Part::ToolCall {
            id: id.clone(),
            name: "a".into(),
            arguments: json!({"q": "x"}),
            malformed: None,
        };
        let words = Part::Text("a word and ".repeat(4_000));
        feed(
            &mut task,
            Input::ModelDone(Message {
                parts: vec![words, call],
                stop: StopReason::ToolUse,
                usage: used(),
                failure: None,
            }),
        );
        replies += 1;
        out = feed(&mut task, done(&id, json!({})));
    }
    assert!(
        matches!(out.last(), Some(Effect::Summarise(_))),
        "{:?}",
        ended(&out)
    );
    let before = task.spent().tokens.unwrap();
    assert_eq!(before, 15 * replies);
    let out = feed(&mut task, reply("Looked for x.", StopReason::Stop));
    assert_eq!(task.spent().tokens, Some(before + 15));
    assert_eq!(requests(&out), 1, "and the task goes on");
}
