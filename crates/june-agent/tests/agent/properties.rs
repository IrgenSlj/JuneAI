use crate::support;

use std::cell::RefCell;
use std::rc::Rc;

use june_agent::{
    Config, Effect, Entry, Input, Outcome, ToolEffect, ToolResult, build_request, resume,
};
use june_llm::{Input as Wire, Part, Request, Script, StopReason, Usage};
use serde_json::json;
use support::{Driver, ToolFn, def};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

fn random_part(rng: &mut SplitMix64) -> Part {
    if rng.chance(30) {
        return Part::Text("some text".to_owned());
    }
    let name = ["read", "write", "plain", "ghost"][rng.below(4) as usize];
    let id = match rng.below(6) {
        0 => "dup".to_owned(),
        1 => "call_0".to_owned(),
        2 => "bad.id".to_owned(),
        3 => String::new(),
        _ => format!("id{}", rng.below(1000)),
    };
    let (arguments, malformed) = match rng.below(8) {
        0 => (json!({}), Some("{\"x\":".to_owned())),
        1 => (json!([1, 2]), None),
        _ => (json!({"n": rng.below(10)}), None),
    };
    Part::ToolCall {
        id,
        name: name.to_owned(),
        arguments,
        malformed,
    }
}

fn random_script(rng: &mut SplitMix64) -> Script {
    let count = rng.below(4);
    let parts = (0..count).map(|_| random_part(rng)).collect();
    let stop = match rng.below(10) {
        0 => StopReason::Length,
        1 => StopReason::Refusal,
        2 => StopReason::Error,
        5 => StopReason::Aborted,
        3 | 4 => StopReason::ToolUse,
        _ => StopReason::Stop,
    };
    Script {
        parts,
        stop,
        usage: Usage::default(),
        cut: rng.chance(3),
    }
}

fn call_ids(entries: &[Entry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|entry| match entry {
            Entry::Assistant { parts, .. } => Some(parts),
            _ => None,
        })
        .flatten()
        .filter_map(|part| match part {
            Part::ToolCall { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect()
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

fn check_results(entries: &[Entry], context: &str) {
    let calls = call_ids(entries);
    let results = result_ids(entries);
    for id in &calls {
        let n = results.iter().filter(|r| *r == id).count();
        assert_eq!(n, 1, "{context}: call {id} has {n} results");
    }
    for id in &results {
        assert!(calls.contains(id), "{context}: result {id} has no call");
    }
}

fn check_unique(entries: &[Entry], context: &str) {
    let mut ids = call_ids(entries);
    let total = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), total, "{context}: call ids repeat");
}

fn check_valid(request: &Request, context: &str) {
    let messages = &request.messages;
    let mut index = 0;
    while index < messages.len() {
        match &messages[index] {
            Wire::Assistant(parts) => {
                index += 1;
                for part in parts {
                    let Part::ToolCall { id, .. } = part else {
                        continue;
                    };
                    match messages.get(index) {
                        Some(Wire::ToolResult { call_id, .. }) if call_id == id => index += 1,
                        other => {
                            panic!("{context}: call {id} not followed by its result: {other:?}")
                        }
                    }
                }
                assert!(
                    !matches!(messages.get(index), Some(Wire::ToolResult { .. })),
                    "{context}: extra result"
                );
            }
            Wire::ToolResult { call_id, .. } => panic!("{context}: result {call_id} without call"),
            Wire::User(_) => index += 1,
        }
    }
    assert!(
        matches!(
            messages.last(),
            Some(Wire::User(_)) | Some(Wire::ToolResult { .. })
        ),
        "{context}: bad last message"
    );
}

fn tool_fn(rng: &Rc<RefCell<SplitMix64>>) -> ToolFn {
    let rng = Rc::clone(rng);
    Box::new(move |_| {
        let mut rng = rng.borrow_mut();
        if rng.chance(4) {
            return None;
        }
        Some(ToolResult {
            terminate: rng.chance(30),
            is_error: rng.chance(10),
            ..ToolResult::ok("synthetic result")
        })
    })
}

fn config(rng: &mut SplitMix64) -> Config {
    Config {
        model: "faux".to_owned(),
        system: None,
        tools: vec![
            def("read", vec![ToolEffect::Read]),
            def("write", vec![ToolEffect::Write, ToolEffect::Read]),
            def("plain", vec![]),
        ],
        max_tokens: None,
        disable_thinking: false,
        turn_limit: if rng.chance(40) {
            Some(1 + rng.below(3) as u32)
        } else {
            None
        },
        context: None,
        earlier: None,
    }
}

fn drive(
    rng: &Rc<RefCell<SplitMix64>>,
    config: Config,
    history: Vec<Entry>,
    context: &str,
) -> (Driver, Vec<(u64, String)>) {
    let mut delivered: Vec<(u64, String)> = Vec::new();
    let mut counter = 0;
    let replies: Vec<Script> = {
        let mut r = rng.borrow_mut();
        (0..5).map(|_| random_script(&mut r)).collect()
    };
    let mut d = Driver::new(config, history, replies);
    for name in ["read", "write", "plain"] {
        d.tool(name, tool_fn(rng));
    }
    let first = {
        let mut r = rng.borrow_mut();
        match r.below(3) {
            0 => Input::Prompt("synthetic prompt".into()),
            1 => Input::FollowUp("synthetic follow-up".into()),
            _ => Input::Steer("synthetic steer".into()),
        }
    };
    d.send(first);
    let mut stalls = 0;
    let mut steps = 0;
    while !d.run.is_done() {
        steps += 1;
        assert!(steps < 500, "{context}: the run does not end");
        let inject = rng.borrow_mut().chance(15);
        if inject {
            let mut r = rng.borrow_mut();
            counter += 1;
            let input = match r.below(6) {
                0 => Input::Steer(format!("steer {counter}")),
                1 => Input::FollowUp(format!("follow-up {counter}")),
                2 => Input::Abort,
                3 => Input::GraceOver,
                4 => Input::Prompt(format!("prompt {counter}")),
                _ => Input::ToolDone {
                    call_id: "unknown".into(),
                    result: ToolResult::ok("late"),
                },
            };
            let at = r.below(d.inbox.len() as u64 + 1) as usize;
            d.inbox.insert(at, input);
        }
        if d.inbox.is_empty() {
            stalls += 1;
            d.inbox.push_back(if stalls == 1 {
                Input::Abort
            } else {
                Input::GraceOver
            });
        }
        let at = rng.borrow_mut().below(d.inbox.len() as u64) as usize;
        let input = d.inbox.remove(at).expect("an input");
        match &input {
            Input::Steer(text) => delivered.push((0, text.clone())),
            Input::FollowUp(text) => delivered.push((1, text.clone())),
            Input::Prompt(text) => delivered.push((1, text.clone())),
            _ => {}
        }
        d.send(input);
    }
    (d, delivered)
}

fn check_run(d: &Driver, delivered: &[(u64, String)], history_len: usize, context: &str) {
    let entries = d.run.entries();
    let fresh = &entries[history_len..];
    let ends = fresh
        .iter()
        .filter(|entry| matches!(entry, Entry::End(_)))
        .count();
    assert_eq!(ends, 1, "{context}: ends");
    assert!(
        matches!(fresh.last(), Some(Entry::End(_))),
        "{context}: end last"
    );
    assert_eq!(d.done_count(), 1, "{context}: done count");
    let end = d.end.as_ref().expect("done");
    assert_eq!(fresh.last(), Some(&Entry::End(end.outcome.clone())));
    check_results(entries, context);
    check_unique(entries, context);
    for (kind, text) in delivered {
        let in_users = fresh
            .iter()
            .filter(|entry| {
                matches!(entry, Entry::User { text: t, origin }
                    if t == text && *kind == 0 && *origin == june_agent::Origin::Steer)
            })
            .count();
        let in_pending = end
            .pending
            .iter()
            .filter(|pending| match pending {
                june_agent::Pending::Steer(t) => *kind == 0 && t == text,
                june_agent::Pending::FollowUp(t) => *kind == 1 && t == text,
            })
            .count();
        assert_eq!(
            in_users + in_pending,
            1,
            "{context}: {text} was lost or doubled"
        );
    }
    for request in &d.requests {
        check_valid(request, context);
    }
    for effect in &d.effects {
        if let Effect::RunTools(calls) = effect {
            assert!(!calls.is_empty(), "{context}: empty group");
        }
    }
    for k in 0..=fresh.len() {
        let mut prefix: Vec<Entry> = entries[..history_len + k].to_vec();
        let closing = resume(&prefix);
        let open_start = prefix
            .iter()
            .rposition(|entry| matches!(entry, Entry::End(_)))
            .map_or(0, |index| index + 1);
        let open = &prefix[open_start..];
        let dispatched: Vec<&String> = open
            .iter()
            .filter_map(|entry| match entry {
                Entry::Dispatched { call_ids } => Some(call_ids),
                _ => None,
            })
            .flatten()
            .collect();
        let unanswered: Vec<String> = call_ids(open)
            .into_iter()
            .filter(|id| !result_ids(open).contains(id))
            .collect();
        let mut closed_ids = Vec::new();
        for entry in &closing {
            if let Entry::Result {
                call_id, reason, ..
            } = entry
            {
                let want = if dispatched.contains(&call_id) {
                    june_agent::Reason::Interrupted
                } else {
                    june_agent::Reason::NotRun
                };
                assert_eq!(*reason, Some(want), "{context}: resume reason");
                closed_ids.push(call_id.clone());
            }
        }
        assert_eq!(
            closed_ids, unanswered,
            "{context}: resume covers the open calls"
        );
        prefix.extend(closing);
        assert!(
            prefix.is_empty() || matches!(prefix.last(), Some(Entry::End(_))),
            "{context}: resume closes at {k}"
        );
        check_results(&prefix, context);
        let cfg = Config {
            model: "faux".to_owned(),
            system: None,
            tools: Vec::new(),
            max_tokens: None,
            disable_thinking: false,
            turn_limit: None,
            context: None,
            earlier: None,
        };
        prefix.push(Entry::User {
            text: "next".into(),
            origin: june_agent::Origin::Prompt,
        });
        check_valid(&build_request(&cfg, &prefix), context);
    }
}

#[test]
fn random_runs_keep_the_rules() {
    let mut seed = SplitMix64(0x5EED_0001);
    let mut runs = 0;
    let mut outcomes: Vec<Outcome> = Vec::new();
    for conversation in 0..150 {
        let rng = Rc::new(RefCell::new(SplitMix64(seed.next())));
        let cfg = config(&mut rng.borrow_mut());
        let mut history: Vec<Entry> = Vec::new();
        for round in 0..4 {
            let context = format!("conversation {conversation} run {round}");
            let history_len = history.len();
            let (d, delivered) = drive(&rng, cfg.clone(), history, &context);
            check_run(&d, &delivered, history_len, &context);
            outcomes.push(d.end.as_ref().expect("done").outcome.clone());
            history = d.run.entries().to_vec();
            runs += 1;
        }
    }
    assert!(runs >= 500);
    for wanted in [
        Outcome::Answered,
        Outcome::Aborted,
        Outcome::Budget,
        Outcome::Terminated,
        Outcome::Refused,
    ] {
        assert!(outcomes.contains(&wanted), "never saw {wanted:?}");
    }
}
