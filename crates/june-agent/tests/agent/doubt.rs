//! Replies that the host will not have stand: an untrue one, and a refusal.

use june_agent::{Doubt, Effect, Entry, Input, Outcome, Run, ToolEffect};
use june_llm::{Failure, Part, StopReason, Usage};

use crate::support::{config, def};

fn said(text: &str) -> Input {
    Input::ModelDone(june_llm::Message {
        parts: vec![Part::Text(text.into())],
        stop: StopReason::Stop,
        usage: Usage::default(),
        failure: None,
    })
}

#[test]
fn a_reply_the_host_refutes_is_asked_for_once_more_without_it() {
    let begin = |turns: u32| {
        let mut config = config(vec![def("read", vec![ToolEffect::Read])]);
        config.turn_limit = Some(turns);
        let history = vec![Entry::End(Outcome::Answered)];
        let mut run = Run::new(config, history).refute(Box::new(|own| {
            assert!(matches!(own.first(), Some(Entry::User { .. })));
            let last = format!("{:?}", own.last());
            last.contains("I saved it")
                .then(|| Doubt::Untrue("Nothing was saved.".into()))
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

#[test]
fn a_refusal_is_withdrawn_and_asked_for_once_more_without_tools() {
    let begin = |turns: u32, bare: bool| {
        let mut config = config(vec![def("read", vec![ToolEffect::Read])]);
        config.turn_limit = Some(turns);
        let mut run = Run::new(config, Vec::new()).refute(Box::new(|own| {
            let last = format!("{:?}", own.last());
            last.contains("I have no tool").then_some(Doubt::Refused)
        }));
        if bare {
            run = run.bare("You have no tools here.".into());
        }
        run.step(
            Input::Prompt("How long do I boil an egg?".into()),
            &mut Vec::new(),
        );
        run
    };
    let withdrawn = Effect::Append(Entry::Withdrawn);
    let mut out = Vec::new();
    let mut run = begin(9, true);
    run.step(said("I have no tool for that."), &mut out);
    assert!(out.contains(&withdrawn));
    let Some(Effect::CallModel(request)) = out.last() else {
        panic!("{out:?}");
    };
    let read = format!("{:?}", request.messages);
    assert!(read.contains("boil an egg") && !read.contains("no tool for that"));
    assert!(request.tools.is_empty());
    assert_eq!(request.system.as_deref(), Some("You have no tools here."));

    // What comes then stands, a refusal too.
    out.clear();
    run.step(said("I have no tool for that."), &mut out);
    assert!(!out.contains(&withdrawn) && run.is_done());

    // Said while the model answered: the run goes on with its tools.
    let mut run = begin(9, true);
    out.clear();
    run.step(Input::Steer("And a goose egg?".into()), &mut out);
    run.step(said("I have no tool for that."), &mut out);
    assert!(!out.contains(&withdrawn));
    assert!(matches!(out.last(), Some(Effect::CallModel(request)) if !request.tools.is_empty()));

    // Nothing else to ask with, or no request left: the reply stands.
    for (turns, bare) in [(9, false), (1, true)] {
        let mut run = begin(turns, bare);
        out.clear();
        run.step(said("I have no tool for that."), &mut out);
        assert!(!out.contains(&withdrawn) && run.is_done());
    }
}

#[test]
fn asking_once_more_is_one_time_a_run_and_counts_as_a_turn() {
    let begin = |turns: u32| {
        let mut config = config(vec![def("read", vec![ToolEffect::Read])]);
        config.turn_limit = Some(turns);
        let mut run = Run::new(config, Vec::new())
            .refute(Box::new(|own| {
                let last = format!("{:?}", own.last());
                let untrue = || Doubt::Untrue("Nothing was saved.".into());
                match last.contains("I have no tool") {
                    true => Some(Doubt::Refused),
                    false => last.contains("I saved it").then(untrue),
                }
            }))
            .bare("You have no tools here.".into());
        run.step(Input::Prompt("I swam.".into()), &mut Vec::new());
        run.step(said("I have no tool for that."), &mut Vec::new());
        run
    };
    // It was asked again for a refusal, so not again for an untrue reply.
    let mut run = begin(9);
    run.step(said("I saved it."), &mut Vec::new());
    assert!(run.is_done());

    // The second request was the last one allowed.
    let mut run = begin(2);
    run.step(Input::Steer("And ran.".into()), &mut Vec::new());
    let mut out = Vec::new();
    run.step(said("Well done."), &mut out);
    assert!(matches!(out.last(), Some(Effect::Done(end)) if end.outcome == Outcome::Budget));
}

#[test]
fn an_empty_reply_is_asked_for_once_more_and_a_second_one_fails() {
    let begin = |bare: bool| {
        let config = config(vec![def("read", vec![ToolEffect::Read])]);
        let mut run = Run::new(config, Vec::new()).refute(Box::new(|own| {
            let empty = |part: &Part| matches!(part, Part::Text(text) if text.is_empty());
            let silent = matches!(own.last(), Some(Entry::Assistant { parts, .. })
                if parts.iter().all(empty));
            silent.then_some(Doubt::Silent)
        }));
        if bare {
            run = run.bare("You have no tools here.".into());
        }
        run.step(Input::Prompt("Look again.".into()), &mut Vec::new());
        run
    };
    let withdrawn = Effect::Append(Entry::Withdrawn);
    for bare in [true, false] {
        let mut out = Vec::new();
        let mut run = begin(bare);
        run.step(said(""), &mut out);
        assert!(out.contains(&withdrawn));
        let Some(Effect::CallModel(request)) = out.last() else {
            panic!("{out:?}");
        };
        assert_eq!(request.tools.is_empty(), bare);
        let mut other = begin(bare);
        other.step(said(""), &mut Vec::new());

        run.step(said("Two."), &mut out);
        let Some(Effect::Done(end)) = out.last() else {
            panic!("{out:?}");
        };
        assert_eq!(end.outcome, Outcome::Answered);

        other.step(said(""), &mut out);
        let Some(Effect::Done(end)) = out.last() else {
            panic!("{out:?}");
        };
        assert_eq!(end.outcome, Outcome::Failed(Failure::Empty));
    }
}
