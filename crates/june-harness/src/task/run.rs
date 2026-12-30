use std::collections::{BTreeMap, BTreeSet};

use june_agent::{
    Effect as RunEffect, Entry, Input as RunInput, Outcome as RunOutcome, Reason, Run, ToolResult,
    text,
};
use june_llm::Part;
use serde_json::{Value, json};

use super::{Approval, Checks, Commit, Effect, Open, Outcome, Record, State, Task};

impl Task {
    /// The person's message, then each input binding as JSON inside a tag
    /// of its name. `<` is escaped, so a value cannot close its tag.
    pub(super) fn prompt(&self, inputs: &[String]) -> String {
        let mut sections: Vec<String> = self.request.iter().cloned().collect();
        for name in inputs {
            let value = self.bindings.get(name).unwrap_or(&Value::Null);
            let json = value.to_string().replace('<', "\\u003c");
            sections.push(format!("<{name}>\n{json}\n</{name}>"));
        }
        sections.join("\n\n")
    }

    pub(super) fn start_run(&mut self, prompt: String, out: &mut Vec<Effect>) {
        if prompt.is_empty() {
            return self.finish(Outcome::Open(Open::EmptyPrompt), out);
        }
        self.first_prompt.clone_from(&prompt);
        self.run(prompt, out);
    }

    fn run(&mut self, prompt: String, out: &mut Vec<Effect>) {
        if let Some(open) = self.over(0) {
            return self.finish(Outcome::Open(open), out);
        }
        let mut run = Run::new(self.spec.config.clone(), self.history.clone())
            .opening(std::mem::take(&mut self.opening));
        if let Some(refute) = self.refute.take() {
            run = run.refute(refute);
        }
        if let Some(bare) = self.bare.take() {
            run = run.bare(bare);
        }
        self.state = State::Model(Box::new(run));
        self.drive(RunInput::Prompt(prompt), out);
        for text in std::mem::take(&mut self.steers) {
            self.drive(RunInput::Steer(text), out);
        }
    }

    /// Takes the preview of an open model call as its result, asking the
    /// run to stop after the batch. A preview of any other call is ignored.
    pub(super) fn proposed(
        &mut self,
        result: ToolResult,
        approval: Approval,
        out: &mut Vec<Effect>,
    ) {
        let State::Model(run) = &self.state else {
            return;
        };
        let id = approval.call_id.as_str();
        let entries = &run.entries()[self.history.len()..];
        let dispatched = entries.iter().any(
            |e| matches!(e, Entry::Dispatched { call_ids } if call_ids.iter().any(|c| c == id)),
        );
        let finished = entries
            .iter()
            .any(|e| matches!(e, Entry::Result { call_id, .. } if call_id == id));
        if !dispatched || finished {
            return;
        }
        let call_id = approval.call_id.clone();
        self.pending = Some(approval);
        let result = ToolResult {
            terminate: true,
            ..result
        };
        self.drive(RunInput::ToolDone { call_id, result }, out);
    }

    fn park(&mut self, approval: Approval, answer: String, out: &mut Vec<Effect>) {
        out.push(Effect::Append(Record::Parked(approval.clone())));
        out.push(Effect::Park(approval.clone()));
        self.state = State::Parked { approval, answer };
    }

    pub(super) fn decided(&mut self, approved: bool, out: &mut Vec<Effect>) {
        let State::Parked { approval, answer } = &self.state else {
            return;
        };
        let (approval, answer) = (approval.clone(), answer.clone());
        self.reopened(out);
        let changed = self.changed.take().filter(|_| approved);
        out.extend(changed.map(|proposal| Effect::Append(Record::Changed { proposal })));
        out.push(Effect::Append(Record::Decided { approved }));
        if !approved {
            return self.finish(Outcome::Open(Open::Declined), out);
        }
        out.push(Effect::Commit(approval.clone()));
        self.state = State::Committing {
            approval,
            answer,
            aborting: false,
        };
    }

    /// Names the preview whose task a decision carries on, once.
    fn reopened(&mut self, out: &mut Vec<Effect>) {
        let preview = self.reopened.take();
        out.extend(preview.map(|preview| Effect::Append(Record::Reopened { preview })));
    }

    pub(super) fn committed(&mut self, commit: Commit, out: &mut Vec<Effect>) {
        let State::Committing {
            approval,
            answer,
            aborting,
        } = &self.state
        else {
            return;
        };
        let (approval, answer, aborting) = (approval.clone(), answer.clone(), *aborting);
        self.reopened(out);
        out.push(Effect::Append(Record::Committed(commit.clone())));
        if aborting {
            return self.finish(Outcome::Open(Open::Aborted), out);
        }
        match commit {
            Commit::Done { .. } => self.check(answer, out),
            Commit::Stale { revision } if !self.reinspected => {
                self.reinspected = true;
                let stale = json!({
                    "target": approval.target,
                    "previewed_revision": approval.revision,
                    "current_revision": revision,
                });
                let stale = data("stale", &stale);
                let prompt = format!("{}\n\n{stale}\n\n{STALE}", self.first_prompt);
                self.run(prompt, out);
            }
            Commit::Stale { revision } => self.finish(Outcome::Open(Open::Stale { revision }), out),
            Commit::Refused { code } => self.finish(Outcome::Open(Open::Refused { code }), out),
        }
    }

    /// Feeds the model step's run and passes its effects on.
    pub(super) fn drive(&mut self, input: RunInput, out: &mut Vec<Effect>) {
        let State::Model(run) = &mut self.state else {
            return;
        };
        let mut effects = Vec::new();
        run.step(input, &mut effects);
        for effect in effects {
            out.push(match effect {
                RunEffect::Append(entry) => Effect::Append(Record::Run(entry)),
                RunEffect::CallModel(request) => {
                    self.requested(&request);
                    Effect::CallModel(request)
                }
                RunEffect::Summarise(request) => {
                    self.requested(&request);
                    Effect::Summarise(request)
                }
                RunEffect::CancelModel => Effect::CancelModel,
                RunEffect::RunTools(calls) => Effect::RunTools(calls),
                RunEffect::CancelTools(ids) => Effect::CancelTools(ids),
                RunEffect::Done(end) => return self.ended(end.outcome, out),
            });
        }
    }

    fn ended(&mut self, outcome: RunOutcome, out: &mut Vec<Effect>) {
        let answer = match &self.state {
            State::Model(run) => answer(&run.entries()[self.history.len()..]),
            _ => String::new(),
        };
        let overrun = self.overrun.take();
        let stopped = match outcome {
            RunOutcome::Budget => overrun,
            RunOutcome::Aborted if self.expired => Some(self.aborted()),
            _ => None,
        };
        if let Some(open) = stopped {
            return self.finish(Outcome::Open(open), out);
        }
        match (outcome, self.pending.take()) {
            (RunOutcome::Answered | RunOutcome::Terminated, Some(approval)) => {
                self.park(approval, answer, out)
            }
            (RunOutcome::Answered, None) => self.check(answer, out),
            (outcome, _) => self.finish(Outcome::Open(Open::Run(outcome)), out),
        }
    }

    pub(super) fn check(&mut self, answer: String, out: &mut Vec<Effect>) {
        if self.spec.checks.is_empty() {
            return self.finish(Outcome::Complete, out);
        }
        self.state = State::Checks {
            waiting: self.spec.checks.clone(),
            failed: BTreeSet::new(),
        };
        out.push(Effect::Check(Checks {
            names: self.spec.checks.iter().cloned().collect(),
            answer,
            bindings: self.bindings.clone(),
        }));
    }

    pub(super) fn checked(&mut self, results: BTreeMap<String, bool>, out: &mut Vec<Effect>) {
        let State::Checks { waiting, failed } = &mut self.state else {
            return;
        };
        for (check, passed) in results {
            if !waiting.remove(&check) {
                continue;
            }
            out.push(Effect::Append(Record::Checked {
                check: check.clone(),
                passed,
            }));
            if !passed {
                failed.insert(check);
            }
        }
        if !waiting.is_empty() {
            return;
        }
        let outcome = if failed.is_empty() {
            Outcome::Complete
        } else {
            Outcome::Open(Open::Checks(failed.iter().cloned().collect()))
        };
        self.finish(outcome, out);
    }

    pub(super) fn abort(&mut self, out: &mut Vec<Effect>) {
        match &mut self.state {
            State::Checks { .. } => self.finish(Outcome::Open(Open::Aborted), out),
            State::Steps(batches) => {
                if !batches.aborting {
                    batches.aborting = true;
                    batches.waiting.clear();
                    out.push(Effect::CancelTools(batches.running.clone()));
                }
            }
            State::Model(_) => self.drive(RunInput::Abort, out),
            State::Parked { .. } => self.finish(Outcome::Open(Open::Aborted), out),
            State::Committing { aborting, .. } => *aborting = true,
            State::Idle | State::Done => {}
        }
    }

    /// Closes the data calls still running after an abort. Calls of later
    /// batches were never dispatched, so they need no `NotRun` result.
    pub(super) fn grace_over(&mut self, out: &mut Vec<Effect>) {
        let State::Steps(batches) = &mut self.state else {
            return;
        };
        if !batches.aborting {
            return;
        }
        for call_id in std::mem::take(&mut batches.running) {
            out.push(Effect::Append(Record::Result {
                call_id,
                result: ToolResult::error(text::ABORTED),
                reason: Some(Reason::Aborted),
            }));
        }
        self.finish(Outcome::Open(self.aborted()), out);
    }

    pub(super) fn finish(&mut self, outcome: Outcome, out: &mut Vec<Effect>) {
        self.state = State::Done;
        out.push(Effect::Append(Record::End(outcome.clone())));
        out.push(Effect::Done(outcome));
    }
}

/// Follows the stale facts in a re-inspection prompt.
pub(super) const STALE: &str = "The target changed after your preview, so nothing was applied. \
Inspect it again and preview the change on the current target.";

/// `facts` in a block named `tag`, which no text inside can close.
pub(super) fn data(tag: &str, facts: &Value) -> String {
    let facts = facts.to_string().replace('<', "\\u003c");
    format!("<{tag}>\n{facts}\n</{tag}>")
}

/// The text of the last model reply.
pub(super) fn answer(entries: &[Entry]) -> String {
    let Some(Entry::Assistant { parts, .. }) = entries
        .iter()
        .rev()
        .find(|entry| matches!(entry, Entry::Assistant { .. }))
    else {
        return String::new();
    };
    parts
        .iter()
        .filter_map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}
