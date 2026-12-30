//! The person's decision on a held preview.
//!
//! A decision sends nothing off the device: no model is asked, so no receipt
//! is due. The decision is durable before the host applies the change, and
//! the host's answer before the task goes on to its checks. When June stops
//! between the two, only the host knows whether the change was applied, so
//! June asks it before anything else and never applies a change blindly.

use std::io;

use june_harness::node::RunSpec;
use june_harness::task::{Commit, Held, Input, Open, Outcome, Record, Task, held};
use june_llm::{Message, Request};
use june_runtime::{Found, Gate, Journal, Tools};

use super::{Conversation, Ports, SendGate, Stopped};
use crate::added::UNCLEAR;
use crate::catalog::Catalog;

/// What the person's word comes to, given what the host knows.
#[derive(Debug, PartialEq)]
pub enum Word {
    /// Apply the change.
    Apply,
    /// Leave the target alone.
    Decline,
    /// The host had answered before June stopped: record that.
    Answered(Commit),
    /// The host cannot tell whether it applied the change.
    Unknown,
}

impl Conversation {
    /// The preview that waits for the person as record `preview`.
    pub fn held(&self, preview: u64) -> Option<Held> {
        let mut waiting = held(&self.records).into_iter();
        waiting.find(|held| held.record == preview)
    }

    /// Weighs the person's word on `held`.
    pub fn weigh(&self, held: &Held, approved: bool, catalog: &Catalog) -> Word {
        if held.unsettled {
            match catalog.find(&held.tool, &self.request(held)) {
                Found::Answered(commit) => return Word::Answered(commit),
                Found::Unknown => return Word::Unknown,
                Found::Never => {}
            }
        }
        if approved { Word::Apply } else { Word::Decline }
    }

    /// The name of one preview's commit, the same after any restart.
    fn request(&self, held: &Held) -> String {
        format!("{}:{}", self.id, held.record)
    }

    /// Ends the task of `held` with its preview declined.
    pub fn decline(&mut self, held: &Held) -> io::Result<Outcome> {
        let outcome = Outcome::Open(Open::Declined);
        let records = [
            Record::Reopened {
                preview: held.record,
            },
            Record::Decided { approved: false },
            Record::End(outcome.clone()),
        ];
        self.disk.commit(&records)?;
        self.records.extend(records);
        Ok(outcome)
    }

    /// Carries the task of `held`, compiled again as `spec`, to its end:
    /// `catalog`'s writer applies the change, unless `answered` already
    /// holds its answer, and the task's checks run. A change of which nobody
    /// can say whether it was applied stays unsettled. With `changed` the
    /// person has put this proposal in the place of the preview's.
    pub fn release(
        &mut self,
        held: &Held,
        spec: RunSpec,
        answered: Option<Commit>,
        changed: Option<String>,
        catalog: &Catalog,
    ) -> io::Result<Outcome> {
        let mut task =
            Task::reopen(spec, &self.records, held, answered.is_some()).ok_or_else(|| {
                io::Error::other("the task that made this change is not in the journal")
            })?;
        if let Some(changed) = changed {
            task = task.change(changed);
        }
        let request = self.request(held);
        let ports = Ports {
            model: &mut |_: &Request, _| -> Message { unreachable!("the gate is shut") },
            gate: &mut Shut,
            tools: &mut Tools::new(),
            check: &mut |checks| catalog.run(checks),
            interrupted: &|| false,
        };
        let first = answered.map_or(Input::Decided(true), Input::Committed);
        let mut unclear = false;
        let mut commit = |approval: &_| match catalog.commit(&held.tool, &request, approval) {
            // The journal then ends as after a crash in the middle of it.
            Commit::Refused { code } if code == UNCLEAR => {
                unclear = true;
                Err(io::Error::other(
                    "nobody can say what became of this change",
                ))
            }
            commit => Ok(commit),
        };
        match self.drive(task, first, ports, &mut commit) {
            Err(_) if unclear => Ok(Outcome::Open(Open::Unsettled(held.approval.clone()))),
            Err(error) => Err(error),
            Ok(Stopped::Done(outcome)) => Ok(outcome),
            Ok(Stopped::Parked(_)) => Err(io::Error::other("a decision made a new preview")),
        }
    }
}

/// The gate of a decision, which sends nothing.
struct Shut;

impl Gate for Shut {
    fn admit(&mut self, _: &Request) -> io::Result<()> {
        Err(io::Error::other("a decision sends nothing"))
    }
}

impl SendGate for Shut {
    fn last(&self) -> Option<&str> {
        None
    }
}
