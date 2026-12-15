//! One synchronous driver for tests, replays and the daemon's task owner.
//!
//! The driver steps a [`Task`] and commits the records it appends through a
//! [`Journal`]. Consecutive appends form one group, committed with one sync
//! before the next command is released; appends that end a step are
//! committed before `step` returns. So the owner sees a command only after
//! every record before it is durable. Model, tool and check work leaves as
//! [`Command`]s, and its results come back as task inputs.
//!
//! A model request passes the [`Gate`] after its records are durable and
//! before the owner sees it, so every request the owner sends has a receipt.
//! A preview reaches the person only after its `Parked` record is durable,
//! and the host's commit only after the `Decided` record is. The commit is a
//! local host action and needs no receipt.
//!
//! A journal or receipt error poisons the driver: `step` returns the error
//! once and [`Error::Poisoned`] after it. The owner recovers by reopening the
//! journal and closing the task with `task::resume`. The three ways a task
//! can fail stay apart: these errors stop the drive, a host refusal is a tool
//! result, and a provider failure is a `ModelDone` that ends the task open.
//!
//! Time is an input: `now` is the owner's monotonic clock. A cancel of
//! running tools sets a deadline one grace window away, and [`Driver::tick`]
//! at or past it delivers `GraceOver`. A cancelled model call needs no
//! deadline: the owner still delivers its `ModelDone`.

use std::time::Duration;
use std::{fmt, io};

use june_agent::Call;
use june_harness::task::{Approval, Checks, Effect, Input, Outcome, Record, Task};
use june_llm::Request;

use crate::gate::Gate;
use crate::journal::Journal;

/// Work for the owner. Its results come back as task inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    CallModel(Request),
    CancelModel,
    RunTools(Vec<Call>),
    CancelTools(Vec<String>),
    Check(Checks),
    /// Show the preview; the person's decision comes back as `Decided`.
    Park(Approval),
    /// Have the host apply the approved preview at its revision.
    Commit(Approval),
    /// The task ended, and its `End` record is durable.
    Done(Outcome),
}

#[derive(Debug)]
pub enum Error {
    /// A commit failed. No command after it was released.
    Journal(io::Error),
    /// A receipt failed after the records before it were committed. Its
    /// request and every command after it were held back.
    Receipt(io::Error),
    /// An earlier commit or receipt failed; the driver takes no more input.
    Poisoned,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Journal(error) => write!(f, "journal commit failed: {error}"),
            Self::Receipt(error) => write!(f, "nothing was sent: receipt failed: {error}"),
            Self::Poisoned => f.write_str("driver stopped by an earlier failure"),
        }
    }
}

impl std::error::Error for Error {}

pub struct Driver<J, G> {
    task: Task,
    journal: J,
    gate: G,
    grace: Duration,
    deadline: Option<Duration>,
    group: Vec<Record>,
    poisoned: bool,
}

impl<J: Journal, G: Gate> Driver<J, G> {
    pub fn new(task: Task, journal: J, gate: G, grace: Duration) -> Self {
        Self {
            task,
            journal,
            gate,
            grace,
            deadline: None,
            group: Vec::new(),
            poisoned: false,
        }
    }

    /// Feeds one input and pushes the commands it releases onto `out`;
    /// `now` matters only when the input cancels running tools. After an
    /// error the commands already in `out` are still safe to perform: their
    /// records are durable.
    pub fn step(
        &mut self,
        input: Input,
        now: Duration,
        out: &mut Vec<Command>,
    ) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let mut effects = Vec::new();
        self.task.step(input, &mut effects);
        for effect in effects {
            let command = match effect {
                Effect::Append(record) => {
                    self.group.push(record);
                    continue;
                }
                Effect::CallModel(request) => Command::CallModel(request),
                Effect::CancelModel => Command::CancelModel,
                Effect::RunTools(calls) => Command::RunTools(calls),
                Effect::CancelTools(ids) => Command::CancelTools(ids),
                Effect::Check(checks) => Command::Check(checks),
                Effect::Park(approval) => Command::Park(approval),
                Effect::Commit(approval) => Command::Commit(approval),
                Effect::Done(outcome) => Command::Done(outcome),
            };
            self.commit()?;
            match &command {
                Command::CallModel(request) => {
                    if let Err(error) = self.gate.admit(request) {
                        return Err(self.poison(Error::Receipt(error)));
                    }
                }
                Command::CancelTools(_) => self.deadline = Some(now + self.grace),
                Command::Done(_) => self.deadline = None,
                _ => {}
            }
            out.push(command);
        }
        self.commit()
    }

    /// Delivers `GraceOver` once `now` reaches the deadline.
    pub fn tick(&mut self, now: Duration, out: &mut Vec<Command>) -> Result<(), Error> {
        match self.deadline {
            Some(at) if now >= at => {
                self.deadline = None;
                self.step(Input::GraceOver, now, out)
            }
            _ if self.poisoned => Err(Error::Poisoned),
            _ => Ok(()),
        }
    }

    /// When the owner must call [`tick`](Self::tick) next, if ever.
    pub fn deadline(&self) -> Option<Duration> {
        self.deadline
    }

    pub fn journal(&self) -> &J {
        &self.journal
    }

    pub fn gate(&self) -> &G {
        &self.gate
    }

    pub fn is_done(&self) -> bool {
        self.task.is_done()
    }

    fn commit(&mut self) -> Result<(), Error> {
        if self.group.is_empty() {
            return Ok(());
        }
        let result = self.journal.commit(&self.group);
        self.group.clear();
        result.map_err(|error| self.poison(Error::Journal(error)))
    }

    fn poison(&mut self, error: Error) -> Error {
        self.poisoned = true;
        self.deadline = None;
        error
    }
}
