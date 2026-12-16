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
//! deadline: the owner still delivers its `ModelDone`. The node's wall time
//! runs from `Start`, and `tick` at or past its end delivers `Expired`.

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
    /// A model request for June's own summary: its text is not for clients.
    Summarise(Request),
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
    grace_at: Option<Duration>,
    wall_at: Option<Duration>,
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
            grace_at: None,
            wall_at: None,
            group: Vec::new(),
            poisoned: false,
        }
    }

    /// Feeds one input and pushes the commands it releases onto `out`;
    /// `now` matters when the input starts the task or cancels running
    /// tools. After an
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
        if matches!(input, Input::Start { .. }) && self.wall_at.is_none() && !self.task.is_done() {
            let wall = Duration::from_secs(self.task.wall_s().into());
            self.wall_at = Some(now + wall);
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
                Effect::Summarise(request) => Command::Summarise(request),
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
                Command::CallModel(request) | Command::Summarise(request) => {
                    if let Err(error) = self.gate.admit(request) {
                        return Err(self.poison(Error::Receipt(error)));
                    }
                }
                Command::CancelTools(_) => self.grace_at = Some(now + self.grace),
                Command::Done(_) => (self.grace_at, self.wall_at) = (None, None),
                _ => {}
            }
            out.push(command);
        }
        self.commit()
    }

    /// Delivers `GraceOver`, then `Expired`, for each deadline `now` has
    /// reached.
    pub fn tick(&mut self, now: Duration, out: &mut Vec<Command>) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        if self.grace_at.is_some_and(|at| now >= at) {
            self.grace_at = None;
            self.step(Input::GraceOver, now, out)?;
        }
        if self.wall_at.is_some_and(|at| now >= at) {
            self.wall_at = None;
            self.step(Input::Expired, now, out)?;
        }
        Ok(())
    }

    /// When the owner must call [`tick`](Self::tick) next, if ever.
    pub fn deadline(&self) -> Option<Duration> {
        self.grace_at.into_iter().chain(self.wall_at).min()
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
        (self.grace_at, self.wall_at) = (None, None);
        error
    }
}
