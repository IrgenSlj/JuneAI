//! A program that is ended as soon as the person stops the task it works for,
//! and what it asks June for meanwhile.

use std::sync::Arc;
use std::time::{Duration, Instant};

use june_runtime::env::{Env, EnvError, Process, Spawn};
use tokio::sync::watch;

use super::way::Errand;

/// Turned on once the person stops the task.
pub(crate) type Stop = watch::Receiver<bool>;

/// How often June looks whether the person stopped the task.
const LOOKS: Duration = Duration::from_millis(100);

/// Starts programs with `env`, and hears none of them once `stop` is on.
pub(super) struct Halting<E> {
    pub env: E,
    pub stop: Stop,
    /// Its way to the internet; none where it has none.
    pub errand: Option<Arc<Errand>>,
}

impl<E: Env> Env for Halting<E> {
    type Process = Halted<E::Process>;

    fn spawn(&mut self, spawn: &Spawn) -> Result<Self::Process, EnvError> {
        if *self.stop.borrow() {
            return Err(EnvError::Closed);
        }
        let process = self.env.spawn(spawn)?;
        let stop = self.stop.clone();
        let errand = self.errand.clone();
        Ok(Halted {
            process,
            stop,
            errand,
        })
    }
}

pub(super) struct Halted<P> {
    process: P,
    stop: Stop,
    errand: Option<Arc<Errand>>,
}

impl<P: Process> Process for Halted<P> {
    fn send(&mut self, line: &[u8]) -> Result<(), EnvError> {
        self.process.send(line)
    }

    fn receive(&mut self, timeout: Duration) -> Result<Vec<u8>, EnvError> {
        let mut until = Instant::now() + timeout;
        loop {
            // Whoever hears this drops the process, which ends the program.
            if *self.stop.borrow() {
                return Err(EnvError::Closed);
            }
            let left = until.saturating_duration_since(Instant::now());
            match self.process.receive(left.min(LOOKS)) {
                Err(EnvError::Timeout) if left > LOOKS => {}
                Ok(line) => {
                    let asked = Instant::now();
                    let errand = self.errand.as_ref();
                    let Some(answer) = errand.and_then(|errand| errand.hear(&line)) else {
                        return Ok(line);
                    };
                    self.process.send(answer.as_bytes())?;
                    // What June takes to fetch is no time of the program's.
                    until += asked.elapsed();
                }
                failed => return failed,
            }
        }
    }
}
