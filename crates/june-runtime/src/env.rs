//! The process port: a child started from an argv with no shell and only the
//! environment it is given, spoken to in bounded lines. [`Confined`] starts
//! one that reaches only the folders it is given, and no network.
//!
//! A child's lines are external data. Its stderr is dropped. Dropping a
//! [`Process`] kills the child and waits for it, so a caller that gives up
//! on a child after a timeout or a bad line just drops it.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, channel, sync_channel};
use std::time::Duration;

#[cfg(target_os = "macos")]
mod confined;
#[cfg(target_os = "macos")]
pub use confined::Confined;

/// How to start a child.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Spawn {
    /// The program, then its arguments; no shell reads them.
    pub argv: Vec<String>,
    /// The whole environment the child sees.
    pub env: Vec<(String, String)>,
    /// The most bytes one line from the child may hold, newline aside.
    pub max_line: usize,
}

/// Why a child gave no line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EnvError {
    /// The program did not start.
    Spawn(String),
    /// The child closed its input or output, or exited.
    Closed,
    /// A line passed `max_line`; nothing more is read from the child.
    Oversized,
    /// No line came in time.
    Timeout,
}

/// Starts children.
pub trait Env {
    type Process: Process;

    fn spawn(&mut self, spawn: &Spawn) -> Result<Self::Process, EnvError>;
}

/// A running child. Dropping it kills the child.
pub trait Process {
    /// Hands over `line`, which holds no newline, to be written to the
    /// child's input. It never waits for the child to read: one that does
    /// not is found by the time [`Process::receive`] allows.
    fn send(&mut self, line: &[u8]) -> Result<(), EnvError>;

    /// The child's next line, without its newline.
    fn receive(&mut self, timeout: Duration) -> Result<Vec<u8>, EnvError>;
}

/// Children of this process that may do all it may.
pub struct Local;

impl Env for Local {
    type Process = LocalProcess;

    fn spawn(&mut self, spawn: &Spawn) -> Result<LocalProcess, EnvError> {
        let Some((program, arguments)) = spawn.argv.split_first() else {
            return Err(EnvError::Spawn("the argv is empty".to_owned()));
        };
        let mut command = Command::new(program);
        command.args(arguments);
        start(command, spawn)
    }
}

/// Starts `command` with the environment and the line bound of `spawn`.
fn start(mut command: Command, spawn: &Spawn) -> Result<LocalProcess, EnvError> {
    let mut child = command
        .env_clear()
        .envs(spawn.env.iter().map(|(name, value)| (name, value)))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| EnvError::Spawn(error.to_string()))?;
    let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(EnvError::Spawn("the pipes did not open".to_owned()));
    };
    let (sent, to_write) = channel();
    std::thread::spawn(move || write_lines(input, &to_write));
    let (lines, received) = sync_channel(1);
    let max_line = spawn.max_line;
    std::thread::spawn(move || read_lines(output, max_line, &lines));
    Ok(LocalProcess {
        child,
        sent,
        received,
    })
}

/// A running child of this process.
pub struct LocalProcess {
    child: Child,
    sent: Sender<Vec<u8>>,
    received: Receiver<Result<Vec<u8>, EnvError>>,
}

impl Process for LocalProcess {
    fn send(&mut self, line: &[u8]) -> Result<(), EnvError> {
        debug_assert!(!line.contains(&b'\n'));
        let line = [line, b"\n"].concat();
        self.sent.send(line).map_err(|_| EnvError::Closed)
    }

    fn receive(&mut self, timeout: Duration) -> Result<Vec<u8>, EnvError> {
        match self.received.recv_timeout(timeout) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => Err(EnvError::Timeout),
            Err(RecvTimeoutError::Disconnected) => Err(EnvError::Closed),
        }
    }
}

impl Drop for LocalProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Writes each line to `input` until the process is dropped or the child
/// closes its end.
fn write_lines(mut input: impl Write, lines: &Receiver<Vec<u8>>) {
    while let Ok(line) = lines.recv() {
        if input.write_all(&line).and_then(|()| input.flush()).is_err() {
            return;
        }
    }
}

/// Sends each line of `output`, holding at most one unread line, until the
/// output ends, a line passes `max_line` or the receiver is gone.
fn read_lines(output: impl Read, max_line: usize, lines: &SyncSender<Result<Vec<u8>, EnvError>>) {
    let mut output = BufReader::new(output);
    let bound = u64::try_from(max_line).map_or(u64::MAX, |max| max.saturating_add(1));
    loop {
        let mut line = Vec::new();
        let read = (&mut output).take(bound).read_until(b'\n', &mut line);
        let next = match read {
            Ok(_) if line.last() == Some(&b'\n') => {
                line.pop();
                Ok(line)
            }
            Ok(_) if line.len() > max_line => Err(EnvError::Oversized),
            Ok(_) | Err(_) => Err(EnvError::Closed),
        };
        let last = next.is_err();
        if lines.send(next).is_err() || last {
            return;
        }
    }
}
