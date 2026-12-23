//! The daemon the desk talks to: the one already running, or one the desk
//! starts and that ends with it.

use std::fs::{File, TryLockError};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

use june_protocol::{Endpoint, VERSION};

/// How long a daemon may take to start or end before the desk gives up on it.
const PATIENCE: Duration = Duration::from_secs(20);
const LOOK_AGAIN: Duration = Duration::from_millis(20);

/// The running daemon's endpoint, if one serves from `config`. The file is
/// believed only while the daemon that wrote it holds its lock: another
/// program may have taken a dead daemon's port.
pub fn find(config: &Path) -> Option<Endpoint> {
    if !is_held(config) {
        return None;
    }
    let text = std::fs::read(config.join(Endpoint::FILE)).ok()?;
    serde_json::from_slice(&text).ok()
}

/// Whether a daemon serves from `config`, or starts or ends there.
fn is_held(config: &Path) -> bool {
    File::open(config.join(Endpoint::LOCK))
        .is_ok_and(|lock| matches!(lock.try_lock_shared(), Err(TryLockError::WouldBlock)))
}

/// Like [`find`], once a daemon that starts or ends has done so.
fn find_settled(config: &Path) -> Option<Endpoint> {
    let began = Instant::now();
    loop {
        let found = find(config);
        if found.is_some() || !is_held(config) || began.elapsed() > PATIENCE {
            return found;
        }
        std::thread::sleep(LOOK_AGAIN);
    }
}

/// The command that makes the program `june` the daemon for `config`.
pub fn serve(june: &Path, config: &Path) -> Command {
    let mut command = Command::new(june);
    command.args(Endpoint::SERVE).arg(config);
    command
}

/// The daemon for the folder `config`.
#[derive(Debug)]
pub struct Daemon {
    config: PathBuf,
    june: Command,
    started: Option<Started>,
}

/// A daemon the desk started. It serves until its standard input closes, so
/// it ends with the desk however the desk ends.
#[derive(Debug)]
struct Started {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Daemon {
    /// `june` starts a daemon for `config` that serves until its standard
    /// input closes; see [`serve`].
    pub fn new(config: PathBuf, june: Command) -> Self {
        Self {
            config,
            june,
            started: None,
        }
    }

    /// The program `june`.
    pub fn program(&self) -> PathBuf {
        PathBuf::from(self.june.get_program())
    }

    /// The folder it serves from.
    pub fn config(&self) -> &Path {
        &self.config
    }

    /// Where the running daemon answers; starts one if none runs.
    pub fn attach(&mut self) -> Result<Endpoint, String> {
        let endpoint = match find_settled(&self.config) {
            Some(endpoint) => endpoint,
            None => match self.start() {
                Ok(()) => find(&self.config)
                    .ok_or("June started, but its address could not be read".to_owned())?,
                // Another client may have started one a moment earlier.
                Err(why) => find_settled(&self.config).ok_or(why)?,
            },
        };
        if endpoint.version == VERSION {
            Ok(endpoint)
        } else {
            Err(format!(
                "the running June speaks protocol {}, this window {VERSION}: update the older one",
                endpoint.version
            ))
        }
    }

    /// Whether the desk started the daemon that runs now.
    pub fn is_ours(&mut self) -> bool {
        self.started
            .as_mut()
            .is_some_and(|started| matches!(started.child.try_wait(), Ok(None)))
    }

    fn start(&mut self) -> Result<(), String> {
        self.stop();
        let mut child = self
            .june
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("could not start June: {error}"))?;
        let stdin = child.stdin.take();
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let stdout = BufReader::new(child.stdout.take().expect("stdout is piped"));
        let ready = stdout
            .lines()
            .map_while(Result::ok)
            .any(|line| line.starts_with(Endpoint::READY));
        self.started = Some(Started { child, stdin });
        if ready {
            // Its notes go where this program's do.
            std::thread::spawn(move || std::io::copy(&mut stderr, &mut std::io::stderr()));
            return Ok(());
        }
        let mut said = String::new();
        let _ = stderr.read_to_string(&mut said);
        self.stop();
        match said.trim() {
            "" => Err("June stopped as it started".to_owned()),
            said => Err(said.to_owned()),
        }
    }

    /// Ends the daemon the desk started, once its work in hand is written.
    pub fn stop(&mut self) {
        if let Some(mut started) = self.started.take() {
            drop(started.stdin.take());
            let _ = started.child.wait();
        }
    }
}
