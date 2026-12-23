//! Opens the program that runs models on this computer, when the person
//! presses for it and never otherwise. June does not own that program: it goes
//! on after June ends.

use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use tokio::net::TcpStream;

/// How long the program may take until it answers.
const PATIENCE: Duration = Duration::from_secs(30);
const LOOK_AGAIN: Duration = Duration::from_millis(100);

/// One way to start a program.
#[derive(Clone, Debug)]
pub struct Opener {
    /// It can work only where this exists.
    pub needs: PathBuf,
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl Opener {
    pub(crate) fn can(&self) -> bool {
        self.needs.exists()
    }

    fn start(&self) -> std::io::Result<Child> {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        // A stop meant for June in a terminal does not reach it.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        command.spawn()
    }
}

/// The ways to start Ollama, the first that can work first: its app, or its
/// command, which Homebrew installs alone. The app knows nothing of an
/// `OLLAMA_HOST` that June was given, so with one, `moved`, only the command
/// starts it there.
pub(crate) fn ollama(moved: bool) -> Vec<Opener> {
    let app = "/Applications/Ollama.app";
    let mut openers = Vec::new();
    if cfg!(target_os = "macos") && !moved {
        openers.push(Opener {
            needs: app.into(),
            program: "/usr/bin/open".into(),
            // Behind June's window, where the person is.
            args: ["-g", "-a", app].map(str::to_owned).into(),
        });
    }
    // A program started by the window does not know the shell's `PATH`.
    for command in ["/opt/homebrew/bin/ollama", "/usr/local/bin/ollama"] {
        openers.push(Opener {
            needs: command.into(),
            program: command.into(),
            args: vec!["serve".to_owned()],
        });
    }
    openers
}

/// Starts the program of `name` through the first of `openers` that can, and
/// waits until something listens at `address`; one that listens already is left
/// as it is. The error is told to the person.
pub(crate) async fn open(name: &str, openers: &[Opener], address: &str) -> Result<(), String> {
    if listens(address).await {
        return Ok(());
    }
    let Some(opener) = openers.iter().find(|opener| opener.can()) else {
        return Err(format!("I cannot find {name} on this computer."));
    };
    let mut child = opener
        .start()
        .map_err(|error| format!("I could not open {name}: {error}."))?;
    let began = Instant::now();
    let opened = loop {
        if listens(address).await {
            break Ok(());
        }
        let ended = child.try_wait().ok().flatten();
        if ended.is_some_and(|status: ExitStatus| !status.success()) {
            break Err(format!("I could not open {name}: it stopped at once."));
        }
        if began.elapsed() > PATIENCE {
            break Err(format!("I opened {name}, but it does not answer me yet."));
        }
        tokio::time::sleep(LOOK_AGAIN).await;
    };
    // Its end is noticed for as long as June runs. A thread of its own does not
    // hold June's end up.
    std::thread::spawn(move || child.wait());
    opened
}

/// Whether something listens at `address`. Nothing is sent, so this leaves no
/// receipt.
async fn listens(address: &str) -> bool {
    let connected = tokio::time::timeout(Duration::from_secs(1), TcpStream::connect(address));
    matches!(connected.await, Ok(Ok(_)))
}
