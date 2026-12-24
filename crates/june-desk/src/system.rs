//! What the window asks of the computer around it: the clipboard it shares
//! with other programs, and the browser that opens a link. The window's
//! toolkit would bring more crates for both, so on macOS the system's own
//! programs do it. Elsewhere copied words stay within the window, and a link
//! does not open.

use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use eframe::egui::{Event, OutputCommand};

/// The most a paste brings, in bytes: June takes no longer message.
const MOST: u64 = 1_000_000;
/// What the toolkit's own clipboard holds until something is copied in the
/// window: while it is empty, the toolkit drops a paste unseen.
const NOTHING_YET: &str = "\u{0}";

/// The system's side of the window.
#[derive(Debug)]
pub struct System {
    /// The pasteboard to share.
    board: &'static str,
    filled: bool,
}

impl System {
    /// Shares the clipboard that every program uses.
    pub fn new() -> Self {
        Self::on("general")
    }

    pub fn on(board: &'static str) -> Self {
        Self {
            board,
            filled: false,
        }
    }

    /// Before a frame: a paste among its `events` brings what the system's
    /// clipboard holds now.
    pub fn before(&self, events: &mut Vec<Event>) {
        events.retain_mut(|event| {
            let Event::Paste(text) = event else {
                return true;
            };
            if let Some(shared) = self.paste() {
                *text = shared;
            }
            !text.is_empty() && text != NOTHING_YET
        });
    }

    /// After a frame: does what its `commands` ask of the system.
    pub fn after(&mut self, commands: &mut Vec<OutputCommand>) {
        for command in commands.iter() {
            let done = match command {
                OutputCommand::CopyText(text) => self.copy(text),
                OutputCommand::OpenUrl(link) => open(&link.url),
                _ => Ok(()),
            };
            if let Err(error) = done {
                eprintln!("june-desk: {error}");
            }
        }
        if !self.filled {
            self.filled = true;
            commands.push(OutputCommand::CopyText(NOTHING_YET.into()));
        }
    }

    /// The words on the clipboard; none where the system shares none.
    fn paste(&self) -> Option<String> {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let mut child = self
            .program("/usr/bin/pbpaste")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        let mut text = Vec::new();
        let read = child.stdout.take()?.take(MOST).read_to_end(&mut text);
        child.wait().ok()?;
        read.ok()?;
        Some(String::from_utf8_lossy(&text).replace("\r\n", "\n"))
    }

    fn copy(&self, text: &str) -> io::Result<()> {
        if !cfg!(target_os = "macos") {
            return Ok(());
        }
        let mut child = self
            .program("/usr/bin/pbcopy")
            .stdin(Stdio::piped())
            .spawn()?;
        let mut words = child.stdin.take().expect("stdin is piped");
        let written = words.write_all(text.as_bytes());
        drop(words);
        child.wait()?;
        written
    }

    /// One of the clipboard's programs, which read the encoding from the
    /// locale.
    fn program(&self, path: &str) -> Command {
        let mut command = Command::new(path);
        command.args(["-pboard", self.board]);
        command.env("LC_ALL", "en_US.UTF-8");
        command
    }
}

impl Default for System {
    fn default() -> Self {
        Self::new()
    }
}

/// Opens `link` in the browser.
fn open(link: &str) -> io::Result<()> {
    if !is_link(link) {
        let why = "only a web address opens outside the window";
        return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
    }
    if cfg!(target_os = "macos") {
        Command::new("/usr/bin/open").arg(link).status()?;
    }
    Ok(())
}

/// Shows `file` in its folder, without opening it.
pub fn reveal(file: &Path) -> io::Result<()> {
    if cfg!(target_os = "macos") {
        let mut open = Command::new("/usr/bin/open");
        open.arg("-R").arg(file).status()?;
    }
    Ok(())
}

/// Whether the system may be asked to open `link`: a web address over HTTPS,
/// never a file, a program or an option.
pub fn is_link(link: &str) -> bool {
    link.strip_prefix("https://")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_graphic()))
}
