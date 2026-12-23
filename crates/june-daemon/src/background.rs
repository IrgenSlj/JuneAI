//! `june background on|off`: launchd starts June when the person logs in and
//! starts it again if it fails, so its routines run with no window open. A
//! stop that is no failure stays a stop until the next login.
//!
//! launchd reads a property list in the person's own `LaunchAgents` folder.
//! The program it starts waits for its turn (`--when-free`): a window may
//! have started a daemon already, which ends with that window.

use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long June has to write how its tasks ended before launchd kills it.
const STOPPING: Duration = Duration::from_secs(20);
/// How often launchd may start June. Counted from the last start, so a June
/// that fails after an hour is back at once, and one that cannot start costs
/// one try a minute.
const BETWEEN_STARTS: Duration = Duration::from_secs(60);
const LOOK_AGAIN: Duration = Duration::from_millis(50);

/// June as launchd runs it for one person.
#[derive(Debug)]
pub struct Agent {
    label: String,
    /// The person's login session, as `launchctl` names it.
    session: String,
    list: PathBuf,
    log: PathBuf,
    launchctl: PathBuf,
}

impl Agent {
    /// The label the installed June goes by.
    pub const LABEL: &'static str = "ai.june.app.daemon";

    /// The agent `label` of the person whose home folder is `home`, managed
    /// with the program `launchctl`.
    pub fn new(home: &Path, label: &str, launchctl: &Path) -> io::Result<Self> {
        let library = home.join("Library");
        Ok(Self {
            label: label.to_owned(),
            session: format!("gui/{}", std::fs::metadata(home)?.uid()),
            list: library.join(format!("LaunchAgents/{label}.plist")),
            log: library.join(format!("Logs/{label}.log")),
            launchctl: launchctl.to_owned(),
        })
    }

    /// Where June's notes go while launchd runs it.
    pub fn log(&self) -> &Path {
        &self.log
    }

    /// Whether launchd keeps June running. One whose program was moved or
    /// thrown away it knows still, and cannot start.
    pub fn is_on(&self) -> Result<bool, String> {
        let list = std::fs::read_to_string(&self.list).unwrap_or_default();
        let gone = program(&list).is_some_and(|june| !Path::new(&june).exists());
        Ok(!gone && self.is_known()?)
    }

    fn is_known(&self) -> Result<bool, String> {
        self.launchctl(&["print", &self.service()])
            .map(|said| said.is_ok())
    }

    /// Has launchd run the program `june` from now on, for the folder
    /// `config` where one is given. A June it runs already is replaced.
    pub fn on(&self, june: &Path, config: Option<&Path>) -> Result<(), String> {
        let list = self.property_list(june, config)?;
        let write = || {
            for file in [&self.list, &self.log] {
                std::fs::create_dir_all(file.parent().expect("in a folder"))?;
            }
            std::fs::write(&self.list, list)
        };
        write().map_err(|error| format!("could not write {}: {error}", self.list.display()))?;
        self.unload()?;
        let list = text(&self.list)?;
        self.launchctl(&["bootstrap", &self.session, list])?
            .map_err(|why| {
                // Left there, it would start June at the next login after all.
                let _ = std::fs::remove_file(&self.list);
                format!("launchd did not take June on: {why}")
            })
    }

    /// Has launchd stop June and forget it.
    pub fn off(&self) -> Result<(), String> {
        self.unload()?;
        match std::fs::remove_file(&self.list) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                Err(format!("could not remove {}: {error}", self.list.display()))
            }
            _ => Ok(()),
        }
    }

    /// Returns once launchd no longer knows June, which is after June ended.
    fn unload(&self) -> Result<(), String> {
        if !self.is_known()? {
            return Ok(());
        }
        // It may answer before June has ended, and calls that a failure.
        let said = self.launchctl(&["bootout", &self.service()])?;
        let began = Instant::now();
        while self.is_known()? {
            if began.elapsed() > STOPPING + Duration::from_secs(5) {
                let why = said.err().unwrap_or("it still runs".to_owned());
                return Err(format!("launchd did not stop June: {why}"));
            }
            std::thread::sleep(LOOK_AGAIN);
        }
        Ok(())
    }

    fn service(&self) -> String {
        format!("{}/{}", self.session, self.label)
    }

    /// Runs `launchctl`; the inner error is its own words.
    fn launchctl(&self, args: &[&str]) -> Result<Result<(), String>, String> {
        let ran = Command::new(&self.launchctl)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .map_err(|error| format!("could not run launchctl: {error}"))?;
        if ran.status.success() {
            return Ok(Ok(()));
        }
        let said = String::from_utf8_lossy(&ran.stderr);
        Ok(Err(said.lines().next().unwrap_or_default().to_owned()))
    }

    /// What launchd reads; see launchd.plist(5). Standard output is not kept:
    /// it says the address with its token.
    fn property_list(&self, june: &Path, config: Option<&Path>) -> Result<String, String> {
        let mut program = vec![text(june)?, "serve", "--when-free"];
        if let Some(config) = config {
            program.extend(["--config-dir", text(config)?]);
        }
        let program: String = program
            .iter()
            .map(|argument| format!("\t\t<string>{}</string>\n", escaped(argument)))
            .collect();
        let (label, log) = (escaped(&self.label), escaped(text(&self.log)?));
        let (stopping, between) = (STOPPING.as_secs(), BETWEEN_STARTS.as_secs());
        Ok(format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{label}</string>
	<key>ProgramArguments</key>
	<array>
{program}	</array>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>{between}</integer>
	<key>ExitTimeOut</key>
	<integer>{stopping}</integer>
	<key>StandardErrorPath</key>
	<string>{log}</string>
</dict>
</plist>
"#
        ))
    }
}

fn text(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("launchd cannot be given the path {}", path.display()))
}

/// The program that the property list `list` names, the first of its
/// arguments.
fn program(list: &str) -> Option<String> {
    let (_, arguments) = list.split_once("<array>")?;
    let (_, june) = arguments.split_once("<string>")?;
    let (june, _) = june.split_once("</string>")?;
    let plain = june.replace("&lt;", "<").replace("&gt;", ">");
    Some(plain.replace("&amp;", "&"))
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
