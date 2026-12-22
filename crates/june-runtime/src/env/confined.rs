//! A child that macOS confines, for a program June did not write. The rules
//! are in Seatbelt's language, which `sandbox-exec` applies before it becomes
//! the program: all is denied, and then what a program needs is named.

use std::fmt::Write;
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::Command;

use super::{Env, EnvError, LocalProcess, Spawn, start};

/// Never looked up in `PATH`, where another could stand before it.
const SANDBOX: &str = "/usr/bin/sandbox-exec";

/// What every child may do. Each line is there because a common program or
/// script runtime does not start or crashes without it, or, without the time
/// zone, quietly works in another.
///
/// macOS's own base profile is not used: a rule with a filter outweighs any
/// without, so what it allows, such as writing to the system log, cannot be
/// taken back. `(deny default)` alone leaves the third line's operations open,
/// by which a program reads the environment of others and the serial number.
const RULES: &str = r#"(version 1)
(deny default)
(deny process-info* iokit-get-properties nvram*)
(allow process-info* (target self))
(allow sysctl-read (sysctl-name-prefix "hw.") (sysctl-name-prefix "kern.os")
    (sysctl-name "kern.hostname" "kern.version"))
(allow file-read* (literal "/") (literal "/dev/null") (subpath "/System/Library") (subpath "/usr/lib")
    (literal "/private/etc/localtime") (subpath "/private/var/db/timezone"))
(allow file-read-metadata (literal "/etc") (literal "/var"))
(allow process-exec file-read* (literal (param "PROGRAM")))
"#;

/// Starts children that read and write only in the folders it names. They
/// reach no network, no service and no other program, and start none, so
/// their pipes are the only way out. They do read macOS's own files, and can
/// learn whether a path they name exists. They start in `/`.
#[derive(Clone, Debug)]
pub struct Confined {
    rules: String,
    folders: Vec<String>,
}

impl Confined {
    /// Children that may read in `read`, and read and write in `write`. The
    /// folders are resolved now, so no child can later turn one into a link
    /// to another place.
    pub fn new(read: &[&Path], write: &[&Path]) -> Result<Confined, Error> {
        let mut confined = Confined {
            rules: RULES.to_owned(),
            folders: Vec::new(),
        };
        let read = read.iter().map(|folder| (folder, "file-read*"));
        let write = write
            .iter()
            .map(|folder| (folder, "file-read* file-write*"));
        for (n, (folder, may)) in read.chain(write).enumerate() {
            confined
                .folders
                .push(format!("FOLDER{n}={}", real(folder)?));
            let _ = writeln!(
                confined.rules,
                "(allow {may} (subpath (param \"FOLDER{n}\")))\n\
                 (allow file-read-metadata (path-ancestors (param \"FOLDER{n}\")))",
            );
        }
        Ok(confined)
    }
}

impl Env for Confined {
    type Process = LocalProcess;

    fn spawn(&mut self, spawn: &Spawn) -> Result<LocalProcess, EnvError> {
        let Some((program, arguments)) = spawn.argv.split_first() else {
            return Err(EnvError::Spawn("the argv is empty".to_owned()));
        };
        let program =
            real(Path::new(program)).map_err(|error| EnvError::Spawn(error.to_string()))?;
        let mut command = Command::new(SANDBOX);
        command.args(["-p", &self.rules, "-D", &format!("PROGRAM={program}")]);
        for folder in &self.folders {
            command.args(["-D", folder]);
        }
        command.arg(program).args(arguments).current_dir("/");
        start(command, spawn)
    }
}

/// The path with every link followed, as Seatbelt sees it.
fn real(path: &Path) -> Result<String, Error> {
    let path: PathBuf = path.canonicalize()?;
    path.into_os_string()
        .into_string()
        .map_err(|_| Error::new(ErrorKind::InvalidInput, "the path is not UTF-8"))
}
