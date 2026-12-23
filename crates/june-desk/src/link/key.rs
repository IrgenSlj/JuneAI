//! A provider's key, kept and removed by the program `june`. It is the one
//! door to the key store, for the window as for the terminal.

use std::ffi::OsStr;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Has `june` keep `key` for `route`. Returns what it says of it.
pub fn keep(june: &Path, route: &str, key: &str) -> Result<String, String> {
    run(june, ["key", "set", route].map(OsStr::new), key)
}

/// Has `june` forget the key for `route`. Returns what it says of it.
pub fn remove(june: &Path, route: &str) -> Result<String, String> {
    run(june, ["key", "remove", route].map(OsStr::new), "")
}

/// `input` goes in on standard input: any program can read the arguments of
/// another.
pub(super) fn run<const N: usize>(
    june: &Path,
    arguments: [&OsStr; N],
    input: &str,
) -> Result<String, String> {
    let failed = |error| format!("could not run June: {error}");
    let mut child = Command::new(june)
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed)?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    // One that ends before it reads says why itself.
    let _ = stdin.write_all(input.as_bytes());
    drop(stdin);
    let done = child.wait_with_output().map_err(failed)?;
    let last = |said: &[u8]| {
        let said = String::from_utf8_lossy(said);
        said.lines().last().unwrap_or_default().to_owned()
    };
    match done.status.success() {
        true => Ok(last(&done.stdout)),
        false => Err(last(&done.stderr)),
    }
}
