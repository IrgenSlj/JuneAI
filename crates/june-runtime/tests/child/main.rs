//! A test program that is also its own child process: given `--serve SUITE
//! MODE` it serves stdin and stdout, otherwise it runs its tests. It is
//! built without libtest, whose output would share the child's stdout.

use std::io::Write;

/// Each named test function with its path, for [`run`].
macro_rules! tests {
    ($($test:ident),* $(,)?) => {
        &[$((concat!(module_path!(), "::", stringify!($test)), $test as fn())),*]
    };
}

#[path = "../common/mod.rs"]
mod common;
#[cfg(target_os = "macos")]
mod confined;
mod env;
mod mcp;

const SERVE: &str = "--serve";

/// The options of libtest that take a value as the next argument.
const WITH_VALUE: [&str; 3] = ["--color", "--format", "--test-threads"];

pub type Test = (&'static str, fn());

const TESTS: &[Test] = tests![the_runner_lists_every_test_and_runs_one_by_name];

fn all() -> Vec<Test> {
    [
        TESTS,
        #[cfg(target_os = "macos")]
        confined::TESTS,
        env::TESTS,
        mcp::TESTS,
        mcp::router::TESTS,
    ]
    .concat()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, suite, mode, rest @ ..] = &args[..]
        && flag == SERVE
    {
        match suite.as_str() {
            #[cfg(target_os = "macos")]
            "confined" => confined::serve(rest),
            "env" => env::serve(mode, rest),
            "mcp" => mcp::serve(mode, rest),
            other => panic!("no suite {other}"),
        }
        return;
    }
    run(&args);
}

/// Runs the tests that a filter argument names, or every test when there is
/// none. It reads libtest's command line as far as cargo and nextest use it;
/// nextest runs only what `--list` prints.
fn run(args: &[String]) {
    let has = |flag: &str| args.iter().any(|arg| arg == flag);
    if has("--ignored") {
        return;
    }
    let is_value = |at: usize| at > 0 && WITH_VALUE.contains(&args[at - 1].as_str());
    let filters: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(at, arg)| !arg.starts_with('-') && !is_value(*at))
        .map(|(_, arg)| arg)
        .collect();
    for (path, test) in all() {
        let name = path.split_once("::").map_or(path, |(_, name)| name);
        let named = |filter: &&String| {
            if has("--exact") {
                name == filter.as_str()
            } else {
                name.contains(filter.as_str())
            }
        };
        if !filters.is_empty() && !filters.iter().any(named) {
            continue;
        }
        if has("--list") {
            println!("{name}: test");
            continue;
        }
        test();
        println!("test {name} ... ok");
    }
}

/// The argv that starts this program serving `mode` of `suite` with `rest`.
pub fn argv(suite: &str, mode: &str, rest: &[&str]) -> Vec<String> {
    let program = std::env::current_exe().unwrap().display().to_string();
    let mut argv = vec![program, SERVE.into(), suite.into(), mode.into()];
    argv.extend(rest.iter().map(|arg| (*arg).to_owned()));
    argv
}

/// Writes `line` and a newline to stdout, at once.
pub fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    out.write_all(line.as_bytes()).unwrap();
    out.write_all(b"\n").unwrap();
    out.flush().unwrap();
}

fn the_runner_lists_every_test_and_runs_one_by_name() {
    let lines = |args: &[&str]| -> Vec<String> {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        text.lines().map(str::to_owned).collect()
    };
    let listed = lines(&["--list", "--format", "terse"]);
    assert_eq!(listed.len(), all().len(), "{listed:?}");
    assert!(listed.contains(&"env::a_line_goes_out_and_comes_back: test".to_owned()));
    assert!(lines(&["--list", "--format", "terse", "--ignored"]).is_empty());
    let one = "env::a_missing_program_does_not_start";
    assert_eq!(
        lines(&[one, "--nocapture", "--exact"]),
        [format!("test {one} ... ok")]
    );
    assert!(lines(&["a_missing_program", "--exact"]).is_empty());
}
