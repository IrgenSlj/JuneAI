//! The process port against this test binary run as a child: given
//! `--serve <mode>` it serves stdin and stdout instead of running tests.
//! Built without libtest, whose output would share the child's stdout.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

use june_runtime::env::{Env, EnvError, Local, LocalProcess, Process, Spawn};

const SERVE: &str = "--serve";
const WAIT: Duration = Duration::from_secs(10);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(SERVE) {
        serve(&args[2], &args[3..]);
        return;
    }
    let tests: [(&str, fn()); 7] = [
        (
            "a_line_goes_out_and_comes_back",
            a_line_goes_out_and_comes_back,
        ),
        (
            "arguments_reach_the_child_unparsed",
            arguments_reach_the_child_unparsed,
        ),
        (
            "only_the_given_environment_reaches_the_child",
            only_the_given_environment_reaches_the_child,
        ),
        (
            "a_long_line_is_refused_and_nothing_more_is_read",
            a_long_line_is_refused_and_nothing_more_is_read,
        ),
        (
            "a_silent_child_times_out_and_dropping_it_kills_it",
            a_silent_child_times_out_and_dropping_it_kills_it,
        ),
        ("a_child_that_exits_is_closed", a_child_that_exits_is_closed),
        (
            "a_missing_program_does_not_start",
            a_missing_program_does_not_start,
        ),
    ];
    if args.iter().any(|arg| arg == "--ignored") {
        return;
    }
    let filters: Vec<&String> = args[1..]
        .iter()
        .filter(|arg| !arg.starts_with('-'))
        .collect();
    for (name, test) in tests {
        if filters.is_empty() || filters.iter().any(|filter| name.contains(filter.as_str())) {
            test();
            println!("test {name} ... ok");
        }
    }
}

/// The child's side. Each mode is one behaviour the tests need.
fn serve(mode: &str, rest: &[String]) {
    let mut out = std::io::stdout().lock();
    let mut say = |line: &str| {
        out.write_all(line.as_bytes()).unwrap();
        out.write_all(b"\n").unwrap();
        out.flush().unwrap();
    };
    match mode {
        "echo" => {
            for line in std::io::stdin().lock().lines() {
                say(&line.unwrap());
            }
        }
        "args" => say(&serde_json::to_string(rest).unwrap()),
        "env" => {
            let mut names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
            names.sort();
            say(&serde_json::to_string(&names).unwrap());
        }
        "flood" => {
            say(&"x".repeat(100));
            say("after");
        }
        "silent" => loop {
            std::thread::sleep(Duration::from_secs(60));
        },
        "exit" => {}
        other => panic!("no mode {other}"),
    }
}

fn child(mode: &str, rest: &[&str], env: &[(&str, &str)]) -> Spawn {
    let program = std::env::current_exe().unwrap().display().to_string();
    let mut argv = vec![program, SERVE.to_owned(), mode.to_owned()];
    argv.extend(rest.iter().map(|arg| (*arg).to_owned()));
    Spawn {
        argv,
        env: env
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
        max_line: 64,
    }
}

fn start(spawn: &Spawn) -> LocalProcess {
    Local.spawn(spawn).unwrap()
}

fn a_line_goes_out_and_comes_back() {
    let mut process = start(&child("echo", &[], &[]));
    for line in [&br#"{"id":1}"#[..], b"", b"second"] {
        process.send(line).unwrap();
        assert_eq!(process.receive(WAIT).unwrap(), line);
    }
}

fn arguments_reach_the_child_unparsed() {
    let rest = ["a b", "$HOME", "; rm -rf x", "*", "'q'"];
    let mut process = start(&child("args", &rest, &[]));
    let line = process.receive(WAIT).unwrap();
    let seen: Vec<String> = serde_json::from_slice(&line).unwrap();
    assert_eq!(seen, rest);
}

fn only_the_given_environment_reaches_the_child() {
    assert!(
        std::env::var_os("CARGO_PKG_NAME").is_some(),
        "the parent has more"
    );
    let mut process = start(&child("env", &[], &[("ONLY", "1")]));
    let line = process.receive(WAIT).unwrap();
    let names: Vec<String> = serde_json::from_slice(&line).unwrap();
    assert_eq!(names, ["ONLY"]);
}

fn a_long_line_is_refused_and_nothing_more_is_read() {
    let mut process = start(&child("flood", &[], &[]));
    assert_eq!(process.receive(WAIT), Err(EnvError::Oversized));
    assert_eq!(process.receive(WAIT), Err(EnvError::Closed));
}

fn a_silent_child_times_out_and_dropping_it_kills_it() {
    let mut process = start(&child("silent", &[], &[]));
    process.send(b"anyone?").unwrap();
    let asked = Instant::now();
    assert_eq!(
        process.receive(Duration::from_millis(200)),
        Err(EnvError::Timeout)
    );
    assert!(asked.elapsed() >= Duration::from_millis(200));
    let dropped = Instant::now();
    drop(process);
    assert!(
        dropped.elapsed() < WAIT,
        "drop waits only for a killed child"
    );
}

fn a_child_that_exits_is_closed() {
    let mut process = start(&child("exit", &[], &[]));
    assert_eq!(process.receive(WAIT), Err(EnvError::Closed));
    let sent = Instant::now();
    while process.send(b"late").is_ok() {
        assert!(sent.elapsed() < WAIT, "writes to an exited child fail");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn a_missing_program_does_not_start() {
    let missing = Spawn {
        argv: vec!["/nonexistent/june-test-program".to_owned()],
        env: Vec::new(),
        max_line: 64,
    };
    assert!(matches!(Local.spawn(&missing), Err(EnvError::Spawn(_))));
    let empty = Spawn {
        argv: Vec::new(),
        ..missing
    };
    assert!(matches!(Local.spawn(&empty), Err(EnvError::Spawn(_))));
}
