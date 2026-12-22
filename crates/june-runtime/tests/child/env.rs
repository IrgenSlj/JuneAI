//! The process port against this test binary run as a child.

use std::io::BufRead;
use std::time::{Duration, Instant};

use crate::{Test, argv, say};
use june_runtime::env::{Env, EnvError, Local, LocalProcess, Process, Spawn};

const WAIT: Duration = Duration::from_secs(10);

pub const TESTS: &[Test] = tests![
    a_line_goes_out_and_comes_back,
    arguments_reach_the_child_unparsed,
    only_the_given_environment_reaches_the_child,
    a_long_line_is_refused_and_nothing_more_is_read,
    a_silent_child_times_out_and_dropping_it_kills_it,
    a_child_that_never_reads_holds_nobody_up,
    a_child_that_exits_is_closed,
    a_missing_program_does_not_start,
];

/// The child's side. Each mode is one behaviour the tests need.
pub fn serve(mode: &str, rest: &[String]) {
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

fn serving(mode: &str, rest: &[&str], env: &[(&str, &str)]) -> Spawn {
    Spawn {
        argv: argv("env", mode, rest),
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
    let mut process = start(&serving("echo", &[], &[]));
    for line in [&br#"{"id":1}"#[..], b"", b"second"] {
        process.send(line).unwrap();
        assert_eq!(process.receive(WAIT).unwrap(), line);
    }
}

fn arguments_reach_the_child_unparsed() {
    let rest = ["a b", "$HOME", "; rm -rf x", "*", "'q'"];
    let mut process = start(&serving("args", &rest, &[]));
    let line = process.receive(WAIT).unwrap();
    let seen: Vec<String> = serde_json::from_slice(&line).unwrap();
    assert_eq!(seen, rest);
}

fn only_the_given_environment_reaches_the_child() {
    assert!(
        std::env::var_os("CARGO_PKG_NAME").is_some(),
        "the parent has more"
    );
    let mut process = start(&serving("env", &[], &[("ONLY", "1")]));
    let line = process.receive(WAIT).unwrap();
    let names: Vec<String> = serde_json::from_slice(&line).unwrap();
    assert_eq!(names, ["ONLY"]);
}

fn a_long_line_is_refused_and_nothing_more_is_read() {
    let mut process = start(&serving("flood", &[], &[]));
    assert_eq!(process.receive(WAIT), Err(EnvError::Oversized));
    assert_eq!(process.receive(WAIT), Err(EnvError::Closed));
}

fn a_silent_child_times_out_and_dropping_it_kills_it() {
    let mut process = start(&serving("silent", &[], &[]));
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

fn a_child_that_never_reads_holds_nobody_up() {
    let mut process = start(&serving("silent", &[], &[]));
    // More than any pipe holds.
    let asked = Instant::now();
    process.send(&vec![b'x'; 4 << 20]).unwrap();
    let answer = process.receive(Duration::from_millis(200));
    assert_eq!(answer, Err(EnvError::Timeout));
    drop(process);
    assert!(asked.elapsed() < WAIT);
}

fn a_child_that_exits_is_closed() {
    let mut process = start(&serving("exit", &[], &[]));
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
