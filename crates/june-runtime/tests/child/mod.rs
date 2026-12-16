//! Test binaries that are also their own child process: given `--serve
//! <mode>` they serve stdin and stdout, otherwise they run their tests.
//! They are built without libtest, whose output would share the child's
//! stdout.

use std::io::Write;

const SERVE: &str = "--serve";

/// Each named test function with its name, for [`main`].
macro_rules! tests {
    ($($test:ident),* $(,)?) => {
        &[$((stringify!($test), $test as fn())),*]
    };
}

/// Serves `mode` when started by [`argv`], else runs each test whose name
/// contains a filter argument, or every test when there is none.
pub fn main(serve: fn(&str, &[String]), tests: &[(&str, fn())]) {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(SERVE) {
        serve(&args[2], &args[3..]);
        return;
    }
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

/// The argv that starts this binary serving `mode` with `rest`.
pub fn argv(mode: &str, rest: &[&str]) -> Vec<String> {
    let program = std::env::current_exe().unwrap().display().to_string();
    let mut argv = vec![program, SERVE.to_owned(), mode.to_owned()];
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
