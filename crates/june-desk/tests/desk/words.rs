//! The words after `june-desk`: help and the version come without a window.

use std::process::Command;

#[test]
fn help_and_the_version_are_told_without_a_window() {
    let desk = |word: &str| {
        let ran = Command::new(env!("CARGO_BIN_EXE_june-desk"));
        let ran = { ran }.arg(word).output().unwrap();
        (ran.status.success(), String::from_utf8(ran.stdout).unwrap())
    };
    for word in ["-h", "--help"] {
        let (done, said) = desk(word);
        assert!(done && said.starts_with("usage: june-desk"), "{said}");
    }
    let version = format!("june-desk {}\n", env!("CARGO_PKG_VERSION"));
    for word in ["-V", "--version"] {
        assert_eq!(desk(word), (true, version.clone()), "{word}");
    }
}
