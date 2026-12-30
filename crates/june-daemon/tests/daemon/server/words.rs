//! The words after `june`, as a person types them: what is understood, what is
//! refused, and that a key typed in the wrong place is never repeated.

use std::process::Command;

use super::TempDir;

/// Runs `june` with these words, and returns whether it did what was asked,
/// and what it said.
fn june(words: &str) -> (bool, String) {
    let home = TempDir::new();
    let mut june = Command::new(env!("CARGO_BIN_EXE_june"));
    june.env("HOME", &home.path).env("USERPROFILE", &home.path);
    let ran = june.args(words.split_whitespace()).output().unwrap();
    let said = [ran.stdout, ran.stderr].concat();
    (ran.status.success(), String::from_utf8(said).unwrap())
}

#[test]
fn help_is_given_wherever_it_is_asked_for() {
    for words in [
        "-h",
        "--help",
        "help",
        "chat --help",
        "key -h",
        "background on --help",
    ] {
        let (done, said) = june(words);
        assert!(
            done && said.starts_with("usage: june serve"),
            "{words}: {said}"
        );
    }
    let (done, said) = june("export --help");
    assert!(done && said.starts_with("usage: june export"), "{said}");
}

#[test]
fn the_version_is_told_in_one_line() {
    for words in ["--version", "-V", "version"] {
        let told = format!("june {}\n", june_daemon::crate_version());
        assert_eq!(june(words), (true, told), "{words}");
    }
}

#[test]
fn a_file_that_is_not_there_is_told_without_a_number_of_the_system() {
    let (done, said) = june("import nowhere/theirs.june --vault .");
    assert!(
        !done && said.contains("theirs.june cannot be read: "),
        "{said}"
    );
    assert!(!said.contains("os error"), "{said}");
}

#[test]
fn a_word_that_does_not_fit_is_named_or_kept_quiet() {
    for (words, why) in [
        ("--port", "--port needs a value"),
        ("serve --port 99999", "invalid port: 99999"),
        ("chat --thinking maybe", "--thinking expects default or off"),
        ("chat --model", "--model needs a value"),
        (
            "chat --route anthropic --thinking off",
            "--thinking off requires the Ollama route",
        ),
        ("--loud", "unknown option: --loud\nusage: june serve"),
        ("dance", "unknown command\nusage: june serve"),
        (
            "background on again",
            "unexpected argument\nusage: june serve",
        ),
    ] {
        let (done, said) = june(words);
        assert!(!done && said.starts_with(why), "{words}: {said}");
    }
    for words in [
        "serve sk-hidden",
        "sk-hidden",
        "key sk-hidden",
        "key set nobody sk-hidden",
    ] {
        let (done, said) = june(words);
        assert!(!done && !said.contains("sk-hidden"), "{words}: {said}");
    }
}
