//! `june export` and `june import`, as a person or an agent runs them.

use std::path::Path;
use std::process::Command;

use june_daemon::lock::VaultLock;
use serde_json::{Value, json};

use super::TempDir;

/// Runs `june` with `home` as the person's folder, and returns whether it did
/// what was asked, and what it said.
fn june(home: &Path, args: &[&str]) -> (bool, String) {
    let mut june = Command::new(env!("CARGO_BIN_EXE_june"));
    june.env("HOME", home).env("USERPROFILE", home);
    let ran = june.args(args).output().unwrap();
    let said = [ran.stdout, ran.stderr].concat();
    (ran.status.success(), String::from_utf8(said).unwrap())
}

#[test]
fn a_file_is_made_looked_into_and_opened_by_command() {
    let home = TempDir::new();
    let at = |path: &str| home.path.join(path);
    std::fs::create_dir_all(at("one/skills/tea")).unwrap();
    std::fs::create_dir_all(at("two")).unwrap();
    std::fs::write(at("one/skills/tea/SKILL.md"), "Three minutes.\n").unwrap();
    let june = |args: &str| june(&home.path, &args.split(' ').collect::<Vec<_>>());

    let export = "export ~/my.june --vault ~/one --config-dir ~/c1";
    let (done, said) = june(export);
    assert!(done && said.contains("Skills: tea."), "{said}");
    let made = std::fs::read(at("my.june")).unwrap();
    let (done, said) = june(export);
    assert!(!done && said.contains("is there already"), "{said}");
    assert_eq!(std::fs::read(at("my.june")).unwrap(), made);

    let import = "import ~/my.june --vault ~/two --config-dir ~/c2";
    let (done, said) = june(&format!("{import} --dry-run"));
    let told: Value = serde_json::from_str(&said).unwrap();
    assert!(done);
    assert_eq!(told["parts"]["skills"]["new"], json!(["tea"]));
    assert_eq!(std::fs::read_dir(at("two")).unwrap().count(), 0);

    // While June serves the vault nothing is written beside her.
    let lock = VaultLock::acquire(&at("two")).unwrap();
    let (done, said) = june(import);
    assert!(!done && said.contains("Close her first"), "{said}");
    drop(lock);

    let (done, said) = june(import);
    assert!(done && said.contains("switched off: tea."), "{said}");
    let arrived = std::fs::read_to_string(at("two/skills-off/tea/SKILL.md"));
    assert_eq!(arrived.unwrap(), "Three minutes.\n");
    assert!(!at("two/skills").exists());

    let (done, said) = june("export ~/all.june --parts memories");
    assert!(
        !done && said.contains("no part of a .june file yet"),
        "{said}"
    );
}
