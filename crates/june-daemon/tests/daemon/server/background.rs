//! June under launchd: what the property list says, as macOS reads it, and
//! how turning it on and off goes, against a stand-in for `launchctl` that
//! keeps one service in a file. One test runs the real launchd; it is left
//! out here because it adds a service to the login session it runs in.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use june_daemon::background::Agent;
use june_daemon::endpoint::Place;
use june_protocol::Endpoint;

use super::endpoint::{held, published};
use super::*;

/// Knows one service, by the file `loaded`; writes down each call but looks.
/// With `stubborn` it answers before the service has ended, as launchd may:
/// the third look finds it gone. With `refusing` it takes none on.
const STAND_IN: &str = r#"#!/bin/sh
cd "$(dirname "$0")"
case "$1" in
print)
    if [ -f ending1 ]; then rm ending1; exit 0; fi
    if [ -f ending2 ]; then rm ending2 loaded; exit 0; fi
    [ -f loaded ] ;;
bootout)
    echo "$*" >> calls
    if [ -f stubborn ]; then touch ending1 ending2; echo "Boot-out failed: 36" >&2; exit 36; fi
    rm loaded ;;
bootstrap)
    echo "$*" >> calls
    if [ -f refusing ]; then echo "Bootstrap failed: 5: Input/output error" >&2; exit 5; fi
    [ ! -f loaded ] && touch loaded ;;
esac
"#;

struct Session {
    root: TempDir,
    agent: Agent,
}

impl Session {
    fn new() -> Self {
        let root = TempDir::new();
        let launchctl = root.path.join("launchctl");
        std::fs::write(&launchctl, STAND_IN).unwrap();
        std::fs::set_permissions(&launchctl, std::fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Agent::new(&root.path, "test.june", &launchctl).unwrap();
        Self { root, agent }
    }

    fn set(&self, how: &str) {
        std::fs::write(self.root.path.join(how), "").unwrap();
    }

    fn list(&self) -> PathBuf {
        self.root.path.join("Library/LaunchAgents/test.june.plist")
    }

    /// What `launchctl` was asked to change, without the session's name.
    fn calls(&self) -> Vec<String> {
        let calls = std::fs::read_to_string(self.root.path.join("calls")).unwrap_or_default();
        let _ = std::fs::remove_file(self.root.path.join("calls"));
        let verb = |line: &str| line.split(' ').next().unwrap().to_owned();
        calls.lines().map(verb).collect()
    }
}

/// The property list as macOS itself reads it.
fn read(list: &Path) -> Value {
    let read = Command::new("/usr/bin/plutil")
        .args(["-convert", "json", "-o", "-"])
        .arg(list)
        .output()
        .unwrap();
    assert!(read.status.success(), "{read:?}");
    serde_json::from_slice(&read.stdout).unwrap()
}

#[test]
fn launchd_is_told_to_run_june_again_only_after_a_failure() {
    let session = Session::new();
    let june = Path::new("/Applications/<June> & co/june");
    let config = Path::new("/tmp/a folder");
    session.agent.on(june, Some(config)).unwrap();
    let log = session.root.path.join("Library/Logs/test.june.log");
    assert_eq!(
        read(&session.list()),
        serde_json::json!({
            "Label": "test.june",
            "ProgramArguments": [june, "serve", "--when-free", "--config-dir", config],
            "KeepAlive": { "SuccessfulExit": false },
            "ThrottleInterval": 60,
            "ExitTimeOut": 20,
            "StandardErrorPath": log,
        }),
        "and nothing keeps standard output, which says the token"
    );
    assert!(log.parent().unwrap().is_dir(), "launchd makes no folder");
}

#[test]
fn june_in_the_background_is_replaced_and_removed_whole() {
    let session = Session::new();
    let june = Path::new(env!("CARGO_BIN_EXE_june"));
    assert_eq!(session.agent.is_on(), Ok(false));
    session.agent.off().unwrap();
    assert!(session.calls().is_empty(), "nothing to stop");

    session.agent.on(june, None).unwrap();
    assert_eq!(session.agent.is_on(), Ok(true));
    assert_eq!(session.calls(), ["bootstrap"]);

    // launchd refuses a service it still knows, so the old one goes first,
    // also when launchd answers before it has ended.
    session.set("stubborn");
    session.agent.on(june, None).unwrap();
    assert_eq!(session.calls(), ["bootout", "bootstrap"]);

    session.agent.off().unwrap();
    assert_eq!(session.agent.is_on(), Ok(false));
    assert_eq!(session.calls(), ["bootout"]);
    assert!(!session.list().exists());
}

/// The program on the disk is replaced by an update; the June that runs is not.
#[test]
fn a_june_that_runs_since_before_an_update_is_told_apart() {
    let session = Session::new();
    let config = session.root.path.join("config");
    let says = |built| session.agent.says(&config, built).unwrap();
    assert_eq!(says(Some(7)), Agent::OFF);
    let june = Path::new(env!("CARGO_BIN_EXE_june"));
    session.agent.on(june, None).unwrap();
    assert_eq!(says(Some(7)), Endpoint::IN_BACKGROUND, "it still starts");

    let place = Place::take(&config).unwrap();
    let runs = |built| {
        let (version, token) = (june_protocol::VERSION, "synthetic".to_owned());
        let port = 1;
        place
            .publish(&Endpoint {
                version,
                port,
                token,
                built,
            })
            .unwrap();
    };
    runs(Some(7));
    assert_eq!(says(Some(7)), Endpoint::IN_BACKGROUND);
    assert_eq!(says(Some(8)), Endpoint::OLDER_IN_BACKGROUND);
    assert_eq!(
        says(Some(6)),
        Endpoint::IN_BACKGROUND,
        "never back to an older"
    );
    runs(None);
    assert_eq!(says(Some(7)), Endpoint::OLDER_IN_BACKGROUND);
    session.agent.off().unwrap();
    assert_eq!(
        says(Some(8)),
        Agent::OFF,
        "a window's own June is no matter"
    );
}

/// launchd goes on knowing a June that was moved or thrown away.
#[test]
fn a_june_whose_program_is_gone_is_not_said_to_run() {
    let session = Session::new();
    let june = session.root.path.join("<June> & co");
    std::fs::write(&june, "").unwrap();
    session.agent.on(&june, None).unwrap();
    assert_eq!(session.agent.is_on(), Ok(true));
    std::fs::remove_file(&june).unwrap();
    assert_eq!(session.agent.is_on(), Ok(false));

    session.calls();
    session.agent.off().unwrap();
    assert_eq!(session.calls(), ["bootout"], "launchd still knew it");
    assert!(!session.list().exists());
}

#[test]
fn a_june_that_launchd_refuses_does_not_start_at_the_next_login() {
    let session = Session::new();
    session.set("refusing");
    let why = session.agent.on(Path::new("/june"), None).unwrap_err();
    assert!(why.contains("Bootstrap failed: 5"), "{why}");
    assert!(!session.list().exists());
}

#[ignore = "adds a service to the login session: only on a throwaway Mac (CI)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_real_launchd_brings_june_back_after_a_crash_and_lets_it_go() {
    let root = TempDir::new();
    let config = root.path.join("config");
    let agent = Agent::new(&root.path, "ai.june.test", "/bin/launchctl".as_ref()).unwrap();
    agent
        .on(env!("CARGO_BIN_EXE_june").as_ref(), Some(&config))
        .unwrap();
    let first = published(&config).await;

    let killed = Command::new("/bin/launchctl")
        .args(["kill", "SIGKILL"])
        .arg(format!(
            "gui/{}/ai.june.test",
            std::os::unix::fs::MetadataExt::uid(&std::fs::metadata(&root.path).unwrap())
        ))
        .status();
    assert!(killed.unwrap().success());
    // launchd counts a minute from the first start.
    let again = wait_until("not back", Duration::from_secs(90), || async {
        let text = held(&config).then(|| std::fs::read(config.join(Endpoint::FILE)));
        let found: Endpoint = serde_json::from_slice(&text?.ok()?).ok()?;
        (found != first).then_some(found)
    })
    .await;
    let health = get_without_token(again.port, "/api/health").await;
    assert_eq!(health.status, 200);

    agent.off().unwrap();
    assert!(!held(&config) && !config.join(Endpoint::FILE).exists());
    assert_eq!(agent.is_on(), Ok(false));
}

#[test]
fn the_log_is_private_keeps_its_last_lines_and_goes_with_off() {
    let session = Session::new();
    let log = session.agent.log();
    session.agent.trim_log().unwrap();
    session.agent.on(Path::new("/bin/sh"), None).unwrap();
    let mode = std::fs::metadata(log).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);

    // launchd holds the file open while June cuts it.
    let mut held = std::fs::File::options().append(true).open(log).unwrap();
    let line = |n: usize| format!("june: line {n}\n");
    let text: String = (0..100_000).map(line).collect();
    std::io::Write::write_all(&mut held, text.as_bytes()).unwrap();
    session.agent.trim_log().unwrap();
    std::io::Write::write_all(&mut held, line(100_000).as_bytes()).unwrap();
    let kept = std::fs::read_to_string(log).unwrap();
    assert!(kept.len() < 200_000, "{}", kept.len());
    assert!(kept.starts_with("june: line ") && kept.ends_with("line 99999\njune: line 100000\n"));
    session.agent.trim_log().unwrap();
    assert_eq!(std::fs::read_to_string(log).unwrap(), kept, "short enough");

    session.agent.off().unwrap();
    assert!(!log.exists() && !session.list().exists());
}
