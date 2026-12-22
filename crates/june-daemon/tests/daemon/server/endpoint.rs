//! How clients find `june serve`: the endpoint file and its lock through a
//! start, a clean stop and a kill, and a daemon whose parent has stopped
//! reading what it prints.

use std::fs::{File, TryLockError};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use june_daemon::endpoint::Published;
use june_protocol::Endpoint;

use super::*;

fn serve(root: &Path) -> Child {
    Command::new(env!("CARGO_BIN_EXE_june"))
        .args(Endpoint::SERVE)
        .arg(root.join("config"))
        .arg("--memory-secrets")
        .env("HOME", root.join("home"))
        .env("JUNE_LOG_REQUESTS", "1")
        .env_remove("JUNE_TOKEN")
        .env_remove("OLLAMA_HOST")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Whether a daemon holds the lock beside the endpoint file.
fn held(config: &Path) -> bool {
    File::open(config.join(Endpoint::LOCK))
        .is_ok_and(|lock| matches!(lock.try_lock_shared(), Err(TryLockError::WouldBlock)))
}

/// The endpoint of the daemon serving from `config`, once there is one.
async fn published(config: &Path) -> Endpoint {
    // macOS checks a newly built program before its first start, which takes
    // seconds, more on a busy machine.
    wait_until("no endpoint", Duration::from_secs(30), || async {
        let text = held(config).then(|| std::fs::read(config.join(Endpoint::FILE)));
        serde_json::from_slice(&text?.ok()?).ok()
    })
    .await
}

/// Waits for `child` to end by itself.
async fn exit(child: &mut Child) -> std::process::ExitStatus {
    let began = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        assert!(began.elapsed() < Duration::from_secs(10), "still running");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_running_daemon_is_found_and_a_stopped_or_killed_one_is_not() {
    let root = TempDir::new();
    let config = root.path.join("config");
    let file = config.join(Endpoint::FILE);

    let mut first = serve(&root.path);
    let found = published(&config).await;
    assert_eq!(found.version, june_protocol::VERSION);
    assert!(!format!("{found:?}").contains(&found.token));
    let vault = |at: Endpoint| async move {
        call(at.port, "/api/vault", "GET", Some(&at.token), None, None)
            .await
            .status
    };
    assert_eq!(vault(found.clone()).await, 200);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "only its owner reads the token");
    }
    first.kill().unwrap();
    first.wait().unwrap();
    assert!(file.exists() && !held(&config), "left behind, and stale");

    let mut second = serve(&root.path);
    let after = published(&config).await;
    assert_ne!(after.token, found.token, "a token per start");
    assert_eq!(vault(after).await, 200);
    drop(second.stdin.take());
    assert!(exit(&mut second).await.success());
    assert!(!file.exists() && !held(&config));
}

/// Between the lock and the new file a client would otherwise read where the
/// killed daemon was. A start that cannot write its file stops in between.
#[test]
fn a_start_takes_the_stale_file_away_before_it_writes_its_own() {
    let root = TempDir::new();
    let stale = root.path.join(Endpoint::FILE);
    std::fs::write(&stale, "{}").unwrap();
    std::fs::create_dir(stale.with_extension("tmp")).unwrap();
    let endpoint = Endpoint {
        version: june_protocol::VERSION,
        port: 1,
        token: "synthetic".to_owned(),
    };
    Published::new(&root.path, &endpoint).unwrap_err();
    assert!(!stale.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_daemon_outlives_a_parent_that_stops_reading_its_output() {
    let root = TempDir::new();
    let mut child = serve(&root.path);
    drop((child.stdout.take(), child.stderr.take()));
    let found = published(&root.path.join("config")).await;
    // Each request writes a line to the closed standard error.
    for _ in 0..3 {
        assert_eq!(
            get_without_token(found.port, "/api/health").await.status,
            200
        );
    }
    assert!(child.try_wait().unwrap().is_none(), "still serving");
    drop(child.stdin.take());
    assert!(exit(&mut child).await.success());
}
