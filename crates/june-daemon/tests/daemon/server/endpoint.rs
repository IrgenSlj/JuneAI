//! How clients find `june serve`: the endpoint file and its lock through a
//! start, a clean stop and a kill, and a daemon whose parent has stopped
//! reading what it prints.

use std::fs::{File, TryLockError};
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use june_core::{IdKind, format_id};
use june_daemon::endpoint::Place;
use june_daemon::lock::VaultLock;
use june_protocol::Endpoint;

use super::*;

/// A June in its own process, killed if its test ends early.
pub(super) struct June(Child);

impl Drop for June {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn serve(root: &Path) -> June {
    run(&mut june(root, &Endpoint::SERVE))
}

/// One that waits for its turn, as launchd starts it.
fn wait_and_serve(root: &Path) -> June {
    run(&mut june(root, &["serve", "--when-free", "--config-dir"]))
}

pub(super) fn june(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_june"));
    command
        .args(args)
        .arg(root.join("config"))
        .arg("--memory-secrets")
        .env("HOME", root.join("home"))
        .env("JUNE_LOG_REQUESTS", "1")
        .env_remove("JUNE_TOKEN")
        .env_remove("OLLAMA_HOST")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

pub(super) fn run(command: &mut Command) -> June {
    June(command.spawn().unwrap())
}

/// Whether a daemon holds the lock beside the endpoint file.
pub fn held(config: &Path) -> bool {
    File::open(config.join(Endpoint::LOCK))
        .is_ok_and(|lock| matches!(lock.try_lock_shared(), Err(TryLockError::WouldBlock)))
}

/// The endpoint of the daemon serving from `config`, once there is one.
pub async fn published(config: &Path) -> Endpoint {
    // A busy Mac that checks new programs may hold every start, a shell
    // script's too: 34 s measured. The limit only ends a daemon that hangs.
    wait_until("no endpoint", Duration::from_secs(120), || async {
        let text = held(config).then(|| std::fs::read(config.join(Endpoint::FILE)));
        serde_json::from_slice(&text?.ok()?).ok()
    })
    .await
}

/// Waits for `child` to end by itself.
async fn exit(June(child): &mut June) -> std::process::ExitStatus {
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
    first.0.kill().unwrap();
    first.0.wait().unwrap();
    assert!(file.exists() && !held(&config), "left behind, and stale");

    let mut second = serve(&root.path);
    let after = published(&config).await;
    assert_ne!(after.token, found.token, "a token per start");
    assert_eq!(vault(after).await, 200);
    drop(second.0.stdin.take());
    assert!(exit(&mut second).await.success());
    assert!(!file.exists() && !held(&config));
}

/// As at logout, or by hand: the window still holds the other end of its
/// standard input.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_daemon_told_to_stop_ends_though_its_parent_is_still_there() {
    let root = TempDir::new();
    let mut child = serve(&root.path);
    let parent = child.0.stdin.take();
    published(&root.path.join("config")).await;
    let id = child.0.id().to_string();
    assert!(
        Command::new("/bin/kill")
            .arg(id)
            .status()
            .unwrap()
            .success()
    );
    assert!(exit(&mut child).await.success());
    drop(parent);
}

/// A June from before the field wrote none, and its file still reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_says_which_build_of_it_serves() {
    let old: Endpoint = serde_json::from_str(r#"{"version":1,"port":1,"token":"t"}"#).unwrap();
    assert_eq!(old.built, None);
    let root = TempDir::new();
    let _june = serve(&root.path);
    let found = published(&root.path.join("config")).await;
    let changed = std::fs::metadata(env!("CARGO_BIN_EXE_june"))
        .unwrap()
        .modified()
        .unwrap();
    let changed = changed
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    assert_eq!(found.built.map(u128::from), Some(changed));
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
        built: None,
    };
    let place = Place::take(&root.path).unwrap();
    place.publish(&endpoint).unwrap_err();
    assert!(!stale.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_daemon_outlives_a_parent_that_stops_reading_its_output() {
    let root = TempDir::new();
    let mut child = serve(&root.path);
    drop((child.0.stdout.take(), child.0.stderr.take()));
    let found = published(&root.path.join("config")).await;
    // Each request writes a line to the closed standard error.
    for _ in 0..3 {
        assert_eq!(
            get_without_token(found.port, "/api/health").await.status,
            200
        );
    }
    assert!(child.0.try_wait().unwrap().is_none(), "still serving");
    drop(child.0.stdin.take());
    assert!(exit(&mut child).await.success());
}

/// A window's daemon ends with the window; the one in the background has
/// waited and goes on with the same vault, which is free by then even where a
/// task had to be stopped first. A third is told why it cannot serve.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_waiting_daemon_takes_over_with_the_vault_and_a_plain_one_is_refused() {
    let root = TempDir::new();
    let (config, vault) = (root.path.join("config"), root.path.join("vault"));
    let model = tasks::stalled_provider().await;
    let mut window =
        run(june(&root.path, &Endpoint::SERVE).env("OLLAMA_HOST", model.trim_end_matches("/v1")));
    let found = published(&config).await;
    let (mut refused, mut said) = (serve(&root.path), String::new());
    drop(refused.0.stdin.take());
    let mut stderr = refused.0.stderr.take().unwrap();
    stderr.read_to_string(&mut said).unwrap();
    assert!(!exit(&mut refused).await.success());
    assert!(said.contains("another June already serves"), "{said}");

    let post = async |path: &str, body: &str| {
        let token = Some(&found.token[..]);
        call(found.port, path, "POST", token, None, Some(body)).await
    };
    let open = serde_json::json!({ "path": vault }).to_string();
    assert_eq!(post("/api/vault/open", &open).await.status, 200);
    tasks::write_skills(&vault);
    let id = format_id(IdKind::Thread, 1_765_000_000_000, 42);
    let started = post(&format!("/api/threads/{id}/tasks"), &tasks::start("reply")).await;
    assert_eq!(started.status, 202, "{}", started.body);

    let mut waiting = wait_and_serve(&root.path);
    // What the waiting one does, without the time its program takes to start.
    // Either can be first; nobody waits for this one, which may come last.
    let (send, first) = std::sync::mpsc::channel();
    std::thread::spawn({
        let (config, vault) = (config.clone(), vault.clone());
        move || {
            let _place = Place::wait(&config);
            let _ = send.send(VaultLock::acquire(&vault).map(drop));
        }
    });
    assert_eq!(published(&config).await, found, "the window's still serves");
    // The window's June has looked for reminders and now sleeps. It ends
    // before it looks again, so the next one keeps this time.
    let minute = june_daemon::clock::local_ms();
    if let Some(now) = minute {
        let at = june_daemon::clock::format_iso(now)[..16].replace('T', " ");
        std::fs::create_dir_all(vault.join("reminders")).unwrap();
        let line = format!("- [ ] {at} tea\n");
        std::fs::write(vault.join("reminders/2026.md"), line).unwrap();
    }
    drop(window.0.stdin.take());
    assert!(exit(&mut window).await.success());
    let next = published(&config).await;
    if let Ok(free) = first.try_recv() {
        assert!(free.is_ok(), "{free:?}");
    }
    assert_ne!(next.token, found.token);
    let served = call(
        next.port,
        "/api/vault",
        "GET",
        Some(&next.token),
        None,
        None,
    )
    .await;
    assert!(json(&served)["path"].is_string(), "the vault is open");
    if minute.is_some() {
        wait_until("no reminder", Duration::from_secs(10), || async {
            let token = Some(&next.token[..]);
            let told = call(next.port, "/api/news", "GET", token, None, None).await;
            told.body.contains(" tea").then_some(())
        })
        .await;
    }

    // Told to stop, each ends without a failure, so launchd lets it be: the
    // one that serves and one that still waits.
    if cfg!(windows) {
        return;
    }
    let mut third = wait_and_serve(&root.path);
    tokio::time::sleep(Duration::from_millis(300)).await;
    for june in [&mut third, &mut waiting] {
        let told = Command::new("kill").arg(june.0.id().to_string()).status();
        assert!(told.unwrap().success());
        assert!(exit(june).await.success());
    }
}
