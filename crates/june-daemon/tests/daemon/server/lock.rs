//! One writable daemon per vault: the lock is taken at start and on a vault
//! switch, refused in plain words while another daemon holds it, and freed
//! by a switch, a close, an exit or a kill.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use super::*;

const BUSY: &str = "another June is serving the vault at";

/// A config folder that remembers `vault`, as an earlier open would leave it.
fn remembering(root: &Path, name: &str, vault: &Path) -> PathBuf {
    let config = root.join(name);
    std::fs::create_dir_all(&config).unwrap();
    let text = serde_json::json!({ "vault": vault.to_string_lossy() }).to_string();
    std::fs::write(config.join("config.json"), text).unwrap();
    config
}

async fn daemon(root: &Path, config_dir: PathBuf) -> RunningServer {
    start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: None,
        config_dir,
        home: root.join("home"),
        version: "test".to_string(),
        port: 0,
        ollama_url: None,
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
        catalog: Default::default(),
        clock: Arc::new(june_daemon::clock::System),
        computer: Arc::new(june_daemon::computer::Facts::default()),
    })
    .await
    .unwrap()
}

async fn open(port: u16, vault: &Path) -> HttpResponse {
    let body = serde_json::json!({ "path": vault.to_string_lossy() }).to_string();
    post(port, "/api/vault/open", &body).await
}

async fn served(port: u16) -> Value {
    json(&get(port, "/api/vault").await)["path"].clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_daemon_on_a_served_vault_is_refused() {
    let root = TempDir::new();
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let first = daemon(&root.path, remembering(&root.path, "first", &vault)).await;
    assert!(first.busy_vault.is_none());
    assert!(vault.join(".june/daemon.lock").is_file());

    let second = daemon(&root.path, remembering(&root.path, "second", &vault)).await;
    let busy = second.busy_vault.as_ref().expect("the vault is served");
    assert_eq!(
        busy.to_string(),
        format!(
            "{BUSY} {}; stop it first, or open a different vault",
            vault.display()
        )
    );
    assert_eq!(served(second.port).await, Value::Null);
    let refused = open(second.port, &vault).await;
    assert_eq!(refused.status, 409);
    assert!(json(&refused)["error"].as_str().unwrap().starts_with(BUSY));

    // The first keeps serving, and opening its own vault again is no switch.
    assert_eq!(
        served(first.port).await,
        serde_json::json!(vault.to_string_lossy())
    );
    assert_eq!(get(first.port, "/api/threads").await.status, 200);
    assert_eq!(open(first.port, &vault).await.status, 200);

    first.close().await;
    assert_eq!(open(second.port, &vault).await.status, 200);
    second.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn switching_vaults_frees_the_old_one() {
    let root = TempDir::new();
    let (one, two) = (root.path.join("one"), root.path.join("two"));
    std::fs::create_dir_all(&one).unwrap();
    let first = daemon(&root.path, remembering(&root.path, "first", &one)).await;
    assert_eq!(open(first.port, &two).await.status, 200);

    let second = daemon(&root.path, remembering(&root.path, "second", &one)).await;
    assert!(second.busy_vault.is_none());
    assert_eq!(
        served(second.port).await,
        serde_json::json!(one.to_string_lossy())
    );
    assert_eq!(open(second.port, &two).await.status, 409);
    first.close().await;
    second.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_missing_remembered_vault_is_not_created() {
    let root = TempDir::new();
    let gone = root.path.join("gone");
    let server = daemon(&root.path, remembering(&root.path, "config", &gone)).await;
    assert!(server.busy_vault.is_none());
    assert_eq!(served(server.port).await, Value::Null);
    assert!(!gone.exists());
    server.close().await;
}

/// `june serve` as its own process, on a config that remembers `vault`.
fn serve(root: &Path, config_dir: &Path) -> Child {
    Command::new(env!("CARGO_BIN_EXE_june"))
        .args([
            "serve",
            "--memory-secrets",
            "--exit-with-stdin",
            "--config-dir",
        ])
        .arg(config_dir)
        .env("HOME", root.join("home"))
        .env("JUNE_TOKEN", TOKEN)
        .env_remove("OLLAMA_HOST")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Waits for the child's ready line, or for its exit and what it said.
/// Its output is read to the end, so a closed pipe never stops it early.
fn ready(child: &mut Child) -> Result<(), String> {
    let mut stdout = BufReader::new(child.stdout.take().unwrap()).lines();
    for line in stdout.by_ref() {
        if line.unwrap().starts_with("JUNE_READY ") {
            std::thread::spawn(move || stdout.for_each(drop));
            return Ok(());
        }
    }
    let status = child.wait().unwrap();
    let mut said = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut said)
        .unwrap();
    assert!(!status.success(), "{said}");
    Err(said)
}

/// No request has come yet, so the listener has waited since the start.
#[test]
fn a_daemon_nobody_called_ends_with_its_parent() {
    let root = TempDir::new();
    let config = root.path.join("config");
    let mut june = serve(&root.path, &config);
    ready(&mut june).unwrap();
    drop(june.stdin.take());
    let began = Instant::now();
    while june.try_wait().unwrap().is_none() {
        if began.elapsed() > Duration::from_secs(5) {
            june.kill().unwrap();
            june.wait().unwrap();
            panic!("June still runs");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(june.wait().unwrap().success());
}

#[test]
fn a_killed_daemon_frees_its_vault() {
    let root = TempDir::new();
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let config = remembering(&root.path, "config", &vault);

    let mut first = serve(&root.path, &config);
    ready(&mut first).unwrap();
    let mut second = serve(&root.path, &config);
    let refused = ready(&mut second).unwrap_err();
    assert!(refused.contains(BUSY), "{refused}");
    for vault_arg in [None, Some(&vault)] {
        let mut chat = Command::new(env!("CARGO_BIN_EXE_june"));
        chat.args(["chat", "--config-dir"]).arg(&config);
        if let Some(vault) = vault_arg {
            chat.arg("--vault").arg(vault);
        }
        let output = chat
            .env("HOME", root.path.join("home"))
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && said.contains(BUSY), "{said}");
    }

    first.kill().unwrap();
    first.wait().unwrap();
    let mut third = serve(&root.path, &config);
    ready(&mut third).unwrap();
    third.kill().unwrap();
    third.wait().unwrap();
}
