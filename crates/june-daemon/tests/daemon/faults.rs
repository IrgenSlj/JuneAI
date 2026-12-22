//! Faults the tests inject: a receipt log that cannot be written, a process
//! killed at a named point, and an endpoint that notes what reaches it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// The receipt lines in the vault, read without the daemon.
pub fn receipts(vault: &Path) -> Vec<Value> {
    let mut lines = Vec::new();
    for file in june_daemon::vault::receipt_files(vault).unwrap() {
        let text = std::fs::read_to_string(vault.join(file)).unwrap();
        lines.extend(text.lines().map(|line| serde_json::from_str(line).unwrap()));
    }
    lines
}

/// Makes every later receipt fail: a file stands where the folder goes.
pub fn break_receipts(vault: &Path) {
    let folder = vault.join("receipts");
    if folder.exists() {
        std::fs::rename(&folder, vault.join("receipts-before")).unwrap();
    }
    std::fs::write(folder, "not a folder").unwrap();
}

/// Set in a child process that [`kill_at`] started: the folder it works in.
const CHILD: &str = "JUNE_FAULT_CHILD";

/// The folder to work in, when this process is the one to be killed.
pub fn doomed() -> Option<PathBuf> {
    std::env::var_os(CHILD).map(PathBuf::from)
}

/// Tells the parent that the work in `root` reached `point`, and waits there
/// to be killed.
pub fn reach(root: &Path, point: &str) -> ! {
    std::fs::write(root.join(point), b"").unwrap();
    loop {
        std::thread::sleep(Duration::from_secs(60));
    }
}

/// Runs `test` in a child process that works in `root`, and kills it once it
/// reaches `point`. In the child `doomed` gives `root`.
pub fn kill_at(test: &str, root: &Path, point: &str) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact"])
        .env(CHILD, root)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let marker = root.join(point);
    let began = Instant::now();
    while !marker.exists() {
        let exited = child.try_wait().unwrap();
        assert!(exited.is_none(), "the child exited before {point}");
        let waited = began.elapsed();
        assert!(waited < Duration::from_secs(60), "no child at {point}");
        std::thread::sleep(Duration::from_millis(10));
    }
    child.kill().unwrap();
    child.wait().unwrap();
}

/// One request that reached an [`Endpoint`].
#[derive(Clone, Debug)]
pub struct Arrival {
    /// The method and the target, such as `GET /v1/models`.
    pub line: String,
    /// The receipts on disk at that moment.
    pub receipts: Vec<Value>,
}

/// A route on loopback that answers every request with one fixed body and
/// notes each arrival beside the receipts then on disk.
pub struct Endpoint {
    pub url: String,
    vault: Arc<OnceLock<PathBuf>>,
    arrivals: Arc<Mutex<Vec<Arrival>>>,
}

impl Endpoint {
    pub async fn start(body: &'static str) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let vault: Arc<OnceLock<PathBuf>> = Arc::default();
        let arrivals: Arc<Mutex<Vec<Arrival>>> = Arc::default();
        let (root, noted) = (vault.clone(), arrivals.clone());
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                let mut chunk = [0_u8; 4096];
                while !head.windows(4).any(|window| window == b"\r\n\r\n") {
                    match socket.read(&mut chunk).await {
                        Ok(read) if read > 0 => head.extend_from_slice(&chunk[..read]),
                        _ => break,
                    }
                }
                let head = String::from_utf8_lossy(&head);
                let line = head.lines().next().unwrap_or_default();
                noted.lock().unwrap().push(Arrival {
                    line: line.trim_end_matches(" HTTP/1.1").to_owned(),
                    receipts: root.get().map(|root| receipts(root)).unwrap_or_default(),
                });
                let length = body.len();
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}"
                );
                let _ = socket.write_all(answer.as_bytes()).await;
            }
        });
        Self {
            url,
            vault,
            arrivals,
        }
    }

    /// Reads the receipts of `vault` at each later arrival.
    pub fn watch(&self, vault: &Path) {
        self.vault.set(vault.to_owned()).unwrap();
    }

    pub fn arrivals(&self) -> Vec<Arrival> {
        self.arrivals.lock().unwrap().clone()
    }
}
