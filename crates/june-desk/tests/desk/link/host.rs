//! A real daemon for the link's tests, in this process, with a scripted
//! model, a wire that cuts every stream, and a daemon in a child process.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use june_agent::{Call, ToolDef, ToolEffect, ToolResult};
use june_daemon::catalog::Catalog;
use june_daemon::endpoint::Published;
use june_daemon::net::HttpClient;
use june_daemon::secrets::MemorySecrets;
use june_daemon::{RunningServer, ServerOptions, clock, random, start};
use june_desk::link::http;
use june_llm::ToolSpec;
use june_protocol::{Endpoint, VERSION};
use june_runtime::Answer;
use serde_json::json;
use tokio::runtime::Runtime;

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A folder of its own, removed at the end.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("june-desk-{}-{}-{n}", std::process::id(), clock::now_ms());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(path.join("vault")).unwrap();
        Self(path)
    }

    pub fn config(&self) -> PathBuf {
        self.0.join("config")
    }

    pub fn journal(&self, thread: &str) -> PathBuf {
        let dir = self.0.join("vault/journals");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{thread}.jsonl"))
    }

    pub fn skill(&self, path: &str, text: &str) {
        let file = self.0.join("vault/skills").join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A daemon that serves `root`'s vault and can be found in its config.
pub struct Host {
    runtime: Runtime,
    server: Option<RunningServer>,
    published: Option<Published>,
    pub endpoint: Endpoint,
}

impl Host {
    pub fn new(root: &TempDir, model: Option<String>, catalog: Catalog) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let token = random::hex::<32>();
        let server = runtime
            .block_on(start(ServerOptions {
                token: token.clone(),
                static_dir: None,
                config_dir: root.config(),
                home: root.0.join("home"),
                version: "test".to_owned(),
                port: 0,
                ollama_url: model,
                secrets: Arc::new(MemorySecrets::new()),
                http: HttpClient::new(),
                presets: None,
                catalog: Arc::new(catalog),
                clock: Arc::new(clock::System),
            }))
            .unwrap();
        let endpoint = Endpoint {
            version: VERSION,
            port: server.port,
            token,
        };
        let published = Published::new(&root.config(), &endpoint).unwrap();
        let vault = json!({ "path": root.0.join("vault") });
        http::call(&endpoint, "/api/vault/open", Some(&vault)).unwrap();
        Self {
            runtime,
            server: Some(server),
            published: Some(published),
            endpoint,
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        drop(self.published.take());
        if let Some(server) = self.server.take() {
            self.runtime.block_on(server.close());
        }
    }
}

/// A catalog with a calendar that holds one event.
pub fn calendar() -> Catalog {
    let spec = ToolSpec {
        name: "calendar.list".into(),
        description: "Synthetic calendar.".into(),
        parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
    };
    let tool = ToolDef::new(spec, vec![ToolEffect::Read]).unwrap();
    let mut catalog = Catalog::default();
    catalog
        .tool(tool, |_: &BTreeSet<String>| {
            |_: &Call| {
                Answer::Done(ToolResult {
                    details: Some(json!({"card": "events"})),
                    ..ToolResult::ok("09:00 Stand-up")
                })
            }
        })
        .unwrap();
    catalog
}

/// A model that calls the calendar, then answers with `words`, one at a
/// time so that the reply is seen to grow.
pub fn model(words: &'static [&'static str]) -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let call = json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
            "function": {"name": "calendar.list", "arguments": "{}"}}]});
        let words = words
            .iter()
            .map(|word| json!({ "content": word }))
            .collect();
        for (deltas, stop) in [(vec![call], "tool_calls"), (words, "stop")] {
            let (mut socket, _) = listener.accept().unwrap();
            request(&socket);
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).unwrap();
            for delta in deltas {
                let chunk = json!({"choices": [{"delta": delta}]});
                socket
                    .write_all(format!("data: {chunk}\n\n").as_bytes())
                    .unwrap();
                std::thread::sleep(Duration::from_millis(30));
            }
            let end = json!({"choices": [{"delta": {}, "finish_reason": stop}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
            socket
                .write_all(format!("data: {end}\n\ndata: [DONE]\n\n").as_bytes())
                .unwrap();
        }
    });
    format!("http://127.0.0.1:{port}/v1")
}

/// Reads one request whole.
fn request(socket: &TcpStream) -> String {
    let mut reader = BufReader::new(socket);
    let (mut head, mut length) = (String::new(), 0);
    loop {
        let from = head.len();
        reader.read_line(&mut head).unwrap();
        let line = head[from..].trim_end().to_ascii_lowercase();
        if let Some(value) = line.strip_prefix("content-length: ") {
            length = value.parse().unwrap();
        }
        if line.is_empty() {
            break;
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    head
}

/// A wire to the daemon at `to` that passes `events` events of each stream
/// and cuts it in the middle of the next. Counts its connections.
pub fn cutting(to: &Endpoint, events: usize) -> (Endpoint, Arc<AtomicUsize>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let here = listener.local_addr().unwrap().port();
    let (there, count) = (to.port, Arc::new(AtomicUsize::new(0)));
    let connections = Arc::clone(&count);
    std::thread::spawn(move || {
        for client in listener.incoming() {
            let Ok(mut client) = client else { return };
            connections.fetch_add(1, Ordering::SeqCst);
            // The daemon answers only to its own address.
            let asked = request(&client).replace(&here.to_string(), &there.to_string());
            let mut daemon = TcpStream::connect(("127.0.0.1", there)).unwrap();
            daemon.write_all(asked.as_bytes()).unwrap();
            std::thread::spawn(move || {
                let mut left = events;
                for line in BufReader::new(&daemon).split(b'\n').map_while(Result::ok) {
                    let data = line.starts_with(b"data: ");
                    if data && left == 0 {
                        let _ = client.write_all(&line[..line.len() / 2]);
                        break;
                    }
                    left -= usize::from(data);
                    if client.write_all(&[&line[..], b"\n"].concat()).is_err() {
                        break;
                    }
                }
                let _ = client.shutdown(Shutdown::Both);
                let _ = daemon.shutdown(Shutdown::Both);
            });
        }
    });
    let endpoint = Endpoint {
        port: here,
        ..to.clone()
    };
    (endpoint, count)
}

/// Names the folder a child process of these tests serves from.
pub const CHILD: &str = "JUNE_DESK_TEST_CHILD";
/// Makes that child fail as it starts, with these words.
pub const BROKEN: &str = "JUNE_DESK_TEST_BROKEN";

/// The body of the test that [`child`] runs in its own process: what
/// `june serve` does, for the folder in [`CHILD`].
pub fn serve_as_child() {
    let Some(root) = std::env::var_os(CHILD) else {
        return;
    };
    if let Ok(words) = std::env::var(BROKEN) {
        eprintln!("{words}");
        std::process::exit(1);
    }
    let root = std::mem::ManuallyDrop::new(TempDir(PathBuf::from(root)));
    let host = Host::new(&root, None, Catalog::default());
    // On a line of its own: the test runner has begun one.
    println!("\n{}{{}}", Endpoint::READY);
    let _ = std::io::stdin().read_to_end(&mut Vec::new());
    drop(host);
}

/// The command that runs the test `name` of this program as a daemon.
pub fn child(name: &str, root: &Path) -> std::process::Command {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, root);
    command
}
