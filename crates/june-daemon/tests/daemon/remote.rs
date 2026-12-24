//! Remote routes end to end: a faux Anthropic, which also answers as an
//! OpenAI-compatible route, over TLS on localhost, a key in the memory
//! secrets store, and the real daemon in between.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use june_daemon::net::HttpClient;
use june_daemon::providers::{Preset, presets};
use june_daemon::secrets::{Account, MemorySecrets, Secret, Secrets};
use june_daemon::{RunningServer, ServerOptions, start};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::faults::receipts;

mod limits;
mod scope;

const TOKEN: &str = "test-token-0123456789";
const KEY: &str = "test-key-0123456789";
const CA: &[u8] = include_bytes!("../fixtures/tls/ca.der");
const LEAF: &[u8] = include_bytes!("../fixtures/tls/localhost.der");
const LEAF_KEY: &[u8] = include_bytes!("../fixtures/tls/localhost.key.der");
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "june-rust-remote-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Debug)]
struct Seen {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: Value,
}

#[derive(Clone)]
enum Mode {
    Reply,
    Refusal,
    Unauthorized,
    /// A 302 pointing at another address.
    Redirect(String),
    /// Accepts the request and never answers.
    StallHeaders,
    /// A 200 stream that stops after its first words.
    StallBody,
    /// A 401 whose body never arrives.
    StallErrorBody,
    /// Listings that always say there is more, with a fresh cursor each time.
    ListForever,
    /// Listings that keep naming the same cursor.
    ListRepeat,
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

fn reply_stream(stop: &str) -> String {
    sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 3, "output_tokens": 1}}}),
        json!({"type": "message_delta", "delta": {}, "usage": {"cache_read_input_tokens": 6, "cache_creation_input_tokens": 0}}),
        json!({"type": "ping"}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello "}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "from the faux"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 4}}),
        json!({"type": "message_stop"}),
    ])
}

/// The OpenAI-compatible reply, in other words, so tests can tell it apart.
fn openai_stream() -> String {
    let stream = sse(&[
        json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Bravo from the faux"}, "finish_reason": null}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        json!({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}}),
    ]);
    stream + "data: [DONE]\n\n"
}

async fn read_request<S: AsyncRead + Unpin>(stream: &mut S) -> Option<Seen> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 4096];
    let head_end = loop {
        if let Some(at) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break at + 4;
        }
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&buffer[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let method = first.next()?.to_owned();
    let target = first.next()?.to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        .collect();
    let length: usize = headers
        .get("content-length")
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    while buffer.len() < head_end + length {
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body = serde_json::from_slice(&buffer[head_end..]).unwrap_or(Value::Null);
    Some(Seen {
        method,
        target,
        headers,
        body,
    })
}

fn models_page(target: &str) -> Value {
    if target.contains("after_id=claude-haiku-5-5") {
        json!({"data": [
            {"id": "claude-fable-5-2", "display_name": "Claude A", "max_input_tokens": 1000000, "max_tokens": 64000, "lifecycle": "active"},
            {"id": "claude-old", "lifecycle": "retired"}
        ], "has_more": false, "first_id": "claude-fable-5-2", "last_id": "claude-old"})
    } else {
        json!({"data": [
            {"id": "claude-haiku-5-5", "display_name": "Claude B", "max_input_tokens": 200000, "max_tokens": 8000, "lifecycle": "active"},
            {"id": "claude-test", "display_name": "Claude Test", "lifecycle": "active"}
        ], "has_more": true, "first_id": "claude-haiku-5-5", "last_id": "claude-haiku-5-5"})
    }
}

enum Reply {
    Full(u16, &'static str, String),
    Raw(String),
}

/// A faux Anthropic over TLS on localhost. It records every request.
struct Faux {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Faux {
    async fn start(mode: Mode) -> Self {
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(LEAF_KEY.to_vec()));
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(LEAF.to_vec())], key)
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                let acceptor = acceptor.clone();
                let log = log.clone();
                let mode = mode.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(socket).await else {
                        return;
                    };
                    let Some(request) = read_request(&mut tls).await else {
                        return;
                    };
                    log.lock().unwrap().push(request.clone());
                    let openai = request.target.ends_with("/chat/completions");
                    let header = |name: &str| request.headers.get(name).map(String::as_str);
                    let key_ok = if openai {
                        header("authorization") == Some(&format!("Bearer {KEY}"))
                    } else {
                        header("x-api-key") == Some(KEY)
                            && header("anthropic-version") == Some("2026-10-21")
                    };
                    let reply = if !key_ok {
                        Reply::Full(
                            401,
                            "application/json",
                            json!({"error": {"message": "bad key or version"}}).to_string(),
                        )
                    } else if request.method == "GET" {
                        let count = log.lock().unwrap().len();
                        let page = match mode {
                            Mode::ListForever => json!({"data": [{"id": format!("m{count}")}],
                                "has_more": true, "last_id": format!("c{count}")}),
                            Mode::ListRepeat => json!({"data": [{"id": format!("m{count}")}],
                                "has_more": true, "last_id": "same"}),
                            _ => models_page(&request.target),
                        };
                        Reply::Full(200, "application/json", page.to_string())
                    } else {
                        match mode {
                            Mode::Reply if openai => {
                                Reply::Full(200, "text/event-stream", openai_stream())
                            }
                            Mode::Reply | Mode::ListForever | Mode::ListRepeat => {
                                Reply::Full(200, "text/event-stream", reply_stream("end_turn"))
                            }
                            Mode::Refusal => {
                                Reply::Full(200, "text/event-stream", reply_stream("refusal"))
                            }
                            Mode::Unauthorized => {
                                let echoed = request.headers.get("x-api-key").cloned().unwrap_or_default();
                                Reply::Full(
                                    401,
                                    "application/json",
                                    json!({"error": {"message": format!("invalid x-api-key: {echoed} (twice: {echoed})")}}).to_string(),
                                )
                            }
                            Mode::Redirect(location) => Reply::Raw(format!(
                                "HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                            )),
                            Mode::StallHeaders => Reply::Raw(String::new()),
                            Mode::StallBody => {
                                let first = sse(&[
                                    json!({"type": "message_start", "message": {"usage": {"input_tokens": 3}}}),
                                    json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                                    json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello "}}),
                                ]);
                                Reply::Raw(format!(
                                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 100000\r\n\r\n{first}"
                                ))
                            }
                            Mode::StallErrorBody => Reply::Raw(
                                "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\ncontent-length: 100000\r\n\r\n{\"error\":".to_owned(),
                            ),
                        }
                    };
                    match reply {
                        Reply::Full(status, kind, body) => {
                            let reason = if status == 200 { "OK" } else { "Unauthorized" };
                            let response = format!(
                                "HTTP/1.1 {status} {reason}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = tls.write_all(response.as_bytes()).await;
                            let _ = tls.shutdown().await;
                        }
                        Reply::Raw(bytes) => {
                            let _ = tls.write_all(bytes.as_bytes()).await;
                            let _ = tls.flush().await;
                            // Hold the connection open and say nothing more.
                            tokio::time::sleep(Duration::from_secs(60)).await;
                        }
                    }
                });
            }
        });
        Self { port, seen }
    }

    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

async fn serve(
    root: &TempDir,
    secrets: &Arc<MemorySecrets>,
    table: &[Preset],
    http: &HttpClient,
) -> RunningServer {
    start(ServerOptions {
        token: TOKEN.to_owned(),
        static_dir: Some(root.0.join("static")),
        config_dir: root.0.join("config"),
        home: root.0.join("home"),
        version: "test".to_owned(),
        port: 0,
        ollama_url: None,
        secrets: secrets.clone(),
        http: http.clone(),
        presets: Some(table.to_vec()),
        catalog: Default::default(),
        clock: Arc::new(june_daemon::clock::System),
        computer: Arc::new(june_daemon::computer::Facts::default()),
    })
    .await
    .unwrap()
}

fn trusting_client() -> HttpClient {
    HttpClient::with_extra_roots(vec![CertificateDer::from(CA.to_vec())]).unwrap()
}

/// Only the idle wait is short. The connect limit stays generous: "localhost"
/// may resolve to ::1 first, and Windows retries a refused connect for ~2 s.
fn quick_client() -> HttpClient {
    trusting_client()
        .with_timeouts(Duration::from_secs(10), Duration::from_millis(200))
        .with_list_timeout(Duration::from_secs(10))
}

struct Rig {
    root: TempDir,
    server: RunningServer,
    secrets: Arc<MemorySecrets>,
    table: Vec<Preset>,
    http: HttpClient,
}

impl Rig {
    /// `route_host` is what the label and the key binding see; `None` means
    /// the honest `localhost:{port}`.
    async fn new(faux: &Faux, route_host: Option<&str>, with_key: bool) -> Self {
        Self::with_http(faux, route_host, with_key, trusting_client()).await
    }

    async fn with_http(
        faux: &Faux,
        route_host: Option<&str>,
        with_key: bool,
        http: HttpClient,
    ) -> Self {
        let root = TempDir::new();
        let static_dir = root.0.join("static");
        std::fs::create_dir_all(&static_dir).unwrap();
        std::fs::write(static_dir.join("index.html"), "<title>June</title>").unwrap();
        std::fs::create_dir_all(root.0.join("vault")).unwrap();
        let secrets = Arc::new(MemorySecrets::new());
        if with_key {
            secrets
                .set(
                    &Account::for_route("anthropic").unwrap(),
                    &Secret::parse(KEY).unwrap(),
                )
                .unwrap();
        }
        let mut table: Vec<Preset> = presets(None);
        for preset in &mut table {
            if preset.route.id == "anthropic" {
                preset.base_url = format!("https://localhost:{}/v1", faux.port);
                preset.route.host = route_host
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("localhost:{}", faux.port));
            }
            if preset.route.id == "openai" {
                preset.base_url = format!("https://localhost:{}/v1", faux.port);
                preset.route.host = format!("localhost:{}", faux.port);
            }
        }
        let server = serve(&root, &secrets, &table, &http).await;
        let rig = Self {
            root,
            server,
            secrets,
            table,
            http,
        };
        rig.open_vault().await;
        rig
    }

    /// Stops the daemon and starts another on the same vault and secrets.
    async fn restart(self) -> Self {
        let Self {
            root,
            server,
            secrets,
            table,
            http,
        } = self;
        server.close().await;
        let server = serve(&root, &secrets, &table, &http).await;
        let rig = Self {
            root,
            server,
            secrets,
            table,
            http,
        };
        rig.open_vault().await;
        rig
    }

    async fn open_vault(&self) {
        let path = json!({"path": self.root.0.join("vault")}).to_string();
        let open = self.call("POST", "/api/vault/open", Some(&path)).await;
        assert_eq!(open.0, 200, "{}", open.1);
    }

    async fn call(&self, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let port = self.server.port;
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nx-june-token: {TOKEN}\r\n"
        );
        if let Some(body) = body {
            request.push_str(&format!(
                "content-type: application/json\r\ncontent-length: {}\r\n",
                body.len()
            ));
        }
        request.push_str("\r\n");
        request.push_str(body.unwrap_or_default());
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut response = Vec::new();
        tokio::time::timeout(Duration::from_secs(20), stream.read_to_end(&mut response))
            .await
            .expect("response timed out")
            .unwrap();
        let text = String::from_utf8_lossy(&response).into_owned();
        let status = text
            .split_whitespace()
            .nth(1)
            .and_then(|status| status.parse().ok())
            .unwrap_or(0);
        let body = text.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        (status, body.to_owned())
    }

    async fn new_thread(&self) -> String {
        let (status, body) = self
            .call("POST", "/api/threads", Some(r#"{"title":"Remote"}"#))
            .await;
        assert_eq!(status, 201, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    async fn turn(&self, thread: &str, model: &str) -> (u16, String) {
        let body = json!({"route": "anthropic", "model": model, "text": "hello"});
        self.call(
            "POST",
            &format!("/api/threads/{thread}/turns"),
            Some(&body.to_string()),
        )
        .await
    }

    async fn thread_turns(&self, thread: &str) -> Vec<Value> {
        let (status, body) = self
            .call("GET", &format!("/api/threads/{thread}"), None)
            .await;
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()["turns"]
            .as_array()
            .unwrap()
            .clone()
    }
}

fn frames(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|chunk| {
            let line = chunk.lines().find(|line| line.starts_with("data: "))?;
            serde_json::from_str(line.strip_prefix("data: ")?).ok()
        })
        .collect()
}

fn files_containing(dir: &Path, needle: &str, hits: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files_containing(&path, needle, hits);
        } else if std::fs::read(&path)
            .map(|bytes| bytes.windows(needle.len()).any(|w| w == needle.as_bytes()))
            .unwrap_or(false)
        {
            hits.push(path);
        }
    }
}

fn assert_key_nowhere(rig: &Rig, needle: &str) {
    let mut hits = Vec::new();
    // Config, vault (receipts included) and home: the whole temp root, apart
    // from the static page, which holds nothing of ours.
    files_containing(&rig.root.0, needle, &mut hits);
    assert!(hits.is_empty(), "the key was written to {hits:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_remote_turn_sends_the_key_and_saves_the_reply_without_the_key() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;

    let (status, body) = rig.call("GET", "/api/providers", None).await;
    assert_eq!(status, 200, "{body}");
    let infos: Vec<Value> = serde_json::from_str(&body).unwrap();
    let anthropic = infos
        .iter()
        .find(|info| info["route"]["id"] == "anthropic")
        .unwrap();
    assert_eq!(anthropic["ready"], true);
    assert_eq!(anthropic["needsKey"], true);
    let openai = infos
        .iter()
        .find(|info| info["route"]["id"] == "openai")
        .unwrap();
    assert_eq!(openai["ready"], false);

    let thread = rig.new_thread().await;
    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    let frames = frames(&body);
    assert!(
        frames.iter().any(|frame| frame["type"] == "saved"),
        "{body}"
    );
    assert_eq!(frames.last().unwrap()["type"], "done");
    let usage = frames
        .iter()
        .find(|frame| {
            frame["type"] == "usage" && frame["outputTokens"] == 1 && frame["cacheReadTokens"] == 6
        })
        .unwrap();
    assert_eq!(usage["cacheWriteTokens"], 0);

    let turns = rig.thread_turns(&thread).await;
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[1]["text"], "Hello from the faux");
    assert_eq!(turns[1]["cacheReadTokens"], 6);
    assert_eq!(turns[1]["cacheWriteTokens"], 0);

    let requests = faux.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].target, "/v1/messages");
    assert_eq!(requests[0].headers["x-api-key"], KEY);
    assert_eq!(requests[0].headers["anthropic-version"], "2026-10-21");
    assert_eq!(
        requests[0].headers["host"],
        format!("localhost:{}", faux.port)
    );
    assert_eq!(requests[0].body["model"], "claude-sonnet-5-6");
    assert_eq!(requests[0].body["max_tokens"], 16000);

    assert_key_nowhere(&rig, KEY);
    // The check can see: a value that was written is found.
    let mut hits = Vec::new();
    files_containing(&rig.root.0, "Hello from the faux", &mut hits);
    assert!(!hits.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_missing_key_is_refused_before_anything_is_sent() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, false).await;

    let (_, body) = rig.call("GET", "/api/providers", None).await;
    let infos: Vec<Value> = serde_json::from_str(&body).unwrap();
    let anthropic = infos
        .iter()
        .find(|info| info["route"]["id"] == "anthropic")
        .unwrap();
    assert_eq!(anthropic["ready"], false);

    let thread = rig.new_thread().await;
    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("june key set anthropic"), "{body}");
    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 400, "{body}");
    assert!(faux.requests().is_empty());
    assert_eq!(rig.thread_turns(&thread).await.len(), 0);
    // Only the local routes were asked whether they run.
    for receipt in receipts(&rig.root.0.join("vault")) {
        assert_eq!(receipt["kind"], "route.probe");
        assert_eq!(receipt["meta"]["leavesDevice"], false);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_key_is_never_sent_to_a_host_that_is_not_its_own() {
    let faux = Faux::start(Mode::Reply).await;
    // The URL points at the faux, but the route claims another host.
    let rig = Rig::new(&faux, Some("api.anthropic.com"), true).await;
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body.contains("June will not send the Anthropic key to"),
        "{body}"
    );
    let (status, _) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 400);
    assert!(faux.requests().is_empty());
    assert_eq!(rig.thread_turns(&thread).await.len(), 0);
    let (status, receipts) = rig.call("GET", "/api/receipts", None).await;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Vec<Value>>(&receipts).unwrap().len(),
        0
    );
    assert_key_nowhere(&rig, KEY);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refusal_saves_no_reply() {
    let faux = Faux::start(Mode::Refusal).await;
    let rig = Rig::new(&faux, None, true).await;
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    let frames = frames(&body);
    assert!(
        frames.iter().all(|frame| frame["type"] != "saved"),
        "{body}"
    );
    let error = frames
        .iter()
        .find(|frame| frame["type"] == "error")
        .expect("an error frame");
    assert_eq!(error["stage"], "provider");
    assert_eq!(
        error["message"],
        "Anthropic declined to answer this. No reply was saved."
    );
    let turns = rig.thread_turns(&thread).await;
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0]["role"], "user");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_error_that_echoes_the_key_reaches_the_client_redacted() {
    let faux = Faux::start(Mode::Unauthorized).await;
    let rig = Rig::new(&faux, None, true).await;
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    assert!(!body.contains(KEY), "{body}");
    let frames = frames(&body);
    let error = frames
        .iter()
        .find(|frame| frame["type"] == "error")
        .expect("an error frame");
    assert_eq!(error["message"], "invalid x-api-key: [key] (twice: [key])");
    assert_key_nowhere(&rig, KEY);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn model_pages_are_followed_and_a_listed_cap_limits_max_tokens() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;

    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 200, "{body}");
    let listing: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        listing["models"],
        json!(["claude-fable-5-2", "claude-haiku-5-5", "claude-test"])
    );
    let mut details = listing["details"].as_array().unwrap().clone();
    let prices: Vec<Value> = details
        .iter_mut()
        .map(|model| model.as_object_mut().unwrap().remove("price"))
        .map(Option::unwrap_or_default)
        .collect();
    assert_eq!(
        Value::Array(details),
        json!([
            {"id": "claude-fable-5-2", "name": "Claude A", "contextWindow": 1000000, "maxOutput": 64000},
            {"id": "claude-haiku-5-5", "name": "Claude B", "contextWindow": 200000, "maxOutput": 8000},
            {"id": "claude-test", "name": "Claude Test"},
        ])
    );
    // Each listed model in the price table shows its price, where it came
    // from and when, and that it is only indicative; others show none.
    let [fable, haiku, unpriced] = &prices[..] else {
        panic!("{prices:?}")
    };
    assert_eq!(fable["input"], 8_000_000);
    assert_eq!(fable["output"], 40_000_000);
    assert_eq!(fable["unit"], "micro-dollars per million tokens");
    assert_eq!(fable["checked"], "2026-12-21");
    assert!(fable["source"].as_str().unwrap().starts_with("https://"));
    assert!(
        fable["note"]
            .as_str()
            .unwrap()
            .starts_with("Indicative only")
    );
    assert!(fable.get("long").is_none());
    assert_eq!(haiku["longAbove"], 100_000);
    assert_eq!(haiku["long"]["input"], 500_000);
    assert!(unpriced.is_null());
    let listed = faux.requests();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].target, "/v1/models?limit=1000");
    assert_eq!(
        listed[1].target,
        "/v1/models?limit=1000&after_id=claude-haiku-5-5"
    );
    assert!(listed.iter().all(|request| request.method == "GET"));

    let capped = rig.new_thread().await;
    let (status, body) = rig.turn(&capped, "claude-haiku-5-5").await;
    assert_eq!(status, 200, "{body}");
    let roomy = rig.new_thread().await;
    let (status, body) = rig.turn(&roomy, "claude-fable-5-2").await;
    assert_eq!(status, 200, "{body}");
    let sent: Vec<Seen> = faux
        .requests()
        .into_iter()
        .filter(|request| request.method == "POST")
        .collect();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].body["model"], "claude-haiku-5-5");
    assert_eq!(sent[0].body["max_tokens"], 8000);
    assert_eq!(sent[1].body["model"], "claude-fable-5-2");
    assert_eq!(sent[1].body["max_tokens"], 16000);
}

async fn failed_turn(rig: &Rig, thread: &str) -> String {
    let (status, body) = rig.turn(thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    let frames = frames(&body);
    assert!(
        frames.iter().all(|frame| frame["type"] != "saved"),
        "{body}"
    );
    assert_eq!(frames.last().unwrap()["type"], "done");
    let turns = rig.thread_turns(thread).await;
    assert_eq!(turns.len(), 1, "only the user turn is saved");
    frames
        .iter()
        .find(|frame| frame["type"] == "error")
        .expect("an error frame")["message"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_redirect_is_not_followed_and_the_key_goes_nowhere_else() {
    let elsewhere = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let location = format!(
        "http://127.0.0.1:{}/steal",
        elsewhere.local_addr().unwrap().port()
    );
    let faux = Faux::start(Mode::Redirect(location)).await;
    let rig = Rig::with_http(&faux, None, true, quick_client()).await;
    let thread = rig.new_thread().await;

    let message = failed_turn(&rig, &thread).await;
    assert!(message.contains("302"), "{message}");
    assert_eq!(faux.requests().len(), 1);
    let second = tokio::time::timeout(Duration::from_millis(300), elsewhere.accept()).await;
    assert!(second.is_err(), "the second listener was contacted");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_headers_end_the_turn_with_a_timeout() {
    let faux = Faux::start(Mode::StallHeaders).await;
    let rig = Rig::with_http(&faux, None, true, quick_client()).await;
    let thread = rig.new_thread().await;

    let message = failed_turn(&rig, &thread).await;
    assert!(
        message.contains("did not answer within 200 ms"),
        "{message}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stalled_stream_ends_the_turn_and_saves_nothing() {
    let faux = Faux::start(Mode::StallBody).await;
    let rig = Rig::with_http(&faux, None, true, quick_client()).await;
    let thread = rig.new_thread().await;

    let message = failed_turn(&rig, &thread).await;
    assert!(
        message.contains("sent nothing for 200 ms; no reply was saved"),
        "{message}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_error_with_a_stalled_body_still_ends_with_its_status() {
    let faux = Faux::start(Mode::StallErrorBody).await;
    let rig = Rig::with_http(&faux, None, true, quick_client()).await;
    let thread = rig.new_thread().await;

    let message = failed_turn(&rig, &thread).await;
    assert!(message.contains("answered 401"), "{message}");
    // The busy guard was released: the thread takes another turn.
    let (status, _) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listing_that_never_ends_stops_after_five_pages() {
    let faux = Faux::start(Mode::ListForever).await;
    let rig = Rig::new(&faux, None, true).await;

    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(faux.requests().len(), 5);
    let listing: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(listing["models"].as_array().unwrap().len(), 5);
    let sent = receipts(&rig.root.0.join("vault"));
    assert_eq!(sent.len(), 5, "one receipt for each page");
    for (receipt, request) in sent.iter().zip(faux.requests()) {
        assert_eq!(receipt["kind"], "models.list");
        assert_eq!(receipt["meta"]["leavesDevice"], true);
        let path = receipt["meta"]["path"].as_str().unwrap();
        assert_eq!(request.target, format!("/v1{path}"));
    }
}

/// The person has just typed the key: they hear what the provider says of it,
/// and the key stays, since it may still be good for chat.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_key_is_told_in_the_providers_words_and_kept() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, false).await;
    let wrong = Secret::parse("sk-synthetic-wrong").unwrap();
    june_daemon::key::save(rig.secrets.as_ref(), "anthropic", &wrong).unwrap();

    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 502, "{body}");
    let said = "Anthropic refused to list its models for this key: bad key or version";
    assert!(body.contains(said), "{body}");
    assert_eq!(faux.requests().len(), 1);
    assert_eq!(receipts(&rig.root.0.join("vault")).len(), 1);
    let kept = june_daemon::key::read(rig.secrets.as_ref(), "anthropic").unwrap();
    assert!(kept.is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_repeated_cursor_ends_the_listing() {
    let faux = Faux::start(Mode::ListRepeat).await;
    let rig = Rig::new(&faux, None, true).await;

    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 200, "{body}");
    let requests = faux.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].target, "/v1/models?limit=1000&after_id=same");
}
