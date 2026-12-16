use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod console;
mod events;
mod lock;
mod tasks;

use june_daemon::net::HttpClient;
use june_daemon::secrets::MemorySecrets;
use june_daemon::{RunningServer, ServerOptions, start};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const TOKEN: &str = "test-token-0123456789";
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "june-rust-server-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Restores a directory's mode on drop so a failing assertion in a test that
/// made a directory read-only cannot leave it unremovable.
#[cfg(unix)]
struct RestoreMode(PathBuf, u32);

#[cfg(unix)]
impl Drop for RestoreMode {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(self.1));
    }
}

struct Fixture {
    _root: TempDir,
    static_dir: PathBuf,
    home: PathBuf,
    config_dir: PathBuf,
    server: Option<RunningServer>,
}

impl Fixture {
    async fn new(serve_static: bool) -> Self {
        let root = TempDir::new();
        let static_dir = root.path.join("static");
        std::fs::create_dir_all(&static_dir).unwrap();
        std::fs::write(
            static_dir.join("index.html"),
            "<!doctype html><title>June</title><script>window.boot=1</script>",
        )
        .unwrap();
        std::fs::write(root.path.join("secret.txt"), "outside the static folder").unwrap();
        let home = root.path.join("home");
        let config_dir = root.path.join("config");
        let server = start(ServerOptions {
            token: TOKEN.to_string(),
            static_dir: serve_static.then(|| static_dir.clone()),
            config_dir: config_dir.clone(),
            home: home.clone(),
            version: "test".to_string(),
            port: 0,
            ollama_url: None,
            secrets: Arc::new(MemorySecrets::new()),
            http: HttpClient::new(),
            presets: None,
        })
        .await
        .unwrap();
        Self {
            _root: root,
            static_dir,
            home,
            config_dir,
            server: Some(server),
        }
    }

    fn port(&self) -> u16 {
        self.server.as_ref().unwrap().port
    }

    async fn restart(&mut self, serve_static: bool) {
        if let Some(server) = self.server.take() {
            server.close().await;
        }
        self.server = Some(
            start(ServerOptions {
                token: TOKEN.to_string(),
                static_dir: serve_static.then(|| self.static_dir.clone()),
                config_dir: self.config_dir.clone(),
                home: self.home.clone(),
                version: "test".to_string(),
                port: 0,
                ollama_url: None,
                secrets: Arc::new(MemorySecrets::new()),
                http: HttpClient::new(),
                presets: None,
            })
            .await
            .unwrap(),
        );
    }
}

struct HttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: String,
    reset: bool,
}

fn parse_response(bytes: &[u8]) -> HttpResponse {
    let text = String::from_utf8_lossy(bytes);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|status| status.parse().ok())
        .unwrap_or(0);
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    HttpResponse {
        status,
        headers,
        body: body.to_string(),
        reset: false,
    }
}

async fn call(
    port: u16,
    path: &str,
    method: &str,
    token: Option<&str>,
    host: Option<&str>,
    body: Option<&str>,
) -> HttpResponse {
    let stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("connect to loopback");
    let (mut reader, mut writer) = stream.into_split();
    let host = host
        .map(str::to_owned)
        .unwrap_or_else(|| format!("127.0.0.1:{port}"));
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    if let Some(token) = token {
        request.push_str(&format!("x-june-token: {token}\r\n"));
    }
    if let Some(body) = body {
        request.push_str(&format!(
            "content-type: application/json\r\ncontent-length: {}\r\n",
            body.len()
        ));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    let bytes = request.into_bytes();
    let writer_task = tokio::spawn(async move {
        let _ = writer.write_all(&bytes).await;
        std::future::pending::<()>().await;
    });
    let mut response = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(10), reader.read_to_end(&mut response))
        .await
        .expect("response timed out");
    writer_task.abort();
    let reset = match read {
        Ok(_) => false,
        // Windows reports the same early close as an abort (os error 10053).
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
            ) =>
        {
            true
        }
        Err(error) => panic!("read response: {error}"),
    };
    let mut parsed = parse_response(&response);
    parsed.reset = reset;
    parsed
}

async fn get(port: u16, path: &str) -> HttpResponse {
    call(port, path, "GET", Some(TOKEN), None, None).await
}

async fn get_without_token(port: u16, path: &str) -> HttpResponse {
    call(port, path, "GET", None, None, None).await
}

async fn post(port: u16, path: &str, body: &str) -> HttpResponse {
    call(port, path, "POST", Some(TOKEN), None, Some(body)).await
}

async fn post_to(port: u16, host: &str, path: &str, body: &str) -> HttpResponse {
    call(port, path, "POST", Some(TOKEN), Some(host), Some(body)).await
}

#[cfg(unix)] // used only by the unix-only write-failure test
fn find_markdown(dir: &std::path::Path) -> PathBuf {
    let mut files = Vec::new();
    collect_markdown(dir, &mut files);
    files.sort();
    files.into_iter().next().expect("a thread markdown file")
}

#[cfg(unix)]
fn collect_markdown(dir: &std::path::Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_markdown(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "md") {
            files.push(path);
        }
    }
}

fn json(response: &HttpResponse) -> Value {
    serde_json::from_str(&response.body).expect("JSON body")
}

struct CapturedRequest {
    body: Value,
}

async fn fake_provider_echo() -> (
    String,
    Arc<AtomicBool>,
    tokio::task::JoinHandle<CapturedRequest>,
) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let called = Arc::new(AtomicBool::new(false));
    let called_flag = called.clone();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        called_flag.store(true, Ordering::SeqCst);
        let body = read_http_request(&mut socket).await;
        let echo = body["messages"]
            .as_array()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("")
            .to_owned();
        let sse = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi \"}}}}]}}\n\n\
data: {{\"choices\":[{{\"delta\":{{\"content\":\"{echo}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":3,\"completion_tokens\":2}}}}\n\n\
data: [DONE]\n\n"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            sse.len(),
            sse
        );
        let _ = socket.write_all(response.as_bytes()).await;
        CapturedRequest { body }
    });
    (format!("http://127.0.0.1:{port}/v1"), called, handle)
}

async fn fake_provider_drop_after_headers() -> (String, tokio::task::JoinHandle<CapturedRequest>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let body = read_http_request(&mut socket).await;
        // Headers say SSE but body ends before completion.
        let partial = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            partial.len(),
            partial
        );
        let _ = socket.write_all(response.as_bytes()).await;
        // drop socket => EOF before [DONE]/finish_reason
        CapturedRequest { body }
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

struct ScriptedTurn {
    chunks: Vec<String>,
    complete: bool,
}

/// A local OpenAI-compatible provider that serves one scripted reply per
/// connection and hands back every request body it received, in order.
async fn fake_provider_scripted(
    turns: Vec<ScriptedTurn>,
) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        let mut seen = Vec::new();
        for turn in turns {
            let (mut socket, _) = listener.accept().await.unwrap();
            seen.push(read_http_request(&mut socket).await);
            let mut sse = String::new();
            for chunk in &turn.chunks {
                let payload = serde_json::json!({ "choices": [{ "delta": { "content": chunk } }] });
                sse.push_str(&format!("data: {payload}\n\n"));
            }
            if turn.complete {
                let payload = serde_json::json!({
                    "choices": [{ "delta": {}, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 3, "completion_tokens": 2 }
                });
                sse.push_str(&format!("data: {payload}\n\n"));
                sse.push_str("data: [DONE]\n\n");
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = socket.write_all(response.as_bytes()).await;
        }
        seen
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

struct ProviderFixture {
    _root: TempDir,
    vault: PathBuf,
    server: RunningServer,
}

impl ProviderFixture {
    async fn new(provider_url: String) -> Self {
        let root = TempDir::new();
        let static_dir = root.path.join("static");
        std::fs::create_dir_all(&static_dir).unwrap();
        std::fs::write(
            static_dir.join("index.html"),
            "<!doctype html><title>June</title>",
        )
        .unwrap();
        let vault = root.path.join("vault");
        std::fs::create_dir_all(&vault).unwrap();
        let server = start(ServerOptions {
            token: TOKEN.to_string(),
            static_dir: Some(static_dir),
            config_dir: root.path.join("config"),
            home: root.path.join("home"),
            version: "test".to_string(),
            port: 0,
            ollama_url: Some(provider_url),
            secrets: Arc::new(MemorySecrets::new()),
            http: HttpClient::new(),
            presets: None,
        })
        .await
        .unwrap();
        Self {
            _root: root,
            vault,
            server,
        }
    }

    fn port(&self) -> u16 {
        self.server.port
    }

    async fn open_vault(&self) -> u16 {
        let port = self.port();
        let open = post(
            port,
            "/api/vault/open",
            &serde_json::json!({ "path": self.vault.to_string_lossy() }).to_string(),
        )
        .await;
        assert_eq!(open.status, 200, "{}", open.body);
        port
    }

    async fn new_thread(&self) -> String {
        let created = post(self.port(), "/api/threads", r#"{"title":"Vector"}"#).await;
        assert_eq!(created.status, 201, "{}", created.body);
        json(&created)["id"].as_str().unwrap().to_owned()
    }

    async fn turn(&self, thread: &str, model: &str, text: &str) -> HttpResponse {
        let port = self.port();
        let host = format!("127.0.0.1:{port}");
        let body = serde_json::json!({ "route": "ollama", "model": model, "text": text });
        post_to(
            port,
            &host,
            &format!("/api/threads/{thread}/turns"),
            &body.to_string(),
        )
        .await
    }
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> Value {
    let mut buf = vec![0u8; 64 * 1024];
    let mut read = 0usize;
    loop {
        let n = socket.read(&mut buf[read..]).await.unwrap();
        if n == 0 {
            break;
        }
        read += n;
        if buf[..read].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if read == buf.len() {
            buf.resize(buf.len() * 2, 0);
        }
    }
    let req = String::from_utf8_lossy(&buf[..read]).to_string();
    let body_start = req.find("\r\n\r\n").map(|i| i + 4).unwrap_or(read);
    let header = &req[..body_start];
    let content_len: usize = header
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    let mut body = buf[body_start..read].to_vec();
    while body.len() < content_len {
        let n = socket.read(&mut buf).await.unwrap();
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    serde_json::from_slice(&body[..content_len.min(body.len())]).unwrap_or(Value::Null)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_is_public_and_says_nothing_private() {
    let fixture = Fixture::new(true).await;
    let response = get_without_token(fixture.port(), "/api/health").await;
    assert_eq!(response.status, 200);
    assert_eq!(
        json(&response),
        serde_json::json!({ "ok": true, "name": "june", "version": "test" })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn api_needs_the_launch_token() {
    let fixture = Fixture::new(true).await;
    assert_eq!(
        get_without_token(fixture.port(), "/api/vault").await.status,
        401
    );
    assert_eq!(
        call(
            fixture.port(),
            "/api/vault",
            "GET",
            Some("wrong"),
            None,
            None
        )
        .await
        .status,
        401
    );
    assert_eq!(get(fixture.port(), "/api/vault").await.status, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreign_host_is_refused() {
    let fixture = Fixture::new(true).await;
    assert_eq!(
        call(
            fixture.port(),
            "/api/vault",
            "GET",
            Some(TOKEN),
            Some("evil.example:80"),
            None
        )
        .await
        .status,
        403
    );
    assert_eq!(
        call(fixture.port(), "/", "GET", None, Some("evil.example"), None)
            .await
            .status,
        403
    );
    let localhost = format!("localhost:{}", fixture.port());
    assert_eq!(
        call(
            fixture.port(),
            "/api/health",
            "GET",
            None,
            Some(&localhost),
            None
        )
        .await
        .status,
        200
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn security_headers_and_inline_script_hash() {
    let fixture = Fixture::new(true).await;
    let response = get_without_token(fixture.port(), "/").await;
    assert_eq!(response.status, 200);
    assert!(!response.headers.contains_key("access-control-allow-origin"));
    let csp = response
        .headers
        .get("content-security-policy")
        .expect("CSP header");
    assert!(csp.contains("frame-ancestors 'none'"));
    assert!(csp.contains("'sha256-jajxeYVIwRnpYeIdQAnrCVaykHVFfL+sKIgsbVjP93M='"));
    let script_src = csp.split("script-src").nth(1).unwrap_or("");
    let script_src = script_src.split(';').next().unwrap_or("");
    assert!(!script_src.contains("unsafe-inline"));
    assert_eq!(
        response
            .headers
            .get("x-content-type-options")
            .map(String::as_str),
        Some("nosniff")
    );
    assert_eq!(
        response.headers.get("referrer-policy").map(String::as_str),
        Some("no-referrer")
    );
    assert_eq!(
        response.headers.get("cache-control").map(String::as_str),
        Some("no-store")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn static_ui_routes_and_traversal() {
    let fixture = Fixture::new(true).await;
    for path in ["/", "/chat", "/settings/models"] {
        let response = get_without_token(fixture.port(), path).await;
        assert_eq!(response.status, 200, "path {path}");
        assert!(
            response
                .headers
                .get("content-type")
                .is_some_and(|value| value.contains("text/html"))
        );
        assert!(response.body.contains("<title>June</title>"));
    }
    for path in [
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/static/../../secret.txt",
        "/%zz",
    ] {
        let response = get_without_token(fixture.port(), path).await;
        assert_eq!(response.status, 404, "path {path}");
        assert!(!response.body.contains("outside the static folder"));
    }
    let head = call(fixture.port(), "/", "HEAD", None, None, None).await;
    let length = std::fs::read(fixture.static_dir.join("index.html"))
        .unwrap()
        .len()
        .to_string();
    assert_eq!(head.status, 200);
    assert_eq!(head.body, "");
    assert_eq!(
        head.headers.get("content-length").map(String::as_str),
        Some(length.as_str())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_api_is_json_not_the_page() {
    let fixture = Fixture::new(true).await;
    let response = get(fixture.port(), "/api/nope").await;
    assert_eq!(response.status, 404);
    assert_eq!(json(&response), serde_json::json!({ "error": "not found" }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vault_opens_remembers_and_validates() {
    let mut fixture = Fixture::new(false).await;
    let port = fixture.port();
    let initial = json(&get(port, "/api/vault").await);
    assert_eq!(initial["path"], Value::Null);
    assert_eq!(
        initial["defaultPath"],
        serde_json::json!(fixture.home.join("June").to_string_lossy())
    );

    let relative = post(port, "/api/vault/open", r#"{"path":"June"}"#).await;
    assert_eq!(relative.status, 400);

    let file_path = fixture._root.path.join("secret.txt");
    let file_body = serde_json::json!({ "path": file_path.to_string_lossy() }).to_string();
    let file = post(port, "/api/vault/open", &file_body).await;
    assert_eq!(file.status, 400);
    assert!(
        json(&file)["error"]
            .as_str()
            .unwrap()
            .contains("not a folder")
    );

    let opened = post(port, "/api/vault/open", r#"{"path":"~/June"}"#).await;
    assert_eq!(opened.status, 200);
    let vault_path = fixture.home.join("June");
    assert_eq!(
        json(&opened)["path"],
        serde_json::json!(vault_path.to_string_lossy())
    );
    let saved: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture.config_dir.join("config.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        saved,
        serde_json::json!({ "vault": vault_path.to_string_lossy() })
    );

    fixture.restart(false).await;
    let restarted = json(&get(fixture.port(), "/api/vault").await);
    assert_eq!(
        restarted["path"],
        serde_json::json!(vault_path.to_string_lossy())
    );

    let not_json = post(fixture.port(), "/api/vault/open", "{not json").await;
    assert_eq!(not_json.status, 400);
    assert_eq!(
        json(&not_json),
        serde_json::json!({ "error": "body is not JSON" })
    );

    let oversized = format!(r#"{{"path":"{}"}}"#, "x".repeat(2_000_000));
    let response = post(fixture.port(), "/api/vault/open", &oversized).await;
    if !response.reset {
        assert_eq!(response.status, 413);
        assert_eq!(
            json(&response),
            serde_json::json!({ "error": "request body too large" })
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn thread_endpoints_need_an_open_vault() {
    let fixture = Fixture::new(false).await;
    let list = get(fixture.port(), "/api/threads").await;
    assert_eq!(list.status, 409);
    assert_eq!(
        json(&list),
        serde_json::json!({ "error": "open a vault first" })
    );
    let detail = get(fixture.port(), "/api/threads/th_01JD3K9V2Q8XN4M6P0R7S5T1WB").await;
    assert_eq!(detail.status, 409);
}

fn parse_sse_frames(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|chunk| {
            let line = chunk.lines().find(|l| l.starts_with("data: "))?;
            let data = line.strip_prefix("data: ")?;
            serde_json::from_str(data).ok()
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn turn_streams_and_persists_only_after_saved() {
    let (provider_url, _called, provider) = fake_provider_echo().await;
    let root = TempDir::new();
    let static_dir = root.path.join("static");
    std::fs::create_dir_all(&static_dir).unwrap();
    std::fs::write(
        static_dir.join("index.html"),
        "<!doctype html><title>June</title>",
    )
    .unwrap();
    let home = root.path.join("home");
    let config_dir = root.path.join("config");
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let server = start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: Some(static_dir),
        config_dir: config_dir.clone(),
        home,
        version: "test".to_string(),
        port: 0,
        ollama_url: Some(provider_url),
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
    })
    .await
    .unwrap();
    let port = server.port;

    let open = post(
        port,
        "/api/vault/open",
        &serde_json::json!({ "path": vault.to_string_lossy() }).to_string(),
    )
    .await;
    assert_eq!(open.status, 200, "{}", open.body);

    let created = post(port, "/api/threads", r#"{"title":"Test"}"#).await;
    assert_eq!(created.status, 201, "{}", created.body);
    let thread: Value = json(&created);
    let id = thread["id"].as_str().unwrap().to_string();

    let host = format!("127.0.0.1:{port}");
    let turn = post_to(
        port,
        &host,
        &format!("/api/threads/{id}/turns"),
        r#"{"route":"ollama","model":"fake","text":"hello"}"#,
    )
    .await;
    assert_eq!(turn.status, 200, "{}", turn.body);
    let frames = parse_sse_frames(&turn.body);
    assert!(!frames.is_empty(), "no frames: {}", turn.body);
    assert_eq!(frames.first().unwrap()["type"], "label");
    assert_eq!(frames.last().unwrap()["type"], "done");
    let saved = frames
        .iter()
        .find(|f| f["type"] == "saved")
        .expect("saved frame");
    assert_eq!(saved["threadId"], id);
    assert!(saved["receipt"].as_u64().unwrap() >= 1);
    let label = &frames[0]["label"];
    assert_eq!(label["route"]["id"], "ollama");
    assert_eq!(label["model"], "fake");
    assert_eq!(
        label["parts"].as_array().unwrap().last().unwrap()["kind"],
        "draft"
    );

    let detail = get(port, &format!("/api/threads/{id}")).await;
    assert_eq!(detail.status, 200);
    let detail = json(&detail);
    let turns = detail["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0]["role"], "user");
    assert_eq!(turns[0]["text"], "hello");
    assert_eq!(turns[1]["role"], "assistant");
    assert_eq!(turns[1]["text"], "hi hello");
    assert_eq!(turns[1]["model"], "fake");
    assert_eq!(turns[1]["receipt"], saved["receipt"]);

    let receipts = get(port, "/api/receipts").await;
    assert_eq!(receipts.status, 200);
    let receipts = json(&receipts);
    let arr = receipts.as_array().unwrap();
    assert!(
        arr.iter()
            .any(|r| r["kind"] == "send" && r["seq"] == saved["receipt"])
    );

    // The label named exactly what the provider actually received, and the
    // assistant turn exists only because the reply reached `saved`.
    let request = provider.await.unwrap();
    assert_eq!(request.body["model"], "fake");
    assert_eq!(
        request.body["messages"],
        serde_json::json!([{ "role": "user", "content": "hello" }])
    );

    server.close().await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receipt_write_failure_makes_zero_provider_calls() {
    let (provider_url, _called, provider) = fake_provider_echo().await;
    let root = TempDir::new();
    let static_dir = root.path.join("static");
    std::fs::create_dir_all(&static_dir).unwrap();
    std::fs::write(
        static_dir.join("index.html"),
        "<!doctype html><title>June</title>",
    )
    .unwrap();
    let home = root.path.join("home");
    let config_dir = root.path.join("config");
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let server = start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: Some(static_dir),
        config_dir: config_dir.clone(),
        home,
        version: "test".to_string(),
        port: 0,
        ollama_url: Some(provider_url),
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
    })
    .await
    .unwrap();
    let port = server.port;

    assert_eq!(
        post(
            port,
            "/api/vault/open",
            &serde_json::json!({ "path": vault.to_string_lossy() }).to_string()
        )
        .await
        .status,
        200
    );
    let created = post(port, "/api/threads", r#"{"title":"Test"}"#).await;
    let id = json(&created)["id"].as_str().unwrap().to_string();

    // Block receipt creation: receipts path exists as a file, so create_dir_all fails.
    std::fs::write(vault.join("receipts"), "not a dir").unwrap();

    let host = format!("127.0.0.1:{port}");
    let turn = post_to(
        port,
        &host,
        &format!("/api/threads/{id}/turns"),
        r#"{"route":"ollama","model":"fake","text":"hello"}"#,
    )
    .await;
    assert_eq!(turn.status, 200, "{}", turn.body);
    let frames = parse_sse_frames(&turn.body);
    assert_eq!(frames.first().unwrap()["type"], "label");
    let err = frames
        .iter()
        .find(|f| f["type"] == "error")
        .expect("error frame");
    assert_eq!(err["stage"], "receipt");
    assert!(frames.iter().all(|f| f["type"] != "saved"));
    assert_eq!(frames.last().unwrap()["type"], "done");

    // Preflight failure means no provider contact and no user turn written. The
    // fake provider task only finishes after accepting a connection, so a still
    // pending task proves the provider was never reached.
    assert!(
        !provider.is_finished(),
        "provider must not be called when receipt write fails"
    );
    let detail = json(&get(port, &format!("/api/threads/{id}")).await);
    assert_eq!(detail["turns"].as_array().unwrap().len(), 0);

    server.close().await;
    provider.abort();
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn user_turn_write_failure_makes_zero_provider_calls() {
    let (provider_url, _called, provider) = fake_provider_echo().await;
    let root = TempDir::new();
    let static_dir = root.path.join("static");
    std::fs::create_dir_all(&static_dir).unwrap();
    std::fs::write(
        static_dir.join("index.html"),
        "<!doctype html><title>June</title>",
    )
    .unwrap();
    let home = root.path.join("home");
    let config_dir = root.path.join("config");
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let server = start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: Some(static_dir),
        config_dir: config_dir.clone(),
        home,
        version: "test".to_string(),
        port: 0,
        ollama_url: Some(provider_url),
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
    })
    .await
    .unwrap();
    let port = server.port;

    assert_eq!(
        post(
            port,
            "/api/vault/open",
            &serde_json::json!({ "path": vault.to_string_lossy() }).to_string()
        )
        .await
        .status,
        200
    );
    let created = post(port, "/api/threads", r#"{"title":"Test"}"#).await;
    let id = json(&created)["id"].as_str().unwrap().to_string();
    let thread_file = find_markdown(&vault.join("threads"));
    let thread_dir = thread_file.parent().unwrap().to_path_buf();

    // Receipt dir remains writable; thread dir becomes read-only so the user-turn
    // temp file cannot be created. This happens after receipt append.
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&thread_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let _restore = RestoreMode(thread_dir.clone(), 0o755);

    let host = format!("127.0.0.1:{port}");
    let turn = post_to(
        port,
        &host,
        &format!("/api/threads/{id}/turns"),
        r#"{"route":"ollama","model":"fake","text":"hello"}"#,
    )
    .await;
    assert_eq!(turn.status, 200, "{}", turn.body);
    let frames = parse_sse_frames(&turn.body);
    assert_eq!(frames.first().unwrap()["type"], "label");
    let err = frames
        .iter()
        .find(|f| f["type"] == "error")
        .expect("error frame");
    assert_eq!(err["stage"], "save");
    assert!(frames.iter().all(|f| f["type"] != "saved"));
    assert_eq!(frames.last().unwrap()["type"], "done");

    assert!(
        !provider.is_finished(),
        "provider must not be called when user turn cannot be saved"
    );

    // restore perms so the assertions below and TempDir cleanup are unaffected
    std::fs::set_permissions(&thread_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

    // The preflight receipt exists, and the aborted outcome is recorded rather
    // than leaving an ambiguous "send" in the audit trail.
    let receipts = json(&get(port, "/api/receipts").await);
    let receipts = receipts.as_array().unwrap();
    let preflight = receipts
        .iter()
        .find(|r| r["kind"] == "send")
        .expect("preflight receipt");
    let aborted = receipts
        .iter()
        .find(|r| r["kind"] == "send-aborted")
        .expect("aborted outcome receipt");
    assert_eq!(aborted["meta"]["preflightReceipt"], preflight["seq"]);
    assert_eq!(aborted["meta"]["reason"], "user-turn-write-failed");
    assert_eq!(aborted["meta"]["attemptedTurn"], "m1");
    // The abort targets the thread, not the turn id a retry will reuse.
    assert_eq!(aborted["targets"], serde_json::json!([id]));
    let detail = json(&get(port, &format!("/api/threads/{id}")).await);
    assert_eq!(detail["turns"].as_array().unwrap().len(), 0);

    server.close().await;
    provider.abort();
}

const TURN_VECTOR: &str = include_str!("../../../../tests/fixtures/turn-lifecycle.json");

fn strings(value: &Value, key: &str) -> Vec<String> {
    value[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap().to_owned())
        .collect()
}

fn frame_types(frames: &[Value]) -> Vec<String> {
    frames
        .iter()
        .map(|frame| frame["type"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn turn_lifecycle_matches_the_shared_vector() {
    let cases: Value = serde_json::from_str(TURN_VECTOR).unwrap();
    for case in cases.as_array().unwrap() {
        let model = case["model"].as_str().unwrap();
        let turns = case["turns"].as_array().unwrap();
        let scripts: Vec<ScriptedTurn> = turns
            .iter()
            .map(|turn| ScriptedTurn {
                chunks: strings(turn, "replyChunks"),
                complete: turn["complete"].as_bool().unwrap(),
            })
            .collect();
        let (provider_url, provider) = fake_provider_scripted(scripts).await;
        let fixture = ProviderFixture::new(provider_url).await;
        let port = fixture.open_vault().await;
        let id = fixture.new_thread().await;

        for turn in turns {
            let text = turn["text"].as_str().unwrap();
            let response = fixture.turn(&id, model, text).await;
            assert_eq!(response.status, 200, "{}", response.body);
            let frames = parse_sse_frames(&response.body);
            assert_eq!(
                frame_types(&frames),
                strings(turn, "frames"),
                "case {} turn {text}",
                case["name"]
            );

            let streamed: String = frames
                .iter()
                .filter(|frame| frame["type"] == "text")
                .filter_map(|frame| frame["text"].as_str())
                .collect();
            assert_eq!(streamed, strings(turn, "replyChunks").join(""));
        }

        let seen = tokio::time::timeout(Duration::from_secs(10), provider)
            .await
            .expect("the provider served every scripted turn")
            .unwrap();
        assert_eq!(seen.len(), turns.len(), "one provider call per turn");
        for (request, turn) in seen.iter().zip(turns) {
            assert_eq!(request["model"], case["model"]);
            assert_eq!(request["messages"], turn["messages"]);
        }

        let detail = json(&get(port, &format!("/api/threads/{id}")).await);
        let stored = detail["turns"].as_array().unwrap();
        for turn in turns {
            let text = turn["text"].as_str().unwrap();
            let reply = strings(turn, "replyChunks").join("");
            let index = stored
                .iter()
                .position(|stored| stored["role"] == "user" && stored["text"] == text)
                .unwrap_or_else(|| panic!("no user turn for {text}"));
            let next = stored.get(index + 1);
            if turn["complete"].as_bool().unwrap() {
                let reply_turn = next.expect("a saved reply");
                assert_eq!(reply_turn["role"], "assistant");
                assert_eq!(reply_turn["text"], reply);
            } else {
                assert!(
                    next.is_none_or(|next| next["role"] != "assistant"),
                    "an interrupted reply must not be saved"
                );
            }
        }

        fixture.server.close().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupted_stream_keeps_user_turn_and_no_saved_reply() {
    let (provider_url, provider) = fake_provider_drop_after_headers().await;
    let root = TempDir::new();
    let static_dir = root.path.join("static");
    std::fs::create_dir_all(&static_dir).unwrap();
    std::fs::write(
        static_dir.join("index.html"),
        "<!doctype html><title>June</title>",
    )
    .unwrap();
    let home = root.path.join("home");
    let config_dir = root.path.join("config");
    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    let server = start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: Some(static_dir),
        config_dir: config_dir.clone(),
        home,
        version: "test".to_string(),
        port: 0,
        ollama_url: Some(provider_url),
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
    })
    .await
    .unwrap();
    let port = server.port;

    assert_eq!(
        post(
            port,
            "/api/vault/open",
            &serde_json::json!({ "path": vault.to_string_lossy() }).to_string()
        )
        .await
        .status,
        200
    );
    let created = post(port, "/api/threads", r#"{"title":"Test"}"#).await;
    let id = json(&created)["id"].as_str().unwrap().to_string();
    let host = format!("127.0.0.1:{port}");
    let turn = post_to(
        port,
        &host,
        &format!("/api/threads/{id}/turns"),
        r#"{"route":"ollama","model":"fake","text":"hello"}"#,
    )
    .await;
    assert_eq!(turn.status, 200, "{}", turn.body);
    let frames = parse_sse_frames(&turn.body);
    assert_eq!(frames.first().unwrap()["type"], "label");
    assert!(
        frames.iter().any(|f| f["type"] == "error"),
        "frames: {frames:?}"
    );
    assert!(
        frames.iter().all(|f| f["type"] != "saved"),
        "must not save on incomplete stream"
    );
    assert_eq!(frames.last().unwrap()["type"], "done");

    let detail = json(&get(port, &format!("/api/threads/{id}")).await);
    let turns = detail["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 1, "only the durable user turn remains");
    assert_eq!(turns[0]["role"], "user");
    assert_eq!(turns[0]["text"], "hello");

    let seen = provider.await.unwrap();
    assert_eq!(
        seen.body["messages"].as_array().unwrap().last().unwrap()["content"],
        "hello"
    );
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn threads_list_and_detail_match_the_reference() {
    let fixture = Fixture::new(false).await;
    let port = fixture.port();
    assert_eq!(
        post(port, "/api/vault/open", r#"{"path":"~/June"}"#)
            .await
            .status,
        200
    );
    let threads = fixture
        .home
        .join("June")
        .join("threads")
        .join("2026")
        .join("09");
    std::fs::create_dir_all(&threads).unwrap();
    std::fs::write(
        threads.join("thread-5t1wb.md"),
        include_str!("../../../../tests/fixtures/legacy-thread.md"),
    )
    .unwrap();

    let list = get(port, "/api/threads").await;
    assert_eq!(list.status, 200);
    let items = json(&list);
    let items = items.as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["id"], "th_01JD3K9V2Q8XN4M6P0R7S5T1WB");
    assert_eq!(items[0]["title"], "Café de printemps");
    assert_eq!(items[0]["source"], "claude-export");
    assert_eq!(items[0]["started"], "2026-09-02T18:04:11.123456Z");
    assert_eq!(items[0]["updated"], "2026-09-03T18:04:11Z");
    assert_eq!(items[0]["parent"], "th_01JC9K9V2Q8XN4M6P0R7S5T1WB#m7");
    assert_eq!(items[0]["lane"], "spring");
    assert_eq!(items[0]["turns"], serde_json::json!(3));
    assert_eq!(items[0]["activity"], "2026-09-03T18:04:11Z");
    assert!(items[0].get("match").is_none());
    assert!(items[0].get("path").is_none());

    let detail = get(port, "/api/threads/th_01JD3K9V2Q8XN4M6P0R7S5T1WB").await;
    assert_eq!(detail.status, 200);
    let detail = json(&detail);
    assert_eq!(detail["id"], "th_01JD3K9V2Q8XN4M6P0R7S5T1WB");
    assert!(detail.get("activity").is_none());
    let turns = detail["turns"].as_array().unwrap();
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[0]["role"], "user");
    assert_eq!(turns[1]["role"], "assistant");
    assert_eq!(turns[1]["model"], "fixture-->model");
    assert_eq!(turns[1]["receipt"], serde_json::json!(12));
    assert_eq!(turns[2]["role"], "tool");

    let missing = get(port, "/api/threads/th_01JD3K9V2Q8XN4M6P0R7S5T1WX").await;
    assert_eq!(missing.status, 404);
    assert_eq!(
        json(&missing),
        serde_json::json!({ "error": "no such thread" })
    );
}
