use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use june_daemon::{start, RunningServer, ServerOptions};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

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
        Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => true,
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

fn json(response: &HttpResponse) -> Value {
    serde_json::from_str(&response.body).expect("JSON body")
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
    assert!(response
        .headers
        .get("access-control-allow-origin")
        .is_none());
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
        assert!(response
            .headers
            .get("content-type")
            .is_some_and(|value| value.contains("text/html")));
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
    assert!(json(&file)["error"]
        .as_str()
        .unwrap()
        .contains("not a folder"));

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
        include_str!("../../../tests/fixtures/legacy-thread.md"),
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
