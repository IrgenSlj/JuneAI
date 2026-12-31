use super::*;

pub(super) struct CapturedRequest {
    pub(super) body: Value,
}

pub(super) async fn fake_provider_echo() -> (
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

pub(super) async fn fake_provider_drop_after_headers()
-> (String, tokio::task::JoinHandle<CapturedRequest>) {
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

/// A model that calls `tool` with `arguments` for each message and, once it
/// has the answer, says "Fine.".
pub(super) async fn model(
    tool: &'static str,
    arguments: Value,
) -> (String, Arc<std::sync::Mutex<Vec<Value>>>) {
    let once = move |last: &Value| (last["role"] != "tool").then(|| arguments.clone());
    model_that(tool, once).await
}

/// The same for a model that calls `tool`, where it is offered, with what
/// `calls` has for the last message.
pub(super) async fn model_that(
    tool: &'static str,
    calls: impl Fn(&Value) -> Option<Value> + Send + 'static,
) -> (String, Arc<std::sync::Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
    let told = Arc::clone(&asked);
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_http_request(&mut socket).await;
            let offered = request["tools"].to_string().contains(tool);
            let last = request["messages"].as_array().and_then(|all| all.last());
            let (delta, reason) = match last.filter(|_| offered).and_then(&calls) {
                Some(arguments) => {
                    let function =
                        serde_json::json!({"name": tool, "arguments": arguments.to_string()});
                    let call = serde_json::json!({"index": 0, "id": "c1", "type": "function",
                        "function": function});
                    (serde_json::json!({ "tool_calls": [call] }), "tool_calls")
                }
                None => (serde_json::json!({"content": "Fine."}), "stop"),
            };
            told.lock().unwrap().push(request);
            let said = serde_json::json!({"choices": [{"delta": delta}]});
            let end = serde_json::json!({"choices": [{"delta": {}, "finish_reason": reason}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
            let sse = format!("data: {said}\n\ndata: {end}\n\ndata: [DONE]\n\n");
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close";
            let whole = format!("{head}\r\nContent-Length: {}\r\n\r\n{sse}", sse.len());
            let _ = socket.write_all(whole.as_bytes()).await;
        }
    });
    (url, asked)
}

pub(super) struct ScriptedTurn {
    pub(super) chunks: Vec<String>,
    pub(super) complete: bool,
}

/// A local OpenAI-compatible provider that serves one scripted reply per
/// connection and hands back every request body it received, in order.
pub(super) async fn fake_provider_scripted(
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

pub(super) struct ProviderFixture {
    pub(super) _root: TempDir,
    pub(super) vault: PathBuf,
    pub(super) server: RunningServer,
}

impl ProviderFixture {
    pub(super) async fn new(provider_url: String) -> Self {
        Self::with_catalog(provider_url, Default::default()).await
    }

    pub(super) async fn with_catalog(provider_url: String, catalog: Arc<Catalog>) -> Self {
        Self::with_presets(chats_at(&provider_url), catalog).await
    }

    pub(super) async fn with_presets(
        presets: Vec<june_daemon::providers::Preset>,
        catalog: Arc<Catalog>,
    ) -> Self {
        Self::on(june_daemon::computer::Facts::default(), presets, catalog).await
    }

    /// June on this `computer`.
    pub(super) async fn on(
        computer: impl june_daemon::computer::Computer + 'static,
        presets: Vec<june_daemon::providers::Preset>,
        catalog: Arc<Catalog>,
    ) -> Self {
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
        let server = Self::start(&root.path, computer, presets, catalog).await;
        Self {
            _root: root,
            vault,
            server,
        }
    }

    /// June closed and started again, with the model at `provider_url`.
    pub(super) async fn restarted(self, provider_url: &str, catalog: Arc<Catalog>) -> Self {
        self.server.close().await;
        let computer = june_daemon::computer::Facts::default();
        let presets = chats_at(provider_url);
        let server = Self::start(&self._root.path, computer, presets, catalog).await;
        Self { server, ..self }
    }

    async fn start(
        root: &std::path::Path,
        computer: impl june_daemon::computer::Computer + 'static,
        presets: Vec<june_daemon::providers::Preset>,
        catalog: Arc<Catalog>,
    ) -> RunningServer {
        start(ServerOptions {
            token: TOKEN.to_string(),
            static_dir: Some(root.join("static")),
            config_dir: root.join("config"),
            home: root.join("home"),
            version: "test".to_string(),
            port: 0,
            ollama_url: None,
            secrets: Arc::new(MemorySecrets::new()),
            http: HttpClient::new(),
            presets: Some(presets),
            catalog,
            clock: Arc::new(june_daemon::clock::System),
            computer: Arc::new(computer),
        })
        .await
        .unwrap()
    }

    pub(super) fn port(&self) -> u16 {
        self.server.port
    }

    pub(super) async fn open_vault(&self) -> u16 {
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

    pub(super) async fn new_thread(&self) -> String {
        let created = post(self.port(), "/api/threads", r#"{"title":"Vector"}"#).await;
        assert_eq!(created.status, 201, "{}", created.body);
        json(&created)["id"].as_str().unwrap().to_owned()
    }

    pub(super) async fn turn(&self, thread: &str, model: &str, text: &str) -> HttpResponse {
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

pub(super) async fn read_http_request(socket: &mut tokio::net::TcpStream) -> Value {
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
