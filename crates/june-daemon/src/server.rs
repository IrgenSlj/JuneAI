//! The June daemon. Loopback only, a random port, one origin for UI and API.
//! Every /api route except health needs the per-launch token; a foreign Host
//! header is refused (DNS rebinding); no CORS headers; a strict CSP.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::convert::Infallible;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use http::{HeaderMap, Method, Request, StatusCode};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use june_core::is_thread_id;
use june_runtime::rights;
use percent_encoding::percent_decode_str;
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::{Notify, watch};
use tokio::task::{JoinHandle, JoinSet};

use crate::catalog::Catalog;
use crate::clock::Clock;
use crate::lock::{LockError, VaultLock};
use crate::net::{HttpClient, Io};
use crate::own::{self, reminders};
use crate::providers::Preset;
use crate::secrets::Secrets;
use crate::static_files::StaticFile;
use crate::{
    chat::Chat, config, events, live, news, owner, paths, readiness, receipts, static_files, tasks,
    vault, web,
};

pub struct ServerOptions {
    pub token: String,
    pub static_dir: Option<PathBuf>,
    pub config_dir: PathBuf,
    pub home: PathBuf,
    pub version: String,
    /// 0 picks a free port.
    pub port: u16,
    /// Ollama's base URL when OLLAMA_HOST moved it (loopback only).
    pub ollama_url: Option<String>,
    /// Where keys live: the Keychain, or memory for tests and `--memory-secrets`.
    pub secrets: Arc<dyn Secrets>,
    /// The HTTP client every provider call goes through.
    pub http: HttpClient,
    /// Tests and the sandbox replace the preset table; the CLI never sets it.
    pub presets: Option<Vec<Preset>>,
    /// The tools and checks: June's own from the CLI; tests and the sandbox
    /// supply others.
    pub catalog: Arc<Catalog>,
    /// The clock the routine wake loop reads and sleeps on.
    pub clock: Arc<dyn Clock>,
}

mod wake;

pub struct RunningServer {
    pub port: u16,
    /// The remembered vault when another daemon serves it: this one then
    /// starts with no vault open, and the caller decides whether to go on.
    pub busy_vault: Option<LockError>,
    /// Heard by the listener alone: one notice wakes one waiter.
    shutdown: Arc<Notify>,
    task: Option<JoinHandle<()>>,
    wake: Option<wake::WakeLoop>,
    vault: Arc<vault::VaultState>,
    running: Arc<tasks::Running>,
}

impl RunningServer {
    pub async fn close(mut self) {
        self.shutdown.notify_one();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        if let Some(wake) = self.wake.take() {
            wake.stop().await;
        }
        self.running.stop_all().await;
        self.vault.close();
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
        if let Some(wake) = &self.wake {
            wake.abort();
        }
    }
}

struct App {
    token: String,
    static_dir: Option<PathBuf>,
    config_dir: PathBuf,
    home: PathBuf,
    version: String,
    allowed_hosts: HashSet<String>,
    vault: Arc<vault::VaultState>,
    chat: Arc<Chat>,
    running: Arc<tasks::Running>,
    /// The replies streaming now, for event streams to show.
    live: Arc<live::Hub>,
    /// Woken when the news June has told may have changed.
    news: watch::Sender<()>,
    /// A thread request shares it from its fence check through its write or
    /// admission; an erasure confirmation holds it alone.
    erasing: tokio::sync::RwLock<()>,
    statics: Mutex<HashMap<PathBuf, Arc<StaticFile>>>,
    log_requests: bool,
}

/// Brings a core that is still June's own up to date. A vault that refuses it
/// opens all the same, with the tools it had.
async fn renew(root: &Path) {
    if let Err(error) = crate::console::renew(root).await {
        crate::note!(
            "june: the core in {} stays as it was: {error}",
            root.display()
        );
    }
}

pub async fn start(options: ServerOptions) -> std::io::Result<RunningServer> {
    let home = paths::absolute(&options.home);
    let config_dir = paths::absolute(&options.config_dir);
    let static_dir = options.static_dir.as_deref().map(paths::absolute);
    let remembered = config::read_vault(&config_dir).await;

    let listener = TcpListener::bind(("127.0.0.1", options.port)).await?;
    let port = listener.local_addr()?.port();

    let mut allowed_hosts = HashSet::new();
    allowed_hosts.insert(format!("127.0.0.1:{port}"));
    allowed_hosts.insert(format!("localhost:{port}"));

    let vault = Arc::new(vault::VaultState::default());
    let mut busy_vault = None;
    if let Some(root) = remembered {
        match VaultLock::acquire(&root) {
            Ok(lock) => {
                crate::erasure::recover(&root).await;
                renew(&root).await;
                vault.set(root, lock);
            }
            Err(busy @ LockError::Busy(_)) => busy_vault = Some(busy),
            // A missing or unwritable vault: start with none open, as the
            // first launch does, and let the person open one.
            Err(LockError::Io(error)) => {
                crate::note!("june: not opening {}: {error}", root.display());
            }
        }
    }
    let chat = Arc::new(Chat::new(
        vault.clone(),
        config_dir.clone(),
        options.ollama_url,
        options.secrets,
        options.http,
        options.presets,
        options.catalog,
    ));
    let running = Arc::<tasks::Running>::default();
    let app = Arc::new(App {
        token: options.token,
        static_dir,
        config_dir,
        home,
        version: options.version,
        allowed_hosts,
        vault: vault.clone(),
        chat,
        running: running.clone(),
        live: Arc::default(),
        news: watch::Sender::new(()),
        erasing: tokio::sync::RwLock::default(),
        statics: Mutex::new(HashMap::new()),
        log_requests: std::env::var("JUNE_LOG_REQUESTS").as_deref() == Ok("1"),
    });
    let wake = wake::WakeLoop::spawn(Arc::clone(&app), options.clock);

    let shutdown = Arc::new(Notify::new());
    let stop = shutdown.clone();
    let task = tokio::spawn(async move {
        let mut connections = JoinSet::new();
        loop {
            tokio::select! {
                _ = stop.notified() => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { continue };
                    let app = app.clone();
                    connections.spawn(async move {
                        let service = service_fn(move |request| {
                            let app = app.clone();
                            async move { Ok::<_, Infallible>(app.handle(request).await) }
                        });
                        let _ = http1::Builder::new()
                            .serve_connection(Io::new(stream), service)
                            .await;
                    });
                }
            }
        }
        connections.abort_all();
    });

    Ok(RunningServer {
        port,
        busy_vault,
        shutdown,
        task: Some(task),
        wake,
        vault,
        running,
    })
}

impl App {
    async fn handle(&self, request: Request<Incoming>) -> web::Resp {
        let method = request.method().clone();
        let raw_path = request.uri().path().to_string();
        let query = request.uri().query().map(str::to_owned);
        let (parts, body) = request.into_parts();
        let log = if self.log_requests {
            Some((method.clone(), raw_path.clone()))
        } else {
            None
        };

        let response = match self
            .route(method, raw_path, query, &parts.headers, body)
            .await
        {
            Ok(response) => response,
            Err(error) => {
                if error.status.is_server_error() {
                    crate::note!("june: {}", error.message);
                }
                let message = if error.status == StatusCode::INTERNAL_SERVER_ERROR {
                    "internal error"
                } else {
                    error.message.as_str()
                };
                web::error_response(error.status, message)
            }
        };
        if let Some((method, path)) = log {
            crate::note!("{} {} {}", method, path, response.status().as_u16());
        }
        response
    }

    async fn route(
        &self,
        method: Method,
        raw_path: String,
        query: Option<String>,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Result<web::Resp, web::HttpError> {
        let host = headers
            .get(http::header::HOST)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        if !self.allowed_hosts.contains(host) {
            return Err(web::HttpError::new(403, "unexpected Host header"));
        }
        if raw_path == "/api" || raw_path.starts_with("/api/") {
            return self
                .handle_api(&method, &raw_path, query.as_deref(), headers, body)
                .await;
        }
        let is_get = method.as_str() == "GET";
        let is_head = method.as_str() == "HEAD";
        if !is_get && !is_head {
            return Err(web::HttpError::new(405, "method not allowed"));
        }
        let Some(dir) = &self.static_dir else {
            return Err(web::HttpError::new(404, "not found"));
        };
        match static_files::serve(dir, &raw_path, &self.statics).await {
            Some(file) => Ok(web::file_response(is_head, &file)),
            None => Err(web::HttpError::new(404, "not found")),
        }
    }

    async fn handle_api(
        &self,
        method: &Method,
        path: &str,
        query: Option<&str>,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Result<web::Resp, web::HttpError> {
        let token = headers.get("x-june-token");
        if method.as_str() == "GET" && path == "/api/health" {
            return Ok(web::json_response(
                StatusCode::OK,
                &serde_json::json!({ "ok": true, "name": "june", "version": self.version }),
            ));
        }
        if !web::same_secret(token, &self.token) {
            return Err(web::HttpError::new(401, "missing or wrong token"));
        }

        if method.as_str() == "GET" && path == "/api/vault" {
            return Ok(web::json_response(StatusCode::OK, &self.vault_info()));
        }
        if method.as_str() == "POST" && path == "/api/vault/open" {
            let request = web::read_json(body, web::MAX_BODY).await?;
            let info = self.open_vault(request).await?;
            return Ok(web::json_response(StatusCode::OK, &info));
        }
        if method.as_str() == "POST" && path == "/api/vault/close" {
            self.close_folders().map_err(web::HttpError::internal)?;
            return Ok(web::json_response(StatusCode::OK, &self.vault_info()));
        }
        if path == "/api/settings" {
            if method.as_str() == "GET" {
                return Ok(web::json_response(
                    StatusCode::OK,
                    &config::settings(&self.config_dir).await,
                ));
            }
            if method.as_str() == "PUT" {
                return self.put_settings(body).await;
            }
            return Err(web::HttpError::new(404, "not found"));
        }
        if method.as_str() == "GET" && path == "/api/receipts" {
            return self.list_receipts(query).await;
        }
        if method.as_str() == "POST" && path == "/api/receipts/verify" {
            let root = self.root()?;
            let result = receipts::verify(&root)
                .await
                .map_err(web::HttpError::internal)?;
            return Ok(web::json_response(
                StatusCode::OK,
                &serde_json::json!(result),
            ));
        }
        if method.as_str() == "POST" && path == "/api/label" {
            let request = web::read_json(body, web::MAX_BODY).await?;
            let label =
                tasks::preview(&self.chat, self.vault.get().as_deref(), None, &request).await?;
            return Ok(web::json_response(StatusCode::OK, &label));
        }
        if method.as_str() == "POST" && path == "/api/readiness" {
            let asked = web::read_json(body, web::MAX_BODY).await?;
            let root = self.vault.get();
            let needs = readiness::needs(&self.chat, &self.config_dir, root, &asked).await?;
            return Ok(web::json_response(
                StatusCode::OK,
                &serde_json::json!(needs),
            ));
        }
        if method.as_str() == "GET" && path == "/api/providers" {
            let infos = self.chat.provider_infos(None).await;
            return Ok(web::json_response(StatusCode::OK, &Value::Array(infos)));
        }
        if path == "/api/threads" {
            if method.as_str() == "GET" {
                return self.list_threads(query).await;
            }
            if method.as_str() == "POST" {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let thread = self.chat.create_thread(&request).await?;
                return Ok(web::json_response(StatusCode::CREATED, &thread));
            }
            return Err(web::HttpError::new(404, "not found"));
        }
        if method.as_str() == "GET" && path == "/api/news" {
            let news = news::list(&self.root()?).await;
            let news = Value::from(news.map_err(web::HttpError::internal)?);
            return Ok(web::json_response(StatusCode::OK, &news));
        }
        if method.as_str() == "GET" && path == "/api/news/events" {
            self.root()?;
            let told = news::stream(Arc::clone(&self.vault), self.news.subscribe());
            return Ok(web::sse_response(told));
        }
        if method.as_str() == "POST" && path == "/api/reminders/done" {
            let root = self.root()?;
            let request = web::read_json(body, web::MAX_BODY).await?;
            let Some(key) = request["reminder"].as_str().map(str::to_owned) else {
                return Err(web::HttpError::new(400, "`reminder` must name one"));
            };
            let tick = move || reminders::tick(&root, &key);
            let ticked = tokio::task::spawn_blocking(tick).await;
            let ticked = ticked.map_err(web::HttpError::internal)?;
            let ticked = ticked.map_err(web::HttpError::internal)?;
            self.news.send_replace(());
            let done = serde_json::json!({ "done": ticked });
            return Ok(web::json_response(StatusCode::OK, &done));
        }
        if method.as_str() == "POST" && path == "/api/undo" {
            let root = self.root()?;
            let undo = web::read_json(body, web::MAX_BODY).await?;
            let undo = move || own::take_back(&root, &undo);
            let undone = tokio::task::spawn_blocking(undo).await;
            let undone = undone.map_err(web::HttpError::internal)?;
            let undone = undone.map_err(|error| match error.kind() {
                io::ErrorKind::InvalidInput => web::HttpError::new(400, error.to_string()),
                _ => web::HttpError::internal(error),
            })?;
            // It may have been a reminder.
            self.news.send_replace(());
            let undone = serde_json::json!({ "undone": undone });
            return Ok(web::json_response(StatusCode::OK, &undone));
        }
        if path == "/api/import" {
            return Err(web::HttpError::new(
                501,
                "importing is not available in the Rust daemon yet",
            ));
        }
        if let Some(rest) = path.strip_prefix("/api/providers/") {
            return self.provider_route(method, rest).await;
        }
        if let Some(rest) = path.strip_prefix("/api/threads/") {
            return self.thread_route(method, rest, headers, body).await;
        }
        Err(web::HttpError::new(404, "not found"))
    }

    async fn put_settings(&self, body: Incoming) -> Result<web::Resp, web::HttpError> {
        let request = web::read_json(body, web::MAX_BODY).await?;
        let transparency = match request.get("transparency") {
            None => None,
            Some(Value::String(value)) if matches!(value.as_str(), "quiet" | "glance" | "full") => {
                Some(value.clone())
            }
            Some(_) => {
                return Err(web::HttpError::new(
                    400,
                    "transparency must be quiet, glance or full",
                ));
            }
        };
        config::update_config(&self.config_dir, |config| {
            if let Some(transparency) = &transparency {
                config.insert(
                    "transparency".to_owned(),
                    Value::String(transparency.clone()),
                );
            }
        })
        .await
        .map_err(web::HttpError::internal)?;
        Ok(web::json_response(
            StatusCode::OK,
            &config::settings(&self.config_dir).await,
        ))
    }

    async fn list_receipts(&self, query: Option<&str>) -> Result<web::Resp, web::HttpError> {
        let root = self.root()?;
        let params = parse_query(query.unwrap_or(""));
        let after = match params.get("after").map(String::as_str).unwrap_or("0") {
            "" => 0,
            raw => {
                let value = raw
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| web::HttpError::new(400, "after must be a whole number"))?;
                if !value.is_finite() || value.fract() != 0.0 || value < 0.0 {
                    return Err(web::HttpError::new(400, "after must be a whole number"));
                }
                value.min(u64::MAX as f64) as u64
            }
        };
        let listed = match params.get("thread") {
            Some(id) if is_thread_id(id) => receipts::list_of(&root, id, after, 500).await,
            Some(_) => return Err(web::HttpError::new(400, "thread must be a thread id")),
            None => receipts::list(&root, after, 500).await,
        };
        let receipts = listed.map_err(web::HttpError::internal)?;
        Ok(web::json_response(StatusCode::OK, &Value::Array(receipts)))
    }

    async fn provider_route(
        &self,
        method: &Method,
        rest: &str,
    ) -> Result<web::Resp, web::HttpError> {
        let parts: Vec<String> = rest.split('/').map(decode_segment).collect();
        if method.as_str() == "GET" && parts.len() == 2 && parts[1] == "models" {
            let models = self.chat.models(&parts[0]).await?;
            return Ok(web::json_response(StatusCode::OK, &models));
        }
        if method.as_str() == "POST" && parts.len() == 2 && parts[1] == "open" {
            self.chat.open(&parts[0]).await?;
            return Ok(web::json_response(StatusCode::OK, &serde_json::json!({})));
        }
        if method.as_str() == "GET" && parts.len() == 1 {
            let infos = self.chat.provider_infos(Some(&parts[0])).await;
            let info = infos.first();
            return info
                .map(|info| web::json_response(StatusCode::OK, info))
                .ok_or_else(|| web::HttpError::new(404, "no such route"));
        }
        if method.as_str() == "PUT" && parts.len() == 2 {
            if !self.chat.route_exists(&parts[1]) {
                return Err(web::HttpError::new(
                    404,
                    format!("no route called {}", parts[1]),
                ));
            }
            return Err(web::HttpError::new(
                501,
                "saving API keys is not available in the Rust daemon yet",
            ));
        }
        Err(web::HttpError::new(404, "not found"))
    }

    async fn thread_route(
        &self,
        method: &Method,
        rest: &str,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Result<web::Resp, web::HttpError> {
        let parts: Vec<String> = rest.split('/').map(decode_segment).collect();
        let Some(id) = parts.first().filter(|id| !id.is_empty()) else {
            return Err(web::HttpError::new(404, "no such thread"));
        };
        if !is_thread_id(id) {
            return Err(web::HttpError::new(404, "no such thread"));
        }
        if method.as_str() == "POST" && parts.len() == 2 && parts[1] == "erasure" {
            let request = web::read_json(body, web::MAX_BODY).await?;
            return self.erase(id, &request).await;
        }
        let _admitted = self.erasing.read().await;
        if let Some(root) = self.vault.get() {
            refuse_fenced(&root, id).await?;
        }
        if method.as_str() == "GET" && parts.len() == 1 {
            return self.thread_detail(id).await;
        }
        if method.as_str() == "DELETE" && parts.len() == 1 {
            return Err(web::HttpError::new(
                501,
                "trashing threads is not available in the Rust daemon yet",
            ));
        }
        if method.as_str() == "POST" && parts.len() == 3 && parts[1] == "outbox" {
            let root = self.root()?;
            let request = web::read_json(body, web::MAX_BODY).await?;
            let running = Arc::clone(&self.running);
            let decided =
                tasks::decide(&self.chat, running, root, id.clone(), &parts[2], &request).await?;
            return Ok(web::json_response(StatusCode::OK, &decided));
        }
        if parts.len() == 2 {
            let action = parts[1].as_str();
            if method.as_str() == "GET" && action == "erasure" {
                let root = self.root()?;
                let conversations = crate::erasure::preview(root, id.clone()).await?;
                return Ok(web::json_response(
                    StatusCode::OK,
                    &serde_json::json!({ "conversations": conversations }),
                ));
            }
            if method.as_str() == "GET" && action == "events" {
                let root = self.root()?;
                let path = owner::journal_path(&root, id);
                let last = headers.get("last-event-id");
                let hub = Arc::clone(&self.live);
                let events = events::stream(path, id, last, hub).await?;
                return Ok(web::sse_response(events));
            }
            if method.as_str() == "POST" && action == "tasks" {
                let root = self.root()?;
                let request = web::read_json(body, web::MAX_BODY).await?;
                let running = Arc::clone(&self.running);
                let hub = Arc::clone(&self.live);
                let withheld =
                    tasks::start(&self.chat, running, hub, root, id.clone(), &request).await?;
                let started = serde_json::json!({ "thread": id, "withheld": withheld });
                return Ok(web::json_response(StatusCode::ACCEPTED, &started));
            }
            if method.as_str() == "POST" && action == "seen" {
                let root = self.root()?;
                let seen = news::seen(&root, id).await;
                seen.map_err(web::HttpError::internal)?;
                self.news.send_replace(());
                let seen = serde_json::json!({ "thread": id });
                return Ok(web::json_response(StatusCode::OK, &seen));
            }
            if method.as_str() == "POST" && action == "interrupt" {
                self.running.interrupt(id)?;
                let asked = serde_json::json!({ "thread": id });
                return Ok(web::json_response(StatusCode::ACCEPTED, &asked));
            }
            if method.as_str() == "POST" && action == "steer" {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let text = request["text"].as_str().unwrap_or_default();
                let read = self.running.steer(id, text).await?;
                let answer = serde_json::json!({ "thread": id, "read": read });
                return Ok(web::json_response(StatusCode::OK, &answer));
            }
            if method.as_str() == "POST" && action == "turns" {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let root = self.root()?;
                let stream = tasks::send_turn(
                    &self.chat,
                    self.running.clone(),
                    self.live.clone(),
                    root,
                    id.clone(),
                    &request,
                )
                .await?;
                return Ok(web::sse_response(stream));
            }
            if method.as_str() == "POST" && action == "label" {
                let root = self.root()?;
                let Some((_, _, thread)) = vault::find_thread_file(&root, id).await else {
                    return Err(web::HttpError::new(404, "no such thread"));
                };
                let request = web::read_json(body, web::MAX_BODY).await?;
                let label =
                    tasks::preview(&self.chat, Some(&root), Some(&thread), &request).await?;
                return Ok(web::json_response(StatusCode::OK, &label));
            }
            if method.as_str() == "POST" && action == "branch" {
                let request = web::read_json(body, web::MAX_BODY).await?;
                let thread = self.chat.branch_thread(id, &request).await?;
                return Ok(web::json_response(StatusCode::CREATED, &thread));
            }
            if (method.as_str() == "GET" || method.as_str() == "POST") && action == "export" {
                return Err(web::HttpError::new(
                    501,
                    "exporting is not available in the Rust daemon yet",
                ));
            }
        }
        Err(web::HttpError::new(404, "not found"))
    }

    /// Erases the conversations a preview listed, if they are still all of
    /// its scope and none is in use.
    async fn erase(&self, id: &str, request: &Value) -> Result<web::Resp, web::HttpError> {
        let confirmed = request
            .get("conversations")
            .and_then(Value::as_array)
            .and_then(|ids| {
                ids.iter()
                    .map(|id| id.as_str().filter(|id| is_thread_id(id)).map(str::to_owned))
                    .collect::<Option<BTreeSet<_>>>()
            })
            .ok_or_else(|| {
                web::HttpError::new(400, "conversations must list the ids the preview gave")
            })?;
        let _alone = self.erasing.write().await;
        let root = self.root()?;
        refuse_fenced(&root, id).await?;
        if self.chat.any_reserved(confirmed.iter()) {
            return Err(web::HttpError::new(
                409,
                "a reply or task is still running in a conversation to erase; stop it first",
            ));
        }
        let scope = crate::erasure::preview(root.clone(), id.to_owned()).await?;
        if scope != confirmed {
            return Err(web::HttpError::new(
                409,
                "the conversations to erase have changed; preview again",
            ));
        }
        crate::erasure::Fence::add(&root, id, &scope)
            .await
            .map_err(web::HttpError::internal)?;
        self.live.close(&scope);
        let complete = crate::erasure::erase(&root, id, &scope).await;
        self.news.send_replace(());
        let erased = serde_json::json!({ "conversations": scope, "complete": complete });
        Ok(web::json_response(StatusCode::OK, &erased))
    }

    /// The open vault, which every vault route needs.
    fn root(&self) -> Result<PathBuf, web::HttpError> {
        self.vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))
    }

    fn vault_info(&self) -> Value {
        let path = self
            .vault
            .get()
            .map(|path| path.to_string_lossy().into_owned());
        serde_json::json!({
            "path": path,
            "defaultPath": self.home.join("June").to_string_lossy(),
        })
    }

    /// Lets no other account on this computer into the vault and June's own
    /// folder. Nothing but the person's press comes here.
    fn close_folders(&self) -> io::Result<()> {
        for folder in readiness::open_folders(&self.config_dir, self.vault.get().as_deref()) {
            rights::close(&folder)?;
        }
        Ok(())
    }

    async fn open_vault(&self, request: Value) -> Result<Value, web::HttpError> {
        let raw = request
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if raw.is_empty() {
            return Err(web::HttpError::new(400, "path is required"));
        }
        let expanded = paths::expand_home(&self.home, raw);
        if !expanded.is_absolute() {
            return Err(web::HttpError::new(
                400,
                "path must be absolute or start with ~/",
            ));
        }
        let target = paths::normalize(&expanded);
        match tokio::fs::metadata(&target).await {
            Ok(metadata) if !metadata.is_dir() => {
                return Err(web::HttpError::new(
                    400,
                    format!("not a folder: {}", target.display()),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                rights::make_folder(&target).map_err(web::HttpError::internal)?;
            }
            Err(error) => return Err(web::HttpError::internal(error)),
        }
        // Lock before remembering, so the config only names a vault this
        // daemon holds; the vault it served before is freed on the switch.
        let lock = if self.vault.get().as_ref() == Some(&target) {
            None
        } else {
            Some(VaultLock::acquire(&target).map_err(|error| match error {
                LockError::Busy(_) => web::HttpError::new(409, error.to_string()),
                LockError::Io(error) => web::HttpError::internal(error),
            })?)
        };
        config::update_vault(&self.config_dir, &target)
            .await
            .map_err(web::HttpError::internal)?;
        if let Some(lock) = lock {
            // Not when reopening the vault already served: its writes are in flight.
            crate::erasure::recover(&target).await;
            renew(&target).await;
            self.vault.set(target, lock);
            self.news.send_replace(());
            // Its reminders may have come due.
            self.chat.catalog.nudge();
        }
        Ok(self.vault_info())
    }

    async fn list_threads(&self, query: Option<&str>) -> Result<web::Resp, web::HttpError> {
        let params = parse_query(query.unwrap_or(""));
        let limit = params
            .get("limit")
            .map(|value| value.trim())
            .unwrap_or("200")
            .parse::<i64>()
            .ok()
            .filter(|value| *value >= 1)
            .ok_or_else(|| web::HttpError::new(400, "limit must be a whole number"))?
            .min(1000) as usize;
        let q = params.get("q").map(|value| value.trim()).unwrap_or("");
        if !q.is_empty() {
            return Err(web::HttpError::new(
                501,
                "search is not available in the Rust daemon yet",
            ));
        }
        let root = self.root()?;
        let threads = vault::read_threads(&root)
            .await
            .map_err(web::HttpError::internal)?;
        let summaries = vault::list(
            &threads,
            limit,
            params.get("before").map(String::as_str),
            params.get("beforeId").map(String::as_str),
            params.get("lane").map(String::as_str),
        );
        let values: Vec<Value> = summaries.iter().map(vault::summary_json).collect();
        Ok(web::json_response(StatusCode::OK, &Value::Array(values)))
    }

    async fn thread_detail(&self, id: &str) -> Result<web::Resp, web::HttpError> {
        let root = self.root()?;
        match vault::find_thread(&root, id).await {
            Some(thread) => Ok(web::json_response(
                StatusCode::OK,
                &vault::detail_json(&thread),
            )),
            None => Err(web::HttpError::new(404, "no such thread")),
        }
    }
}

fn decode_segment(raw: &str) -> String {
    percent_decode_str(raw).decode_utf8_lossy().into_owned()
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut params = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = match pair.split_once('=') {
            Some((key, value)) => (key, value),
            None => (pair, ""),
        };
        let key = decode_component(key);
        if params.contains_key(&key) {
            continue;
        }
        params.insert(key, decode_component(value));
    }
    params
}

fn decode_component(raw: &str) -> String {
    let spaced = raw.replace('+', " ");
    percent_decode_str(&spaced).decode_utf8_lossy().into_owned()
}

/// A conversation fenced for erasure is gone to every thread request.
async fn refuse_fenced(root: &Path, id: &str) -> Result<(), web::HttpError> {
    let fence = crate::erasure::Fence::read(root)
        .await
        .map_err(web::HttpError::internal)?;
    if fence.contains(id) {
        return Err(web::HttpError::new(
            410,
            "conversation has been fenced for erasure",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_query;

    #[test]
    fn query_decoding_prefers_the_first_key() {
        let params = parse_query("q=caf%C3%A9+au+lait&q=second&empty");
        assert_eq!(params.get("q").map(String::as_str), Some("café au lait"));
        assert_eq!(params.get("empty").map(String::as_str), Some(""));
    }

    #[test]
    fn provider_presets_are_available() {
        assert!(
            crate::providers::presets(None)
                .iter()
                .any(|preset| preset.route.id == "ollama")
        );
    }
}
