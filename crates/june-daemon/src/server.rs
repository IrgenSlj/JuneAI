//! The June daemon. Loopback only, a random port, one origin for UI and API.
//! Every /api route except health needs the per-launch token; a foreign Host
//! header is refused (DNS rebinding); no CORS headers; a strict CSP.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use http::{HeaderMap, Method, Request, StatusCode};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use tokio::net::TcpListener;
use tokio::sync::{Notify, watch};
use tokio::task::{JoinHandle, JoinSet};

use crate::calendar::Calendar;
use crate::catalog::Catalog;
use crate::clock::Clock;
use crate::computer::Computer;
use crate::lock::{LockError, VaultLock};
use crate::net::{HttpClient, Io};
use crate::providers::{self, Preset};
use crate::secrets::Secrets;
use crate::static_files::StaticFile;
use crate::{added, chat::Chat, config, live, paths, static_files, tasks, vault, web};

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
    /// The computer June works on, and spares.
    pub computer: Arc<dyn Computer>,
}

mod api;
mod routes;
mod tools;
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
    /// The computer's own calendar, as last read.
    calendar: Arc<Calendar>,
    /// The programs that are in now.
    visits: Arc<crate::visits::Visits>,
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

/// Has June say hello in a new vault. One where that fails opens all the
/// same, without it.
async fn greet(root: &Path) {
    let (vault, day) = (root.to_owned(), crate::own::heard::day());
    let said = tokio::task::spawn_blocking(move || crate::own::asks::greet(&vault, day)).await;
    if let Err(error) = said.map_err(std::io::Error::other).flatten() {
        crate::note!("june: no hello in {}: {error}", root.display());
    }
}

/// Answers whoever connects to `listener`, until `stop`.
async fn answer(app: Arc<App>, listener: TcpListener, stop: Arc<Notify>) {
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
    match added::read(&config_dir).await {
        Ok(programs) => options.catalog.add_all(programs),
        Err(error) => crate::note!("june: no added program can be used: {error}"),
    }
    let computer = Arc::clone(&options.computer);
    let calendar = Arc::new(Calendar::new(move || computer.appointments()));
    let chat = Arc::new(Chat::new(
        vault.clone(),
        config_dir.clone(),
        options
            .presets
            .unwrap_or_else(|| providers::presets(options.ollama_url.as_deref())),
        options.secrets,
        options.http,
        options.catalog,
        options.computer,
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
        calendar,
        visits: Arc::default(),
        erasing: tokio::sync::RwLock::default(),
        statics: Mutex::new(HashMap::new()),
        log_requests: std::env::var("JUNE_LOG_REQUESTS").as_deref() == Ok("1"),
    });
    if let Some(root) = vault.get() {
        app.hear(root);
    }
    let wake = wake::WakeLoop::spawn(Arc::clone(&app), options.clock);

    let shutdown = Arc::new(Notify::new());
    let stop = shutdown.clone();
    let task = tokio::spawn(answer(app, listener, stop));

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
    /// Hears what June had not when the vault at `root` was closed.
    fn hear(&self, root: PathBuf) {
        let (chat, running) = (Arc::clone(&self.chat), Arc::clone(&self.running));
        tokio::spawn(tasks::resume(chat, running, root));
    }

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
}
