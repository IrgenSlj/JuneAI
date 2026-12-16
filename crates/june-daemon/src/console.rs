//! `june chat`: one conversation in the terminal. The console is a client of
//! the daemon on loopback. Each line the person types starts a task on the
//! vault's chat node that carries the conversation's earlier turns, and the
//! conversation's event stream shows the task's cues and its reply as it
//! streams. A stop while a task runs interrupts it; at the prompt it ends the
//! chat.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use http::StatusCode;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use june_llm::SseDecoder;
use june_protocol::{Cue, Event, EventBody, ItemKind, ItemStatus, WaitingOn};
use serde_json::{Value, json};
use tokio::sync::mpsc::Receiver;

use crate::net::{HttpClient, HttpResponse};
use crate::vault;

/// The node each message runs.
pub const NODE: &str = "chat";

/// How long a start waits for the task before it to let go of the
/// conversation, which it holds a moment past its last event.
const LET_GO: Duration = Duration::from_secs(5);

/// The largest answer read from the daemon.
const MAX_ANSWER: usize = 64 * 1024;

/// A core that bounds every run, for a vault with no skills yet. Money is
/// bounded for when models get prices; tasks are not metered in money yet.
const CORE: [(&str, &str); 2] = [
    (
        "core/SKILL.md",
        "---\nname: core\ndescription: Who June is and the rules every run keeps.\n---\n\n\
         You are June, an assistant that runs on this person's own computer.\n\
         Reply in plain words. Say what you do not know.\n",
    ),
    (
        "core/node.json",
        r#"{
  "schema": 1,
  "kind": "core",
  "tools": {"allow": []},
  "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local", "remote"]},
  "budget": {"turns": 8, "tokens": 100000, "usd_micros": 250000, "wall_s": 300}
}
"#,
    ),
];

/// The chat node, for a vault that lacks one.
const CHAT: [(&str, &str); 2] = [
    (
        "chat/SKILL.md",
        "---\nname: chat\ndescription: A conversation with the person.\n---\n\n\
         Talk with the person. Answer in a few sentences unless they ask for more.\n",
    ),
    (
        "chat/node.json",
        "{\"schema\": 1, \"kind\": \"task\", \"parents\": [\"core\"]}\n",
    ),
];

/// Writes the nodes the vault at `root` lacks: the core into a vault with no
/// skills, the chat node into one without it. Returns the folders written.
pub async fn seed(root: &Path) -> io::Result<Vec<&'static str>> {
    let skills = root.join("skills");
    let mut written = Vec::new();
    if !has_folders(&skills).await? {
        write(root, &CORE).await?;
        written.push("core");
    }
    if !tokio::fs::try_exists(skills.join(NODE)).await? {
        write(root, &CHAT).await?;
        written.push(NODE);
    }
    Ok(written)
}

async fn has_folders(dir: &Path) -> io::Result<bool> {
    let mut entries = match tokio::fs::read_dir(dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    while let Some(entry) = entries.next_entry().await? {
        if entry.file_type().await?.is_dir() {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn write(root: &Path, files: &[(&str, &str)]) -> io::Result<()> {
    for (path, text) in files {
        vault::write_bytes(root, &format!("skills/{path}"), text.as_bytes()).await?;
    }
    Ok(())
}

/// One conversation with the daemon on `port`.
pub struct Console {
    pub http: HttpClient,
    pub port: u16,
    pub token: String,
    pub thread: String,
    pub route: String,
    pub model: String,
}

impl Console {
    /// The open vault's folder; with `path`, opens that folder first.
    pub async fn vault(&self, path: Option<&str>) -> Result<PathBuf, String> {
        let response = match path {
            Some(path) => {
                self.post("/api/vault/open", json!({ "path": path }))
                    .await?
            }
            None => {
                let url = self.url("/api/vault");
                self.http.get_with(&url, &self.headers(), None).await?
            }
        };
        let info = answer(response).await?;
        info["path"].as_str().map(PathBuf::from).ok_or_else(|| {
            "no vault is open: name a folder with --vault, such as --vault ~/June".to_owned()
        })
    }

    /// Runs the chat: each line from `lines` is a message. A stop from
    /// `stops` interrupts the reply streaming now, or ends the chat at the
    /// prompt. The chat also ends when `lines` closes.
    pub async fn talk(
        &self,
        lines: &mut Receiver<String>,
        stops: &mut Receiver<()>,
        out: &mut impl Write,
    ) -> Result<(), String> {
        let mut events = None;
        loop {
            write!(out, "you> ")
                .and_then(|()| out.flush())
                .map_err(shown)?;
            let line = tokio::select! {
                line = lines.recv() => line,
                Some(()) = stops.recv() => None,
            };
            let Some(line) = line else {
                writeln!(out).map_err(shown)?;
                return Ok(());
            };
            let message = line.trim();
            if message.is_empty() {
                continue;
            }
            if let Err(error) = self.start(message).await {
                writeln!(out, "· {error}").map_err(shown)?;
                continue;
            }
            // The stream opens after the first start: the conversation has
            // no journal before it.
            let stream = match &mut events {
                Some(stream) => stream,
                None => events.insert(self.events().await?),
            };
            self.turn(stream, stops, out).await?;
        }
    }

    /// Starts a task for `message`, retrying while the task before it still
    /// holds the conversation.
    async fn start(&self, message: &str) -> Result<(), String> {
        let path = format!("/api/threads/{}/tasks", self.thread);
        let body = json!({
            "route": self.route,
            "model": self.model,
            "target": NODE,
            "request": message,
            "continue": true,
        });
        let began = Instant::now();
        loop {
            let response = self.post(&path, body.clone()).await?;
            match response.status {
                StatusCode::ACCEPTED => return Ok(()),
                StatusCode::CONFLICT if began.elapsed() < LET_GO => {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                _ => return Err(response.error_message("June", MAX_ANSWER).await),
            }
        }
    }

    async fn events(&self) -> Result<Events, String> {
        let url = self.url(&format!("/api/threads/{}/events", self.thread));
        let response = self.http.get_with(&url, &self.headers(), None).await?;
        if response.status != StatusCode::OK {
            return Err(response.error_message("June", MAX_ANSWER).await);
        }
        Ok(Events {
            body: response.body,
            decoder: SseDecoder::new(),
            ready: VecDeque::new(),
        })
    }

    /// Shows one task's events until its last cue.
    async fn turn(
        &self,
        events: &mut Events,
        stops: &mut Receiver<()>,
        out: &mut impl Write,
    ) -> Result<(), String> {
        let mut view = View::default();
        loop {
            let event = tokio::select! {
                event = events.next() => event?,
                Some(()) = stops.recv() => {
                    view.stopped = true;
                    self.interrupt().await;
                    continue;
                }
            };
            let event = event.ok_or_else(|| "the daemon closed the event stream".to_owned())?;
            if view.show(&event, out).map_err(shown)? {
                return Ok(());
            }
        }
    }

    async fn interrupt(&self) {
        let path = format!("/api/threads/{}/interrupt", self.thread);
        // A refusal means the task has ended already.
        let _ = self.post(&path, json!({})).await;
    }

    async fn post(&self, path: &str, body: Value) -> Result<HttpResponse, String> {
        let body = body.to_string().into_bytes();
        let headers = self.headers();
        self.http
            .post_json(&self.url(path), body, &headers, None)
            .await
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn headers(&self) -> [(&'static str, String); 1] {
        [("x-june-token", self.token.clone())]
    }
}

/// The JSON of a successful answer, or the daemon's error message.
async fn answer(response: HttpResponse) -> Result<Value, String> {
    if !response.status.is_success() {
        return Err(response.error_message("June", MAX_ANSWER).await);
    }
    let read = crate::web::read_all(response.body, MAX_ANSWER);
    let body = tokio::time::timeout(response.idle, read)
        .await
        .map_err(|_| "June did not answer in time".to_owned())??;
    serde_json::from_slice(&body).map_err(|error| format!("June answered with bad JSON: {error}"))
}

fn shown(error: io::Error) -> String {
    format!("could not write to the terminal: {error}")
}

/// A conversation's event stream, decoded.
struct Events {
    body: Incoming,
    decoder: SseDecoder,
    ready: VecDeque<Event>,
}

impl Events {
    /// The next event, or `None` once the stream ends. Cancel safe: its only
    /// wait is for a frame, and a frame not yet read stays in the body.
    async fn next(&mut self) -> Result<Option<Event>, String> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            let Some(frame) = self.body.frame().await else {
                return Ok(None);
            };
            let frame = frame.map_err(|error| format!("the event stream broke: {error}"))?;
            let Some(data) = frame.data_ref() else {
                continue;
            };
            for text in self.decoder.push(data) {
                let event = serde_json::from_str(&text).map_err(|error| {
                    format!("June sent an event this client cannot read: {error}")
                })?;
                self.ready.push_back(event);
            }
        }
    }
}

/// What one task's events have shown so far.
#[derive(Default)]
struct View {
    /// The reply being shown, as far as it is shown.
    reply: String,
    /// The cursor is mid-line.
    open: bool,
    /// The last cue shown.
    cue: Option<Cue>,
    /// The person asked the task to stop.
    stopped: bool,
}

impl View {
    /// Shows `event`; true once the task has ended.
    fn show(&mut self, event: &Event, out: &mut impl Write) -> io::Result<bool> {
        match &event.body {
            EventBody::Upsert { item } => match &item.kind {
                ItemKind::AssistantText { text } => {
                    self.text(text, out)?;
                    if item.status != ItemStatus::Streaming {
                        self.end_line(out)?;
                        self.reply.clear();
                    }
                }
                ItemKind::ToolCall { name, .. } => self.note(&format!("using {name}"), out)?,
                ItemKind::Held { summary, .. } => {
                    self.note(&format!("held for you: {summary}"), out)?;
                }
                _ => {}
            },
            EventBody::Append { text, .. } => {
                let whole = format!("{}{text}", self.reply);
                self.text(&whole, out)?;
            }
            EventBody::Cue { cue } => return self.cue(cue, out),
            EventBody::Remove { .. } | EventBody::Unknown => {}
        }
        out.flush()?;
        Ok(false)
    }

    /// Shows the reply's `text` beyond what is shown already.
    fn text(&mut self, text: &str, out: &mut impl Write) -> io::Result<()> {
        if self.reply.is_empty() {
            if text.is_empty() {
                return Ok(());
            }
            self.end_line(out)?;
            write!(out, "june> ")?;
            self.open = true;
        }
        match text.strip_prefix(self.reply.as_str()) {
            Some(rest) => write!(out, "{rest}")?,
            // The reply changed under the reader: show it again whole.
            None => write!(out, "\njune> {text}")?,
        }
        text.clone_into(&mut self.reply);
        Ok(())
    }

    fn cue(&mut self, cue: &Cue, out: &mut impl Write) -> io::Result<bool> {
        if *cue == Cue::Passed {
            return Ok(false);
        }
        let note = match cue {
            Cue::Idle if self.stopped => Some("stopped".to_owned()),
            Cue::Idle => None,
            Cue::Error { code } => Some(format!("ended: {code}")),
            _ if self.cue.as_ref() == Some(cue) => None,
            Cue::Thinking => Some("thinking".to_owned()),
            Cue::Working { .. } => Some("working".to_owned()),
            Cue::Waiting { on } => Some(
                match on {
                    WaitingOn::Person => "waiting for you",
                    WaitingOn::Model => "waiting on the model",
                    WaitingOn::Tool => "waiting on a tool",
                    _ => "waiting",
                }
                .to_owned(),
            ),
            Cue::Held { count } => Some(format!("{count} held for you")),
            Cue::Listening | Cue::Quiet | Cue::Passed | Cue::Unknown => None,
        };
        let ended = matches!(cue, Cue::Idle | Cue::Error { .. });
        match note {
            Some(note) => self.note(&note, out)?,
            None if ended => self.end_line(out)?,
            None => {}
        }
        self.cue = Some(cue.clone());
        out.flush()?;
        Ok(ended)
    }

    fn note(&mut self, note: &str, out: &mut impl Write) -> io::Result<()> {
        self.end_line(out)?;
        writeln!(out, "· {note}")
    }

    fn end_line(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.open {
            self.open = false;
            writeln!(out)?;
        }
        Ok(())
    }
}
