//! `june chat`: one conversation in the terminal. The console is a client of
//! the daemon on loopback. Each line the person types starts a task on the
//! vault's chat node that carries the conversation's earlier turns, and the
//! conversation's event stream shows the task's cues and its reply as it
//! streams. A stop while a task runs interrupts it; at the prompt it ends the
//! chat. A change that waits for the person leaves the prompt free:
//! `/approve N` and `/decline N` decide it now or later.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use http::StatusCode;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use june_llm::SseDecoder;
use june_protocol::{Cue, Event, EventBody, ItemKind, ItemStatus, WaitingOn};
use serde_json::{Value, json};
use tokio::sync::mpsc::Receiver;

use crate::net::{HttpClient, HttpResponse};

mod decide;
mod start;
pub(crate) use start::shipped;
pub(crate) use start::{CHAT, CORE, renew};
pub use start::{last_conversation, last_seq, seed};

/// The node each message runs.
pub const NODE: &str = "chat";

/// How long a start or a decision waits for the task before it to let go of the
/// conversation, which it holds a moment past its last event.
const LET_GO: Duration = Duration::from_secs(5);

/// The largest answer read from the daemon.
const MAX_ANSWER: usize = 64 * 1024;

/// What a reply that leaves earlier exchanges out says first.
const LEFT_OUT_ONE: &str = "1 earlier exchange used another route or key, so June leaves it out";
const LEFT_OUT_MANY: &str = "earlier exchanges used another route or key, so June leaves them out";

/// One conversation with the daemon on `port`.
pub struct Console {
    pub http: HttpClient,
    pub port: u16,
    pub token: String,
    pub thread: String,
    pub route: String,
    pub model: String,
    /// The daemon decides when the person did not.
    pub disable_thinking: Option<bool>,
    /// The seq of the last event already shown, for a resumed conversation.
    pub after: Option<u64>,
}

impl Console {
    /// Takes the model June would, where the person named none. With none
    /// there it is the one to get, so June can say in the chat what lacks.
    pub async fn choose(&mut self) -> Result<(), String> {
        let url = self.url(&format!("/api/providers/{}", self.route));
        let info = answer(self.http.get_with(&url, &self.headers(), None).await?).await?;
        let mut any = [
            &info["best"],
            &info["models"][0]["id"],
            &info["suggested"][0]["id"],
        ]
        .into_iter()
        .filter_map(Value::as_str);
        let none = || format!("name a model of {} with --model", self.route);
        self.model = any.next().ok_or_else(none)?.to_owned();
        Ok(())
    }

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
            if let Some(word) = decide::word(message) {
                let said = match word {
                    Ok((outbox, approved)) => self.decide(outbox, approved).await,
                    Err(usage) => usage,
                };
                writeln!(out, "· {said}").map_err(shown)?;
                continue;
            }
            match self.start(message).await {
                Ok(0) => {}
                Ok(1) => writeln!(out, "· {LEFT_OUT_ONE}").map_err(shown)?,
                Ok(n) => writeln!(out, "· {n} {LEFT_OUT_MANY}").map_err(shown)?,
                Err(error) => {
                    writeln!(out, "· {error}").map_err(shown)?;
                    continue;
                }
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

    /// Starts a task for `message`. Returns how many earlier exchanges the
    /// task leaves out because they used another route or key.
    async fn start(&self, message: &str) -> Result<u64, String> {
        let path = format!("/api/threads/{}/tasks", self.thread);
        let mut body = json!({
            "route": self.route,
            "model": self.model,
            "target": NODE,
            "request": message,
            "continue": true,
        });
        if let Some(off) = self.disable_thinking {
            body["disableThinking"] = off.into();
        }
        let response = self.post_when_free(&path, body).await?;
        if response.status != StatusCode::ACCEPTED {
            return Err(response.error_message("June", MAX_ANSWER).await);
        }
        // The task runs either way: an unreadable count shows none.
        let started = answer(response).await.unwrap_or_default();
        Ok(started["withheld"].as_u64().unwrap_or(0))
    }

    /// Posts `body`, retrying while the task before it still holds the
    /// conversation.
    async fn post_when_free(&self, path: &str, body: Value) -> Result<HttpResponse, String> {
        let began = Instant::now();
        loop {
            let response = self.post(path, body.clone()).await?;
            if response.status != StatusCode::CONFLICT || began.elapsed() >= LET_GO {
                return Ok(response);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn events(&self) -> Result<Events, String> {
        let url = self.url(&format!("/api/threads/{}/events", self.thread));
        let mut headers = self.headers().to_vec();
        if let Some(after) = self.after {
            headers.push(("last-event-id", after.to_string()));
        }
        let response = self.http.get_with(&url, &headers, None).await?;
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
pub(crate) async fn answer(response: HttpResponse) -> Result<Value, String> {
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
    /// The task's message was seen. Earlier events belong to a decision
    /// made between two messages.
    asked: bool,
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
        if let EventBody::Upsert { item } = &event.body
            && matches!(item.kind, ItemKind::UserText { .. })
        {
            self.asked = true;
        }
        if !self.asked {
            return Ok(false);
        }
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
                ItemKind::Held {
                    summary, outbox, ..
                } => {
                    let n = &outbox.0;
                    let held = format!("held for you: {summary} (/approve {n} or /decline {n})");
                    self.note(&held, out)?;
                }
                ItemKind::Notice { code, text } if code == "refuted" => self.note(text, out)?,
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
        // June lets go of a task whose change waits for the person.
        let on_person = Cue::Waiting {
            on: WaitingOn::Person,
        };
        let ended = matches!(cue, Cue::Idle | Cue::Error { .. }) || *cue == on_person;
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
