//! `june mcp`: the door for another program on this computer. That program
//! starts this one and speaks the tool protocol with it, one JSON message a
//! line; this one passes each call on to the June that runs. It is open only
//! while the person's switch is on.

use std::io::{BufRead, Read, Write};
use std::path::Path;

use http_body_util::BodyExt;
use hyper::body::Incoming;
use june_core::{IdKind, format_id};
use june_harness::mcp::MAX_MESSAGE_BYTES;
use june_harness::mcp::server::{self, Asked, Heard, Server};
use june_protocol::Endpoint;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, Receiver};

use crate::console::answer;
use crate::net::HttpClient;
use crate::{clock, endpoint, random};

const HOW: &str = "June keeps one person's notes, habits and reminders on their own computer. You are a guest: do only what the person asked. Each call carries `said`, their own words that it answers, unchanged; June refuses to save what they did not ask for. They see each call in June, and `undo` takes your last one back.";

const CLOSED: &str = "June closed the door: she was stopped, or the person switched it off.";

/// Serves the program at standard input and output until it goes or the door
/// closes.
pub async fn run(config_dir: &Path) -> Result<(), String> {
    let june = endpoint::find(config_dir)
        .ok_or("June is not running. Start June, and then this program again.")?;
    let mut door = Door {
        http: HttpClient::new(),
        june,
        id: format_id(
            IdKind::Thread,
            clock::now_ms(),
            u128::from_be_bytes(random::bytes()) & ((1_u128 << 80) - 1),
        ),
        inside: None,
    };
    // Said at once, before the program is told that June is there.
    door.tools().await?;
    let mut server = Server::new("june", crate::crate_version());
    let mut messages = messages();
    loop {
        let message = tokio::select! {
            message = messages.recv() => message,
            () = ended(&mut door.inside) => return Err(CLOSED.to_owned()),
        };
        let Some(message) = message else {
            return Ok(());
        };
        let told = match server.read(&message) {
            None => continue,
            Some(Err(told)) => told,
            Some(Ok(heard)) => door.answer(&server, heard).await,
        };
        let mut out = std::io::stdout().lock();
        if writeln!(out, "{told}").and_then(|()| out.flush()).is_err() {
            return Ok(());
        }
    }
}

/// The lines of standard input. One that is too long is the last, since what
/// follows it cannot be told apart.
fn messages() -> Receiver<Vec<u8>> {
    let (send, messages) = mpsc::channel(8);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        let most = MAX_MESSAGE_BYTES as u64 + 1;
        loop {
            let mut line = Vec::new();
            let read = input.by_ref().take(most).read_until(b'\n', &mut line);
            if !matches!(read, Ok(1..)) {
                return;
            }
            let cut = line.len() > MAX_MESSAGE_BYTES;
            let blank = line.trim_ascii().is_empty();
            if (!blank && send.blocking_send(line).is_err()) || cut {
                return;
            }
        }
    });
    messages
}

/// Returns once June lets go of the visit; never while there is none.
async fn ended(inside: &mut Option<Incoming>) {
    match inside {
        None => std::future::pending().await,
        Some(stream) => while let Some(Ok(_)) = stream.frame().await {},
    }
}

struct Door {
    http: HttpClient,
    june: Endpoint,
    /// The conversation that holds what the visitor does.
    id: String,
    /// The stream that June keeps open while the visitor is in.
    inside: Option<Incoming>,
}

impl Door {
    async fn answer(&mut self, server: &Server<'_>, heard: Heard) -> String {
        let Heard { id, asked, who } = heard;
        if self.inside.is_none()
            && let Err(why) = self.enter(who.as_deref().unwrap_or_default()).await
        {
            return server::refused(&id, &why);
        }
        let told = match asked {
            Asked::Hello => Ok(server.hello(&id, HOW)),
            Asked::Ping => Ok(server::pong(&id)),
            Asked::Tools => self.tools().await.map(|tools| server::tools(&id, &tools)),
            Asked::Call { name, arguments } => {
                let call = json!({ "name": name, "arguments": arguments });
                let told = self.call(&call).await;
                told.map(|told| {
                    let text = told["text"].as_str().unwrap_or_default();
                    server::told(&id, text, told["isError"] == true)
                })
            }
        };
        told.unwrap_or_else(|why| server::refused(&id, &why))
    }

    /// Goes in under the name `who`, which puts up the person's sign.
    async fn enter(&mut self, who: &str) -> Result<(), String> {
        let path = format!("threads/{}/visit", self.id);
        let response = self.post(&path, &json!({ "who": who })).await?;
        if !response.status.is_success() {
            return Err(answer(response).await.err().unwrap_or_default());
        }
        self.inside = Some(response.body);
        Ok(())
    }

    async fn tools(&self) -> Result<Value, String> {
        let url = self.url("visits/tools");
        answer(self.http.get_with(&url, &self.headers(), None).await?).await
    }

    async fn call(&self, call: &Value) -> Result<Value, String> {
        let path = format!("threads/{}/visit/call", self.id);
        answer(self.post(&path, call).await?).await
    }

    async fn post(&self, path: &str, body: &Value) -> Result<crate::net::HttpResponse, String> {
        let body = body.to_string().into_bytes();
        let (url, headers) = (self.url(path), self.headers());
        self.http.post_json(&url, body, &headers, None).await
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}/api/{path}", self.june.port)
    }

    fn headers(&self) -> [(&'static str, String); 1] {
        [("x-june-token", self.june.token.clone())]
    }
}
