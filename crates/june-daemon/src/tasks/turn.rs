//! The HTTP streaming adapter. Only the owner can release a model request.
//! This adapter adds the draft label and the durable user turn at that gate.

use std::io;
use std::path::{Path, PathBuf};

use june_core::{
    ReceiptDraft, Role, Thread, is_imported, label_parts, next_turn_id, serialize_thread, utf16_len,
};
use june_harness::task::{Effect, Input};
use june_llm::{Input as Wire, Part, Request};
use june_protocol::LeftOut;
use june_runtime::{Follow, Gate};
use serde_json::{Value, json};
use tokio::runtime::Handle;

use super::reads;
use super::{Chat, HttpError, ReceiptLog, Start};
use crate::disk;
use crate::frames::Frames;
use crate::owner::SendGate;
use crate::part::Line;
use crate::route::Route;
use crate::summaries;
use crate::{clock, config, receipts, vault};

/// Run just the pure first step. No owner, credential, journal creation or send.
pub(crate) async fn preview(
    chat: &Chat,
    root: Option<&Path>,
    thread: Option<&Thread>,
    body: &Value,
) -> Result<Value, HttpError> {
    let mut start = Start::turn(body)?;
    start.heed(&chat.config_dir).await;
    let preset = chat.preset(&start.route)?;
    let mut reads = start
        .compile(
            root,
            &preset.route,
            chat.limits(&start.route, &start.model),
            &chat.catalog,
        )
        .await?;
    let records = if let (Some(root), Some(thread)) = (root, thread) {
        let path = vault::journal_path(root, &thread.id);
        tokio::task::spawn_blocking(move || match Follow::open(&path) {
            Ok(mut reader) => reader.read(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(e),
        })
        .await
        .map_err(HttpError::internal)?
        .map_err(HttpError::internal)?
    } else {
        Vec::new()
    };
    let key_id = chat.key_id(&preset).await?;
    let place = root.zip(thread).filter(|_| start.sums_up(&preset.route));
    reads.summary = place.and_then(|(root, thread)| summaries::read(root, &thread.id));
    let (mut task, lines, left_out) = start.task(
        reads,
        preset.protocol,
        &records,
        thread,
        &preset.route,
        key_id.as_deref(),
    );
    let mut effects = Vec::new();
    task.step(
        Input::Start {
            variables: start.variables,
            request: start.request,
        },
        &mut effects,
    );
    match effects.last() {
        Some(Effect::CallModel(request)) => {
            Ok(label(&preset.route, request, thread, &(lines, left_out)))
        }
        _ => Err(HttpError::new(
            409,
            "the chat task did not prepare a model request",
        )),
    }
}

/// Both previews describe the actual request. Keep the conversation counts
/// separate from the compiled instructions so existing clients can read them.
/// `list` is what the model reads, and how many earlier exchanges it does not.
fn label(
    route: &Route,
    request: &Request,
    thread: Option<&Thread>,
    list: &(Vec<Line>, LeftOut),
) -> Value {
    let mut opening = thread
        .filter(|_| !route.leaves_device)
        .into_iter()
        .flat_map(crate::transcript::opening_turns)
        .filter(|turn| matches!(turn.role, Role::User | Role::Assistant));
    let mut messages = request.messages.iter().map(|message| match message {
        Wire::User(text) | Wire::ToolResult { content: text, .. } => utf16_len(text),
        Wire::Assistant(parts) => parts
            .iter()
            .map(|part| match part {
                Part::Text(text) => utf16_len(text),
                _ => 0,
            })
            .sum(),
    });
    let draft = messages.next_back().unwrap_or_default();
    let history = messages.map(|chars| (chars, opening.next().is_some_and(is_imported)));
    let (parts, total) = label_parts(history, draft);
    json!({
        "route": route,
        "model": request.model,
        "parts": parts,
        "noteIds": [],
        "totalChars": total,
        "systemChars": request.system.as_deref().map_or(0,utf16_len),
        "reads": reads::label(&list.0, request),
        "withheld": list.1.withheld,
        "shortened": list.1.shortened,
        "summed": list.1.summed,
    })
}

pub(super) struct Turn {
    pub frames: Frames,
    file: (String, String, Thread),
    config_dir: PathBuf,
    item: String,
    pub stage: &'static str,
    user: Option<String>,
    text: String,
    list: (Vec<Line>, LeftOut),
}

impl Turn {
    pub fn new(
        frames: Frames,
        file: (String, String, Thread),
        before: usize,
        config_dir: PathBuf,
        text: String,
        list: (Vec<Line>, LeftOut),
    ) -> Self {
        Self {
            frames,
            file,
            config_dir,
            item: format!("{}.0", before + 1),
            stage: "thread",
            user: None,
            text,
            list,
        }
    }

    async fn check(&mut self, root: &Path, route: &Route, request: &Request) -> io::Result<()> {
        let (path, snapshot, thread) = &self.file;
        self.frames
            .emit(json!({"type":"label","label":label(route,request,Some(thread),&self.list)}))
            .await;
        if disk::read_file(root, path).await.as_ref() != Some(snapshot) {
            return Err(io::Error::other(
                "the thread changed while preparing the message",
            ));
        }
        self.stage = "receipt";
        Ok(())
    }

    async fn save_user(
        &mut self,
        root: &Path,
        route: &Route,
        model: &str,
        seq: u64,
    ) -> io::Result<()> {
        self.stage = "save";
        let (path, snapshot, thread) = &mut self.file;
        let id = next_turn_id(thread);
        let now = clock::now_iso();
        thread.updated = Some(now.clone());
        thread.turns.push(june_core::Turn {
            id: id.clone(),
            role: june_core::Role::User,
            at: Some(now),
            model: None,
            meta: Some(
                [("item".to_owned(), json!(self.item))]
                    .into_iter()
                    .collect(),
            ),
            text: std::mem::take(&mut self.text),
        });
        let saved = if disk::read_file(root, path).await.as_ref() != Some(snapshot) {
            Err(io::Error::other("the thread changed before save"))
        } else {
            disk::write_file(root, path, &serialize_thread(thread)).await
        };
        if let Err(error) = saved {
            let reason = "user-turn-write-failed";
            let abort = ReceiptDraft {
                kind: "send-aborted".into(),
                actor: "june".into(),
                targets: vec![thread.id.clone()],
                payload: json!({"reason":reason}),
                meta: Some(
                    [
                        ("route", json!(route.id)),
                        ("host", json!(route.host)),
                        ("model", json!(model)),
                        ("preflightReceipt", json!(seq)),
                        ("attemptedTurn", json!(id)),
                        ("reason", json!(reason)),
                    ]
                    .map(|(key, value)| (key.to_owned(), value))
                    .into_iter()
                    .collect(),
                ),
            };
            receipts::append(root, abort).await?;
            return Err(error);
        }
        self.user = Some(id);
        Ok(())
    }

    /// Ends the stream of a message whose change waits for the person: there
    /// is no reply yet, and nothing went wrong.
    pub async fn wait(&self, frames: &Frames, thread: &str, route: &Route, model: &str) {
        config::remember_choice(&self.config_dir, route.id, model).await;
        frames
            .emit(json!({"type":"waits","threadId":thread,"userTurn":self.user}))
            .await;
        frames.emit(json!({"type":"done"})).await;
    }

    pub async fn finish(
        &self,
        frames: &Frames,
        thread: &Thread,
        route: &Route,
        model: &str,
        seq: u64,
    ) {
        if let Some(error) = &frames.error {
            return frames.failure("provider", error).await;
        }
        let reply = thread.turns.iter().rev().find(|t| {
            t.role == june_core::Role::Assistant
                && t.meta
                    .as_ref()
                    .and_then(|m| m.get("receipt"))
                    .and_then(Value::as_u64)
                    == Some(seq)
        });
        let Some(reply) = reply else {
            return frames
                .failure("provider", "the task ended without a saved reply")
                .await;
        };
        config::remember_choice(&self.config_dir, route.id, model).await;
        frames.emit(json!({"type":"saved","threadId":thread.id,"userTurn":self.user,"assistantTurn":reply.id,"receipt":seq})).await;
        frames.emit(json!({"type":"done"})).await;
    }
}

pub(super) struct Admission<'a> {
    pub log: ReceiptLog,
    pub turn: Option<Turn>,
    pub root: &'a Path,
    pub route: &'a Route,
    pub handle: &'a Handle,
}

impl Gate for Admission<'_> {
    fn admit(&mut self, request: &Request) -> io::Result<()> {
        let Some(turn) = self.turn.as_mut().filter(|turn| turn.user.is_none()) else {
            return self.log.admit(request);
        };
        self.handle
            .block_on(turn.check(self.root, self.route, request))?;
        self.log.admit(request)?;
        self.handle
            .block_on(turn.save_user(self.root, self.route, &request.model, self.log.seq))
    }
}

impl SendGate for Admission<'_> {
    fn last(&self) -> Option<&str> {
        self.log.last()
    }
}
