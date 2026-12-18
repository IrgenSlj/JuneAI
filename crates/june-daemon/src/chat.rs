//! One streamed turn, from label to durable assistant turn, plus the thread
//! routes that create and branch conversations. The order and the points where
//! it can stop match the retired TypeScript reference (tag `workspace-final`,
//! `packages/engine/src/turn.ts`) exactly.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use http_body_util::BodyExt;
use june_core::{
    IdKind, IdState, ReceiptDraft, Role, Thread, Turn, build_send_plan, is_thread_id, next_turn_id,
    parse_thread, serialize_thread, thread_path,
};
use june_llm::{Event, Failure, Input, Message, Part, StopReason, Usage};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::net::{HttpClient, describe};
use crate::providers::{self, Preset, Provider, Route};
use crate::secrets::{Account, Secrets};
use crate::{clock, config, receipts, vault, web};

pub struct Chat {
    vault: Arc<vault::VaultState>,
    config_dir: PathBuf,
    http: HttpClient,
    secrets: Arc<dyn Secrets>,
    ollama_url: Option<String>,
    preset_override: Option<Vec<Preset>>,
    // (route, model) to the model's listed output cap, filled by listings.
    caps: Mutex<HashMap<(String, String), u32>>,
    ids: Mutex<IdState>,
    busy: Mutex<HashSet<String>>,
    locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

pub struct TurnStream(pub mpsc::Receiver<Bytes>);

impl Chat {
    pub fn new(
        vault: Arc<vault::VaultState>,
        config_dir: PathBuf,
        ollama_url: Option<String>,
        secrets: Arc<dyn Secrets>,
        http: HttpClient,
        preset_override: Option<Vec<Preset>>,
    ) -> Self {
        Self {
            vault,
            config_dir,
            http,
            secrets,
            ollama_url,
            preset_override,
            caps: Mutex::new(HashMap::new()),
            ids: Mutex::new(IdState::new()),
            busy: Mutex::new(HashSet::new()),
            locks: Mutex::new(HashMap::new()),
        }
    }

    fn new_id(&self, kind: IdKind) -> String {
        let random = u128::from_be_bytes(crate::random::bytes()) & ((1_u128 << 80) - 1);
        self.ids
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .next(kind, clock::now_ms(), random)
            .expect("the current time fits a ULID")
    }

    fn lock_for(&self, thread_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self
            .locks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // A mutex is only ever cloned while this map is locked, so a strong
        // count of one means no task holds or waits on it and the entry can go.
        locks.retain(|_, mutex| Arc::strong_count(mutex) > 1);
        locks
            .entry(thread_id.to_owned())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    /// The preset table: the override when a test or the sandbox set one.
    fn presets(&self) -> Vec<Preset> {
        match &self.preset_override {
            Some(presets) => presets.clone(),
            None => providers::presets(self.ollama_url.as_deref()),
        }
    }

    /// The preset for a route. Reads no key.
    fn preset(&self, route_id: &str) -> Result<Preset, web::HttpError> {
        self.presets()
            .into_iter()
            .find(|preset| preset.route.id == route_id)
            .ok_or_else(|| web::HttpError::new(404, format!("no route called {route_id}")))
    }

    /// A route ready to send, with its key when it takes one. A key is read
    /// only for a preset whose base URL is bound to its own host.
    async fn provider(&self, route_id: &str) -> Result<Provider, web::HttpError> {
        let preset = self.preset(route_id)?;
        let mut key = None;
        if preset.needs_key {
            providers::check_key_binding(&preset)
                .map_err(|message| web::HttpError::new(400, message))?;
            let account = Account::for_route(preset.route.id)
                .map_err(|error| web::HttpError::new(400, error.to_string()))?;
            let secrets = self.secrets.clone();
            let place = secrets.place();
            let read = tokio::task::spawn_blocking(move || secrets.get(&account))
                .await
                .map_err(|error| web::HttpError::new(503, error.to_string()))?;
            match read {
                Ok(Some(secret)) => key = Some(secret),
                Ok(None) => {
                    return Err(web::HttpError::new(
                        400,
                        format!(
                            "{} needs an API key; add one with `june key set {}`",
                            preset.route.name, preset.route.id
                        ),
                    ));
                }
                Err(error) => {
                    return Err(web::HttpError::new(
                        503,
                        format!(
                            "could not read the {} key from {place}: {error}",
                            preset.route.name
                        ),
                    ));
                }
            }
        }
        Ok(Provider {
            route: preset.route,
            base_url: preset.base_url,
            protocol: preset.protocol,
            key,
        })
    }

    pub fn route_exists(&self, route_id: &str) -> bool {
        self.presets()
            .iter()
            .any(|preset| preset.route.id == route_id)
    }

    pub async fn provider_infos(&self) -> Vec<Value> {
        providers::provider_infos(&self.http, &self.presets(), &self.secrets).await
    }

    /// Sorted ids, with names and limits where the provider gave them. Any
    /// failure to list reads as an empty list; a missing key or a refused
    /// binding is an error.
    pub async fn models(&self, route_id: &str) -> Result<Value, web::HttpError> {
        let provider = self.provider(route_id).await?;
        let models = provider
            .list_models(&self.http)
            .await
            .map_err(|message| web::HttpError::new(504, message))?;
        {
            let mut caps = self
                .caps
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for model in &models {
                if let Some(cap) = model.max_output {
                    caps.insert((route_id.to_owned(), model.id.clone()), cap);
                }
            }
        }
        let details: Vec<Value> = models
            .iter()
            .map(|model| {
                let mut object = Map::new();
                object.insert("id".to_owned(), json!(model.id));
                if let Some(name) = &model.display_name {
                    object.insert("name".to_owned(), json!(name));
                }
                if let Some(window) = model.context_window {
                    object.insert("contextWindow".to_owned(), json!(window));
                }
                if let Some(cap) = model.max_output {
                    object.insert("maxOutput".to_owned(), json!(cap));
                }
                Value::Object(object)
            })
            .collect();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        Ok(json!({ "models": ids, "details": details }))
    }

    /// The provider, the listed output cap and the client a task on
    /// `route_id` and `model` uses.
    pub(crate) async fn task_model(
        &self,
        route_id: &str,
        model: &str,
    ) -> Result<(Provider, Option<u32>, HttpClient), web::HttpError> {
        let provider = self.provider(route_id).await?;
        Ok((provider, self.cap_for(route_id, model), self.http.clone()))
    }

    fn cap_for(&self, route_id: &str, model: &str) -> Option<u32> {
        self.caps
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&(route_id.to_owned(), model.to_owned()))
            .copied()
    }

    /// The label for a draft, in an existing thread or one not created yet.
    /// Sends nothing, writes nothing.
    pub fn label(&self, thread: Option<&Thread>, request: &Value) -> Result<Value, web::HttpError> {
        let Some((route_id, model, text)) = request_fields(request) else {
            return Err(web::HttpError::new(
                400,
                "route, model and text are required",
            ));
        };
        let preset = self.preset(route_id)?;
        let empty = Thread {
            id: "th_new".to_owned(),
            title: String::new(),
            source: "june".to_owned(),
            source_id: None,
            lane: None,
            started: None,
            updated: None,
            parent: None,
            turns: Vec::new(),
        };
        let plan = build_send_plan(thread.unwrap_or(&empty), text);
        Ok(label_json(&preset.route, model, &plan))
    }

    pub async fn create_thread(&self, request: &Value) -> Result<Value, web::HttpError> {
        let root = self
            .vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))?;
        let raw = request.get("title").and_then(Value::as_str);
        let title = match raw {
            Some(title) if !title.trim().is_empty() => truncate_utf16(title.trim(), 200),
            _ => "New conversation".to_owned(),
        };
        let now = clock::now_iso();
        let thread = Thread {
            id: self.new_id(IdKind::Thread),
            title,
            source: "june".to_owned(),
            source_id: None,
            lane: None,
            started: Some(now.clone()),
            updated: Some(now),
            parent: None,
            turns: Vec::new(),
        };
        let path = thread_path(&thread);
        if vault::read_file(&root, &path).await.is_some() {
            return Err(web::HttpError::new(
                500,
                format!("a thread already exists at {path}"),
            ));
        }
        vault::write_file(&root, &path, &serialize_thread(&thread))
            .await
            .map_err(web::HttpError::internal)?;
        Ok(vault::created_json(&thread))
    }

    pub async fn branch_thread(
        &self,
        thread_id: &str,
        request: &Value,
    ) -> Result<Value, web::HttpError> {
        let Some(turn_id) = request.get("turn").and_then(Value::as_str) else {
            return Err(web::HttpError::new(400, "turn is required"));
        };
        let root = self
            .vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))?;
        let Some((_, _, source)) = vault::find_thread_file(&root, thread_id).await else {
            return Err(web::HttpError::new(404, "no such thread"));
        };
        let Some(index) = source.turns.iter().position(|turn| turn.id == turn_id) else {
            return Err(web::HttpError::new(
                400,
                format!("no turn {turn_id} in this thread"),
            ));
        };
        let now = clock::now_iso();
        let thread = Thread {
            id: self.new_id(IdKind::Thread),
            title: format!("{} (branch)", source.title),
            source: "june".to_owned(),
            source_id: None,
            lane: source.lane.clone(),
            started: Some(now.clone()),
            updated: Some(now),
            parent: Some(format!("{}#{turn_id}", source.id)),
            turns: source.turns[..=index].to_vec(),
        };
        let path = thread_path(&thread);
        vault::write_file(&root, &path, &serialize_thread(&thread))
            .await
            .map_err(web::HttpError::internal)?;
        Ok(vault::created_json(&thread))
    }

    /// Validate, reserve the thread and start streaming. Errors here are HTTP
    /// responses before any bytes stream; after that, failures arrive as frames.
    pub async fn send_turn(
        self: Arc<Self>,
        thread_id: String,
        request: &Value,
    ) -> Result<TurnStream, web::HttpError> {
        let Some((route_id, model, text)) = request_fields(request) else {
            return Err(web::HttpError::new(
                400,
                "route, model and text are required",
            ));
        };
        if model.is_empty() {
            return Err(web::HttpError::new(
                400,
                "route, model and text are required",
            ));
        }
        if !is_thread_id(&thread_id) {
            return Err(web::HttpError::new(404, "no such thread"));
        }
        let root = self
            .vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))?;
        let Some((path, _, thread)) = vault::find_thread_file(&root, &thread_id).await else {
            return Err(web::HttpError::new(404, "no such thread"));
        };
        if thread.source != "june" {
            return Err(web::HttpError::new(
                409,
                "This conversation was imported, so it stays as it was. Continue it as a new branch.",
            ));
        }
        let provider = self.provider(route_id).await?;
        let guard = self.reserve_turn(&thread_id)?;
        let (sender, receiver) = mpsc::channel(64);
        let chat = self.clone();
        let model = model.to_owned();
        let text = text.to_owned();
        tokio::spawn(async move {
            run_turn(
                TurnRun {
                    chat,
                    root,
                    path,
                    provider,
                    model,
                    text,
                },
                sender,
                guard,
            )
            .await;
        });
        Ok(TurnStream(receiver))
    }

    /// Hold a conversation until its streamed turn or task finishes saving.
    pub(crate) fn reserve_turn(
        self: &Arc<Self>,
        thread_id: &str,
    ) -> Result<BusyGuard, web::HttpError> {
        let mut busy = self
            .busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !busy.insert(thread_id.to_owned()) {
            return Err(web::HttpError::new(
                409,
                "a reply is still arriving in this thread; wait for it to finish",
            ));
        }
        Ok(BusyGuard {
            chat: Arc::clone(self),
            thread_id: thread_id.to_owned(),
        })
    }
}

pub(crate) struct BusyGuard {
    chat: Arc<Chat>,
    thread_id: String,
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.chat
            .busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.thread_id);
    }
}

fn request_fields(request: &Value) -> Option<(&str, &str, &str)> {
    Some((
        request.get("route")?.as_str()?,
        request.get("model")?.as_str()?,
        request.get("text")?.as_str()?,
    ))
}

fn label_json(route: &Route, model: &str, plan: &june_core::SendPlan) -> Value {
    let mut object = Map::new();
    object.insert(
        "route".to_owned(),
        serde_json::to_value(route).expect("routes serialize"),
    );
    object.insert("model".to_owned(), json!(model));
    object.insert(
        "parts".to_owned(),
        serde_json::to_value(&plan.parts).expect("label parts serialize"),
    );
    object.insert("noteIds".to_owned(), json!([]));
    object.insert("totalChars".to_owned(), json!(plan.total_chars));
    Value::Object(object)
}

fn truncate_utf16(text: &str, max: usize) -> String {
    let mut units = 0;
    let mut out = String::new();
    for character in text.chars() {
        let width = character.len_utf16();
        if units + width > max {
            break;
        }
        units += width;
        out.push(character);
    }
    out
}

struct TurnRun {
    chat: Arc<Chat>,
    root: PathBuf,
    path: String,
    provider: Provider,
    model: String,
    text: String,
}

async fn run_turn(run: TurnRun, sender: mpsc::Sender<Bytes>, guard: BusyGuard) {
    let _guard = guard;
    let TurnRun {
        chat,
        root,
        path,
        provider,
        model,
        text,
    } = run;
    if text.trim().is_empty() {
        send_error(&sender, "input", "the message is empty").await;
        send_done(&sender).await;
        return;
    }

    // 1. Load and assemble.
    let Some(snapshot) = vault::read_file(&root, &path).await else {
        send_error(&sender, "thread", &format!("no thread at {path}")).await;
        send_done(&sender).await;
        return;
    };
    let thread = match parse_thread(&snapshot) {
        Ok(thread) => thread,
        Err(error) => {
            send_error(&sender, "thread", &format!("thread file: {error}")).await;
            send_done(&sender).await;
            return;
        }
    };

    // 2. The label, from the exact messages that will be sent.
    let plan = build_send_plan(&thread, &text);
    let label = label_json(&provider.route, &model, &plan);
    if !send_frame(&sender, &json!({ "type": "label", "label": label })).await {
        return;
    }

    // 3-4. Under the thread's lock: nothing changed, receipt, then user turn.
    let user_turn_id = next_turn_id(&thread);
    let sent_at = clock::now_iso();
    let user_turn = Turn {
        id: user_turn_id.clone(),
        role: Role::User,
        at: Some(sent_at.clone()),
        model: None,
        meta: None,
        text: text.clone(),
    };
    let mut receipt_seq = 0_u64;
    let failure = {
        let lock = chat.lock_for(&thread.id);
        let _locked = lock.lock().await;
        let current = vault::read_file(&root, &path).await;
        if current.as_deref() != Some(snapshot.as_str()) {
            Some((
                "thread".to_owned(),
                "nothing was sent: this thread changed while the message was being prepared; send it again".to_owned(),
            ))
        } else {
            let draft = ReceiptDraft {
                kind: "send".to_owned(),
                actor: "june".to_owned(),
                targets: vec![thread.id.clone(), format!("{}#{user_turn_id}", thread.id)],
                payload: json!({ "model": &model, "messages": &plan.messages }),
                meta: Some(
                    [
                        ("route".to_owned(), json!(provider.route.id)),
                        ("host".to_owned(), json!(provider.route.host)),
                        ("model".to_owned(), json!(model)),
                        (
                            "leavesDevice".to_owned(),
                            json!(provider.route.leaves_device),
                        ),
                        ("chars".to_owned(), json!(plan.total_chars)),
                    ]
                    .into_iter()
                    .collect(),
                ),
            };
            match receipts::append(&root, draft).await {
                Ok(receipt) => receipt_seq = receipt.seq,
                Err(error) => {
                    return turn_failure(
                        &sender,
                        "receipt",
                        &format!("nothing was sent: the receipt could not be written ({error})"),
                    )
                    .await;
                }
            }
            let mut updated = thread.clone();
            updated.updated = Some(sent_at.clone());
            updated.turns.push(user_turn);
            match vault::write_file(&root, &path, &serialize_thread(&updated)).await {
                Ok(()) => None,
                Err(error) => {
                    // The preflight receipt exists but no provider contact happened.
                    // Record the aborted outcome so the audit trail is not ambiguous.
                    // It targets the thread, not the turn: the turn was never written,
                    // and a retry will create a real turn under the same id.
                    let abort = ReceiptDraft {
                        kind: "send-aborted".to_owned(),
                        actor: "june".to_owned(),
                        targets: vec![thread.id.clone()],
                        payload: json!({ "reason": "user-turn-write-failed" }),
                        meta: Some(
                            [
                                ("route".to_owned(), json!(provider.route.id)),
                                ("host".to_owned(), json!(provider.route.host)),
                                ("model".to_owned(), json!(model)),
                                ("preflightReceipt".to_owned(), json!(receipt_seq)),
                                ("attemptedTurn".to_owned(), json!(user_turn_id)),
                                ("reason".to_owned(), json!("user-turn-write-failed")),
                            ]
                            .into_iter()
                            .collect(),
                        ),
                    };
                    if let Err(abort_error) = receipts::append(&root, abort).await {
                        eprintln!(
                            "june: could not record aborted send after save failure: {abort_error}"
                        );
                    }
                    Some((
                        "save".to_owned(),
                        format!("nothing was sent: your message could not be saved ({error})"),
                    ))
                }
            }
        }
    };
    if let Some((stage, message)) = failure {
        turn_failure(&sender, &stage, &message).await;
        return;
    }

    // 5. Stream. Only a settled provider response makes a reply.
    let request = build_request(
        &model,
        &plan.messages,
        chat.cap_for(provider.route.id, &model),
    );
    let response = match provider.chat(&chat.http, &request).await {
        Ok(response) => response,
        Err(error) => {
            turn_failure(&sender, "provider", &provider.redact(&error)).await;
            return;
        }
    };
    if !response.status.is_success() {
        let message = response
            .error_message(&provider.route.host, 1_000_000)
            .await;
        turn_failure(&sender, "provider", &provider.redact(&message)).await;
        return;
    }

    let mut decoder = june_llm::decoder(provider.protocol);
    let mut events = Vec::new();
    let mut last_usage = Usage::default();
    let mut finished: Option<Message> = None;
    let mut stream_failure: Option<String> = None;
    let idle = response.idle;
    let mut body = response.body;

    loop {
        let frame = tokio::select! {
            _ = sender.closed() => return,
            frame = tokio::time::timeout(idle, body.frame()) => frame,
        };
        let Ok(frame) = frame else {
            stream_failure = Some(format!(
                "{} sent nothing for {}; no reply was saved",
                provider.route.host,
                describe(idle)
            ));
            break;
        };
        let Some(frame) = frame else { break };
        let frame = match frame {
            Ok(frame) => frame,
            Err(error) => {
                stream_failure = Some(format!(
                    "connection to {} broke: {error}",
                    provider.route.host
                ));
                break;
            }
        };
        let Some(data) = frame.data_ref() else {
            continue;
        };
        decoder.push(data, &mut events);
        if !apply_events(&sender, &mut events, &mut last_usage, &mut finished).await {
            return;
        }
        if finished.is_some() {
            break;
        }
    }
    if stream_failure.is_none() && finished.is_none() {
        decoder.finish(&mut events);
        if !apply_events(&sender, &mut events, &mut last_usage, &mut finished).await {
            return;
        }
    }
    if stream_failure.is_none() {
        match finished {
            Some(message)
                if message.failure.is_none()
                    && matches!(
                        message.stop,
                        StopReason::Stop | StopReason::Length | StopReason::ToolUse
                    ) =>
            {
                save_reply(
                    ReplySave {
                        chat: &chat,
                        root: &root,
                        path: &path,
                        thread_id: &thread.id,
                        user_turn_id: &user_turn_id,
                        provider: &provider,
                        model: &model,
                        receipt_seq,
                        usage: message.usage,
                        text: message.text(),
                    },
                    &sender,
                )
                .await;
            }
            Some(Message {
                stop: StopReason::Refusal,
                ..
            }) => {
                stream_failure = Some(format!(
                    "{} declined to answer this. No reply was saved.",
                    provider.route.name
                ))
            }
            Some(Message {
                failure: Some(Failure::Provider(message) | Failure::Malformed(message)),
                ..
            }) => stream_failure = Some(provider.redact(&message)),
            _ => {
                stream_failure = Some(format!(
                    "the stream from {} ended before completion",
                    provider.route.host
                ))
            }
        }
    }
    if let Some(message) = stream_failure {
        turn_failure(&sender, "provider", &message).await;
    }
}

/// The send plan as a model request: tool turns are already filtered out and
/// system turns move to the request's system field.
///
/// `cap` is the model's listed output cap; it replaces the codec default only
/// when it is below `june_llm::DEFAULT_MAX_TOKENS`.
fn build_request(
    model: &str,
    messages: &[june_core::ChatMessage],
    cap: Option<u32>,
) -> june_llm::Request {
    let mut system: Vec<&str> = Vec::new();
    let mut inputs = Vec::new();
    for message in messages {
        match message.role {
            Role::User => inputs.push(Input::User(message.content.clone())),
            Role::Assistant => {
                inputs.push(Input::Assistant(vec![Part::Text(message.content.clone())]))
            }
            Role::System => system.push(&message.content),
            Role::Tool => {}
        }
    }
    june_llm::Request {
        model: model.to_owned(),
        system: (!system.is_empty()).then(|| system.join("\n\n")),
        messages: inputs,
        max_tokens: cap.filter(|cap| *cap < june_llm::DEFAULT_MAX_TOKENS),
        ..june_llm::Request::default()
    }
}

/// Forward decoded events to the client. Returns false when the client left.
async fn apply_events(
    sender: &mpsc::Sender<Bytes>,
    events: &mut Vec<Event>,
    last_usage: &mut Usage,
    finished: &mut Option<Message>,
) -> bool {
    for event in events.drain(..) {
        match event {
            Event::Text { delta, .. } => {
                let sent = send_frame(sender, &json!({ "type": "text", "text": delta })).await;
                if !sent {
                    return false;
                }
            }
            Event::Usage(usage) if usage != *last_usage => {
                *last_usage = usage;
                let mut frame = providers::usage_json(usage);
                frame["type"] = json!("usage");
                if !send_frame(sender, &frame).await {
                    return false;
                }
            }
            Event::Done(message) => *finished = Some(message),
            _ => {}
        }
    }
    true
}

struct ReplySave<'a> {
    chat: &'a Chat,
    root: &'a Path,
    path: &'a str,
    thread_id: &'a str,
    user_turn_id: &'a str,
    provider: &'a Provider,
    model: &'a str,
    receipt_seq: u64,
    usage: Usage,
    text: String,
}

async fn save_reply(save: ReplySave<'_>, sender: &mpsc::Sender<Bytes>) {
    let ReplySave {
        chat,
        root,
        path,
        thread_id,
        user_turn_id,
        provider,
        model,
        receipt_seq,
        usage,
        text,
    } = save;
    let replied_at = clock::now_iso();
    let thread_lock = chat.lock_for(thread_id);
    let _locked = thread_lock.lock().await;
    let Some(current_text) = vault::read_file(root, path).await else {
        turn_failure(
            sender,
            "save",
            &format!("the reply arrived but could not be saved (no thread at {path})"),
        )
        .await;
        return;
    };
    let current = match parse_thread(&current_text) {
        Ok(current) => current,
        Err(error) => {
            turn_failure(
                sender,
                "save",
                &format!("the reply arrived but could not be saved (thread file: {error})"),
            )
            .await;
            return;
        }
    };
    let assistant_id = next_turn_id(&current);
    let mut meta = providers::usage_fields(usage);
    meta.insert("route".to_owned(), json!(provider.route.id));
    meta.insert("receipt".to_owned(), json!(receipt_seq));
    meta.insert("notes".to_owned(), json!([]));
    let assistant = Turn {
        id: assistant_id.clone(),
        role: Role::Assistant,
        at: Some(replied_at.clone()),
        model: Some(model.to_owned()),
        meta: Some(meta),
        text,
    };
    let mut updated = current;
    updated.updated = Some(replied_at);
    updated.turns.push(assistant);
    if let Err(error) = vault::write_file(root, path, &serialize_thread(&updated)).await {
        turn_failure(
            sender,
            "save",
            &format!("the reply arrived but could not be saved ({error})"),
        )
        .await;
        return;
    }
    if let Err(error) = config::save_last_choice(&chat.config_dir, provider.route.id, model).await {
        eprintln!("june: could not save the last model choice: {error}");
    }
    let _ = send_frame(
        sender,
        &json!({
            "type": "saved",
            "threadId": thread_id,
            "userTurn": user_turn_id,
            "assistantTurn": assistant_id,
            "receipt": receipt_seq,
        }),
    )
    .await;
    send_done(sender).await;
}

async fn turn_failure(sender: &mpsc::Sender<Bytes>, stage: &str, message: &str) {
    send_error(sender, stage, message).await;
    send_done(sender).await;
}

async fn send_error(sender: &mpsc::Sender<Bytes>, stage: &str, message: &str) {
    send_frame(
        sender,
        &json!({ "type": "error", "stage": stage, "message": message }),
    )
    .await;
}

async fn send_done(sender: &mpsc::Sender<Bytes>) {
    send_frame(sender, &json!({ "type": "done" })).await;
}

async fn send_frame(sender: &mpsc::Sender<Bytes>, frame: &Value) -> bool {
    let mut text = String::from("data: ");
    text.push_str(&serde_json::to_string(frame).expect("frames serialize"));
    text.push_str("\n\n");
    sender.send(Bytes::from(text)).await.is_ok()
}
