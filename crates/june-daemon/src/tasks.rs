//! Tasks over HTTP. A start compiles a node of the vault's skill library
//! for the chosen model, takes the conversation's journal and runs the task
//! on a blocking thread through the owner, with the vault's receipt log as
//! its gate. One task runs per conversation; its items reach clients on the
//! conversation's event stream. With `"continue": true` the task carries
//! the conversation's earlier turns on the same node. An interrupt turns
//! the task's switch on.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use june_harness::node::{Host, Library, Model as Profile, compile};
use june_harness::task::{Meter, Task, history, text_history};
use june_runtime::Tools;
use serde_json::Value;
use tokio::runtime::Handle;
use tokio::sync::{Notify, watch};

use crate::chat::Chat;
use crate::live::Hub;
use crate::owner::{Conversation, Ports, ProviderModel, ReceiptLog};
use crate::web::HttpError;
use crate::{console, transcript, vault};

/// The interrupt switch of each conversation with a running task.
#[derive(Default)]
pub struct Running {
    switches: Mutex<HashMap<String, watch::Sender<bool>>>,
    /// Woken as each task lets go of its conversation.
    ended: Notify,
}

impl Running {
    fn switches(&self) -> std::sync::MutexGuard<'_, HashMap<String, watch::Sender<bool>>> {
        self.switches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn end(&self, id: &str) {
        self.switches().remove(id);
        self.ended.notify_waiters();
    }

    /// Asks every running task to stop and returns once each has written
    /// its thread, so a closing daemon loses no turn.
    pub async fn stop_all(&self) {
        loop {
            let mut ended = std::pin::pin!(self.ended.notified());
            ended.as_mut().enable();
            {
                let switches = self.switches();
                if switches.is_empty() {
                    return;
                }
                for switch in switches.values() {
                    switch.send_replace(true);
                }
            }
            ended.await;
        }
    }

    /// Asks the task running on conversation `id` to stop.
    pub fn interrupt(&self, id: &str) -> Result<(), HttpError> {
        match self.switches().get(id) {
            Some(switch) => {
                switch.send_replace(true);
                Ok(())
            }
            None => Err(HttpError::new(
                409,
                "no task is running in this conversation",
            )),
        }
    }
}

/// What a start asks for.
struct Start {
    route: String,
    model: String,
    target: String,
    request: Option<String>,
    variables: BTreeMap<String, Value>,
    /// The task carries the earlier turns of the conversation on its node.
    continues: bool,
    disable_thinking: bool,
}

impl Start {
    fn parse(body: &Value) -> Result<Self, HttpError> {
        let text = |key: &str| body.get(key).and_then(Value::as_str).map(str::to_owned);
        let (Some(route), Some(model), Some(target)) =
            (text("route"), text("model"), text("target"))
        else {
            return Err(HttpError::new(400, "route, model and target are required"));
        };
        let variables = match body.get("variables") {
            None => BTreeMap::new(),
            Some(Value::Object(map)) => map.clone().into_iter().collect(),
            Some(_) => return Err(HttpError::new(400, "variables must be an object")),
        };
        let continues = match body.get("continue") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(HttpError::new(400, "continue must be true or false")),
        };
        let disable_thinking = match body.get("disableThinking") {
            None | Some(Value::Bool(false)) => false,
            Some(Value::Bool(true)) if route == "ollama" => true,
            Some(Value::Bool(true)) => {
                return Err(HttpError::new(
                    400,
                    "disabling thinking requires the Ollama route",
                ));
            }
            Some(_) => return Err(HttpError::new(400, "disableThinking must be true or false")),
        };
        Ok(Self {
            route,
            model,
            target,
            request: text("request"),
            variables,
            continues,
            disable_thinking,
        })
    }
}

/// Starts a task on conversation `id` in the vault at `root`. It returns
/// once the conversation is held and its switch registered, so a second
/// start gets 409 and an interrupt reaches the task.
pub async fn start(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    id: String,
    body: &Value,
) -> Result<(), HttpError> {
    let start = Start::parse(body)?;
    let (provider, cap, http) = chat.task_model(&start.route, &start.model).await?;
    let skills = root.join("skills");
    let files = tokio::task::spawn_blocking(move || skill_files(&skills))
        .await
        .map_err(HttpError::internal)?
        .map_err(HttpError::internal)?;
    let pairs: Vec<(&str, &str)> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    let library = Library::load(&pairs).map_err(|errors| refused("the skill library", &errors))?;
    let names: BTreeSet<String> = start.variables.keys().cloned().collect();
    let none = BTreeSet::new();
    let host = Host {
        registry: &[],
        granted: &none,
        variables: &names,
        checks: &none,
    };
    let profile = Profile {
        name: &start.model,
        max_tokens: cap,
        disable_thinking: start.disable_thinking,
        context: None,
    };
    let spec = compile(&library, &start.target, profile, host)
        .map_err(|errors| refused(&format!("node `{}`", start.target), &errors))?;
    let meter = Meter {
        protocol: provider.protocol,
        price: None,
    };
    let reservation = chat.reserve_turn(&id)?;
    let (held, path) = (root.clone(), id.clone());
    let conversation = tokio::task::spawn_blocking(move || Conversation::open(&held, &path))
        .await
        .map_err(HttpError::internal)?
        .map_err(|error| match error.kind() {
            io::ErrorKind::WouldBlock => {
                HttpError::new(409, "a task is running in this conversation")
            }
            io::ErrorKind::InvalidInput => HttpError::new(400, error.to_string()),
            _ => HttpError::internal(error),
        })?;
    let mut task = Task::new(spec, meter);
    if start.continues {
        let mut entries = Vec::new();
        if start.target == console::NODE
            && !provider.route.leaves_device
            && let Some(thread) = vault::find_thread(&root, &id).await
        {
            entries = text_history(transcript::opening_turns(&thread));
        }
        entries.extend(history(conversation.records(), &start.target));
        task = task.continuing(entries);
    }
    let (switch, interrupt) = watch::channel(false);
    running.switches().insert(id.clone(), switch);
    let handle = Handle::current();
    tokio::task::spawn_blocking(move || {
        let mut conversation = conversation;
        let mut gate = ReceiptLog::new(&root, handle.clone(), &id, &provider);
        let on = interrupt.clone();
        let mut model = ProviderModel::new(handle.clone(), http, provider)
            .interruptible(interrupt)
            .streaming(hub, id.clone());
        let ports = Ports {
            model: &mut model,
            gate: &mut gate,
            tools: &mut Tools::new(),
            check: &mut |_| BTreeMap::new(),
            interrupted: &|| *on.borrow(),
        };
        let Start {
            variables,
            request,
            model: name,
            ..
        } = start;
        if let Err(error) = conversation.run(task, variables, request, ports) {
            eprintln!("june: a task in conversation {id} stopped: {error}");
        }
        // Written while the conversation is held, so the next task waits.
        let records = conversation.records();
        let thread = transcript::write(&root, &id, records, conversation.sent(), &name);
        if let Err(error) = handle.block_on(thread) {
            eprintln!("june: the thread of conversation {id} was not written: {error}");
        }
        // The switch goes before the journal's lock, so a later start
        // never finds this task's switch.
        running.end(&id);
        drop(conversation);
        drop(reservation);
    });
    Ok(())
}

/// A 400 that lists what is wrong with `what`.
fn refused(what: &str, errors: &[impl std::fmt::Display]) -> HttpError {
    let list: Vec<String> = errors.iter().map(ToString::to_string).collect();
    HttpError::new(400, format!("{what} does not compile: {}", list.join("; ")))
}

/// Each skill folder's `SKILL.md` and `node.json`, keyed by folder; no
/// folder is an empty library.
fn skill_files(skills: &Path) -> io::Result<Vec<(String, String)>> {
    let entries = match std::fs::read_dir(skills) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries?,
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let folder = entry.file_name().to_string_lossy().into_owned();
        for name in ["SKILL.md", "node.json"] {
            match std::fs::read_to_string(entry.path().join(name)) {
                Ok(text) => files.push((format!("{folder}/{name}"), text)),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(files)
}
