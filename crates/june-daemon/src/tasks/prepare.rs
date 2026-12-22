//! Resolve both chat and explicit tasks from the same vault library.
use super::{HttpError, facts, transcript};
use crate::catalog::{Catalog, Routine};
use crate::chat::Limits;
use crate::providers::Route;
use crate::{console, prices, readiness, vault};
use june_core::Thread;
use june_harness::node::spec::{Autonomy, Egress};
use june_harness::node::{Library, LibraryError, Model, RunSpec, compile};
use june_harness::schedule::Slot;
use june_harness::task::{Meter, Pricing, Record, Remote, Scope, Task};
use june_llm::Protocol;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

/// What a start asks for.
pub(super) struct Start {
    pub(super) route: String,
    pub(super) model: String,
    target: String,
    pub(super) request: Option<String>,
    pub(super) variables: BTreeMap<String, Value>,
    /// The agent profile's id; none runs the default profile.
    profile: Option<String>,
    /// The task carries the earlier turns of the conversation on its node.
    continues: bool,
    disable_thinking: bool,
    /// What the conversation is called if the task begins it.
    pub(super) title: String,
    /// The routine slot whose claim opens the conversation; none opens it
    /// for the person.
    pub(super) slot: Option<Slot>,
}

impl Start {
    pub(super) fn parse(body: &Value) -> Result<Self, HttpError> {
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
            profile: profile(body)?,
            continues,
            disable_thinking,
            title: vault::UNTITLED.to_owned(),
            slot: None,
        })
    }

    pub(super) fn turn(body: &Value) -> Result<Self, HttpError> {
        let field = |key: &str| {
            body.get(key)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| HttpError::new(400, "route, model and text are required"))
        };
        let model = field("model")?;
        if model.is_empty() {
            return Err(HttpError::new(400, "model is required"));
        }
        Ok(Self {
            route: field("route")?,
            model,
            target: console::NODE.into(),
            request: Some(field("text")?),
            variables: BTreeMap::new(),
            profile: profile(body)?,
            continues: true,
            disable_thinking: false,
            title: vault::UNTITLED.to_owned(),
            slot: None,
        })
    }

    /// The task `routine` starts in `slot`.
    pub(super) fn routine(routine: &Routine, slot: Slot) -> Self {
        Self {
            route: routine.route.clone(),
            model: routine.model.clone(),
            target: routine.target.clone(),
            request: None,
            variables: routine.variables.clone(),
            profile: routine.profile.clone(),
            continues: false,
            disable_thinking: false,
            title: routine.title.clone(),
            slot: Some(slot),
        }
    }

    /// The task that `records` begin with, to compile it once more. It
    /// names no route or model, since a decision asks none.
    pub(super) fn decided(records: &[Record]) -> Option<Self> {
        let Some(Record::Started {
            target, variables, ..
        }) = records.first()
        else {
            return None;
        };
        let profile = records.iter().find_map(|record| match record {
            Record::Scope(scope) => scope.profile.clone(),
            _ => None,
        });
        Some(Self {
            route: String::new(),
            model: String::new(),
            target: target.clone(),
            request: None,
            variables: variables.clone(),
            profile,
            continues: false,
            disable_thinking: false,
            title: vault::UNTITLED.to_owned(),
            slot: None,
        })
    }

    /// The target compiled for `route` as [`resolve`](Self::resolve) does,
    /// refused when its egress does not allow
    /// where the route sends, when the route leaves this device for a model
    /// without a known price, whose spend no money limit can hold, or when
    /// a routine would start a target that asks the person first; one route
    /// serves every request of the task, summaries included. The facts of
    /// now follow the instructions and hold for the whole task; the prompt
    /// ID names the instructions alone, so a new day does not change it.
    pub(super) async fn compile(
        &self,
        root: Option<&Path>,
        route: &Route,
        limits: Limits,
        catalog: &Catalog,
    ) -> Result<RunSpec, HttpError> {
        let mut spec = self.resolve(root, limits, catalog).await?;
        let (destination, place) = if route.leaves_device {
            (Egress::Remote, "leaves this device")
        } else {
            (Egress::Local, "stays on this device")
        };
        if !spec.bounds.egress.contains(&destination) {
            return Err(HttpError::new(
                403,
                format!(
                    "node `{}` does not allow route `{}`, which {place}",
                    self.target, route.id
                ),
            ));
        }
        if self.slot.is_some() && spec.bounds.autonomy == Autonomy::Ask {
            return Err(HttpError::new(
                403,
                format!(
                    "node `{}` asks the person before it acts, so no routine may start it",
                    self.target
                ),
            ));
        }
        if prices::pricing(route, &self.model) == Pricing::Unknown {
            return Err(HttpError::new(
                403,
                format!(
                    "model `{}` on route `{}` has no known price, so node `{}` cannot keep its money limit",
                    self.model, route.id, self.target
                ),
            ));
        }
        let tools = !spec.config.tools.is_empty();
        let root = root.map(Path::to_owned);
        let facts = tokio::task::spawn_blocking(move || {
            facts::now(tools, &readiness::limits(root.as_deref()))
        })
        .await
        .map_err(HttpError::internal)?;
        let system = spec.config.system.get_or_insert_default();
        if !system.is_empty() {
            system.push_str("\n\n");
        }
        system.push_str(&facts);
        Ok(spec)
    }

    /// The target compiled from the vault's library under the named profile
    /// and the grants of now, refused when the catalog has no such profile.
    pub(super) async fn resolve(
        &self,
        root: Option<&Path>,
        limits: Limits,
        catalog: &Catalog,
    ) -> Result<RunSpec, HttpError> {
        let profile = self.profile.as_deref().map(|id| {
            catalog
                .find_profile(id)
                .ok_or_else(|| HttpError::new(400, format!("unknown profile `{id}`")))
        });
        let profile = profile.transpose()?;
        let library = library(root, self.target == console::NODE)
            .await?
            .map_err(|errors| refused("the skill library", &errors))?;
        let names: BTreeSet<String> = self.variables.keys().cloned().collect();
        let model = Model {
            name: &self.model,
            max_tokens: limits.cap,
            disable_thinking: self.disable_thinking,
            context: limits.context,
        };
        catalog
            .compile(&names, |host| {
                compile(&library, &self.target, profile, model, host)
            })
            .map_err(|errors| refused(&format!("node `{}`", self.target), &errors))
    }

    /// The task, scoped to `key_id` when its requests leave the device and
    /// to its profile when it names one, and how many earlier exchanges it
    /// leaves out because they ran under another scope. Every remote route
    /// needs a key; only the preview, which records nothing, may pass none,
    /// and then shares no exchange.
    pub(super) fn task(
        &self,
        spec: RunSpec,
        protocol: Protocol,
        records: &[Record],
        thread: Option<&Thread>,
        route: &Route,
        key_id: Option<&str>,
    ) -> (Task, usize) {
        let price = prices::pricing(route, &self.model);
        let mut task = Task::new(spec, Meter { protocol, price });
        let local = !route.leaves_device;
        let remote = key_id.filter(|_| !local).map(|account| Remote {
            route: route.id.to_owned(),
            account: account.to_owned(),
        });
        let scope = (remote.is_some() || self.profile.is_some()).then(|| Scope {
            remote,
            profile: self.profile.clone(),
        });
        let mut withheld = 0;
        if self.continues {
            let history;
            (history, withheld) = transcript::select(
                thread,
                records,
                &self.target,
                scope.as_ref(),
                local,
                self.request.as_deref(),
            );
            task = task.continuing(history);
        }
        if let Some(scope) = scope {
            task = task.scoped(scope);
        }
        (task, withheld)
    }
}

/// The agent profile a start names, if any.
fn profile(body: &Value) -> Result<Option<String>, HttpError> {
    match body.get("profile") {
        None => Ok(None),
        Some(Value::String(id)) => Ok(Some(id.clone())),
        Some(_) => Err(HttpError::new(400, "profile must be a string")),
    }
}

/// The skills of the vault at `root`, or what is wrong with them. For `chat`
/// June's own stand in where the vault has none: a preview must work before
/// the console has seeded a new vault, without writing it.
pub(crate) async fn library(
    root: Option<&Path>,
    chat: bool,
) -> Result<Result<Library, Vec<LibraryError>>, HttpError> {
    let skills = root.map(|root| root.join("skills"));
    let files = tokio::task::spawn_blocking(move || match skills {
        Some(dir) => skill_files(&dir),
        None => Ok(Vec::new()),
    })
    .await
    .map_err(HttpError::internal)?
    .map_err(HttpError::internal)?;
    let mut pairs: Vec<_> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    if chat {
        if pairs.is_empty() {
            pairs.extend(console::CORE);
        }
        if !pairs.iter().any(|(path, _)| path.starts_with("chat/")) {
            pairs.extend(console::CHAT);
        }
    }
    Ok(Library::load(&pairs))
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
