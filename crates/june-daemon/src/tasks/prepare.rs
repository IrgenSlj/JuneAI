//! Resolve both chat and explicit tasks from the same vault library.
use super::reads::{Line, Reads};
use super::{HttpError, facts, transcript};
use crate::catalog::{Catalog, Routine};
use crate::chat::Limits;
use crate::providers::Route;
use crate::{console, local, own, prices, readiness, vault};
use june_agent::ToolDef;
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
    /// Whether June gets to know the person, as they set it.
    pub(super) knows: bool,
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
            None => local::answers_at_once(&route, &model),
            Some(Value::Bool(false)) => false,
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
            knows: false,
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
        let route = field("route")?;
        Ok(Self {
            disable_thinking: local::answers_at_once(&route, &model),
            route,
            model,
            target: console::NODE.into(),
            request: Some(field("text")?),
            variables: BTreeMap::new(),
            profile: profile(body)?,
            continues: true,
            title: vault::UNTITLED.to_owned(),
            slot: None,
            knows: false,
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
            knows: false,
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
            knows: false,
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
    ) -> Result<Reads, HttpError> {
        let spec = self.resolve(root, limits, catalog).await?;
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
        // What June knows of the person stays on this computer, and with the
        // agents that may save for them.
        let known = self.hears(&spec.config.tools) && !route.leaves_device;
        // A small model takes a question for a task that lacks a tool.
        let again = tools && self.request.is_some() && !route.leaves_device;
        let root = root.map(Path::to_owned);
        let (facts, bare) = tokio::task::spawn_blocking(move || {
            let known = root.as_deref().filter(|_| known).map(own::me::known);
            let limits = readiness::limits(root.as_deref());
            let known = known.unwrap_or_default();
            let now = |tools| facts::now(tools, &limits, &known);
            (now(tools), again.then(|| now(false)))
        })
        .await
        .map_err(HttpError::internal)?;
        Ok(Reads::new(spec, &facts, bare.as_deref()))
    }

    /// Whether June may hear and use facts of the person in a task offered
    /// these tools.
    pub(super) fn hears(&self, offered: &[ToolDef]) -> bool {
        self.knows && self.slot.is_none() && self.request.is_some() && own::may_save(offered)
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
        let skills = library(root, self.target == console::NODE)
            .await?
            .map_err(|errors| refused("the skill library", &errors))?;
        if let Some(errors) = skills.aside.get(&self.target) {
            return Err(refused(&format!("the skill `{}`", self.target), errors));
        }
        let library = skills.library;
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
    /// to its profile when it names one; the list of what its model reads; and
    /// how many earlier exchanges it leaves out because they ran under another
    /// scope. Every remote route
    /// needs a key; only the preview, which records nothing, may pass none,
    /// and then shares no exchange.
    pub(super) fn task(
        &self,
        reads: Reads,
        protocol: Protocol,
        records: &[Record],
        thread: Option<&Thread>,
        route: &Route,
        key_id: Option<&str>,
    ) -> (Task, Vec<Line>, usize) {
        let price = prices::pricing(route, &self.model);
        let local = !route.leaves_device;
        let remote = key_id.filter(|_| !local).map(|account| Remote {
            route: route.id.to_owned(),
            account: account.to_owned(),
        });
        let scope = (remote.is_some() || self.profile.is_some()).then(|| Scope {
            remote,
            profile: self.profile.clone(),
        });
        let (mut history, mut withheld) = (Vec::new(), 0);
        if self.continues {
            (history, withheld) = transcript::select(
                thread,
                records,
                &self.target,
                scope.as_ref(),
                local,
                self.request.as_deref(),
            );
        }
        let meter = Meter { protocol, price };
        let (mut task, lines) = reads.task(meter, history, self.request.as_deref());
        if let Some(scope) = scope {
            task = task.scoped(scope);
        }
        (task, lines, withheld)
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

/// The skills that June can use, and those she leaves aside.
pub(crate) struct Skills {
    library: Library,
    /// What is wrong with each one left aside, by its folder.
    pub aside: BTreeMap<String, Vec<LibraryError>>,
}

/// The skills of the vault at `root`, or why none can be used. One that does
/// not load stops only itself; the core, and for `chat` its node, must. For
/// `chat` June's own stand in where the vault has none: a preview must work
/// before the console has seeded a new vault, without writing it.
pub(crate) async fn library(
    root: Option<&Path>,
    chat: bool,
) -> Result<Result<Skills, Vec<LibraryError>>, HttpError> {
    let skills = root.map(|root| root.join("skills"));
    let files = tokio::task::spawn_blocking(move || match skills {
        Some(dir) => skill_files(&dir),
        None => Ok(Vec::new()),
    })
    .await
    .map_err(HttpError::internal)?
    .map_err(HttpError::internal)?;
    Ok(with_own(&files, chat))
}

/// What would be wrong in chat with one more skill in the folder `name`,
/// whose `more` files lie under that name.
pub(crate) fn misfit(
    root: &Path,
    name: &str,
    more: Vec<(String, String)>,
) -> io::Result<Vec<LibraryError>> {
    let mut files = skill_files(&root.join("skills"))?;
    files.extend(more);
    Ok(match with_own(&files, true) {
        Ok(mut skills) => skills.aside.remove(name).unwrap_or_default(),
        Err(errors) => errors,
    })
}

fn with_own(files: &[(String, String)], chat: bool) -> Result<Skills, Vec<LibraryError>> {
    let mut files: Vec<_> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    if chat {
        if !files.iter().any(is_core) {
            files.extend(console::CORE);
        }
        if !files.iter().any(|(path, _)| path.starts_with("chat/")) {
            files.extend(console::CHAT);
        }
    }
    load(&files, chat)
}

/// Whether this is a core's file, or lies where June keeps hers.
fn is_core((path, text): &(&str, &str)) -> bool {
    let says = || serde_json::from_str::<Value>(text).is_ok_and(|node| node["kind"] == "core");
    path.starts_with("core/") || (path.ends_with("/node.json") && says())
}

fn load(files: &[(&str, &str)], chat: bool) -> Result<Skills, Vec<LibraryError>> {
    if let Ok(library) = Library::load(files) {
        let aside = BTreeMap::new();
        return Ok(Skills { library, aside });
    }
    let mut folders: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for file in files {
        let folder = file.0.split('/').next().unwrap_or_default();
        folders.entry(folder).or_default().push(*file);
    }
    let (needed, mut left): (Vec<_>, Vec<_>) = folders.into_iter().partition(|(folder, files)| {
        files.iter().any(is_core) || (chat && *folder == console::NODE)
    });
    let mut kept: Vec<_> = needed.into_iter().flat_map(|(_, files)| files).collect();
    let mut library = Library::load(&kept)?;
    // One may name another as its parent, so each gets a turn until none loads.
    loop {
        let (before, mut aside) = (left.len(), BTreeMap::new());
        left.retain(|(folder, files)| {
            let more = [&kept[..], files].concat();
            match Library::load(&more) {
                Ok(found) => {
                    (library, kept) = (found, more);
                    false
                }
                Err(errors) => {
                    aside.insert((*folder).to_owned(), errors);
                    true
                }
            }
        });
        if left.len() == before {
            return Ok(Skills { library, aside });
        }
    }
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
            match std::fs::read(entry.path().join(name)) {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    files.push((format!("{folder}/{name}"), text));
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::providers::presets;

    #[tokio::test]
    async fn what_june_knows_of_the_person_stays_on_this_computer_and_behind_its_switch() {
        let name = format!("june-knows-{}", crate::random::hex::<8>());
        let root = std::env::temp_dir().join(name);
        std::fs::create_dir_all(root.join(own::me::FOLDER)).unwrap();
        std::fs::write(root.join("me/people.md"), "- Their sister Eva is a vet.\n").unwrap();
        for (route, model, knows, told) in [
            ("ollama", "m", true, true),
            ("ollama", "m", false, false),
            ("anthropic", "claude-sonnet-5-6", true, false),
        ] {
            let body = json!({ "route": route, "model": model, "text": "What does Eva do?" });
            let mut start = Start::turn(&body).unwrap();
            start.knows = knows;
            let preset = presets(None).into_iter().find(|it| it.route.id == route);
            let limits = Limits {
                cap: None,
                context: None,
            };
            let reads = start
                .compile(
                    Some(&root),
                    &preset.unwrap().route,
                    limits,
                    &Catalog::shipped(),
                )
                .await;
            let Ok(reads) = reads else {
                panic!("{route} is refused");
            };
            let config = &reads.spec.config;
            assert!(own::may_save(&config.tools), "the same tools on each route");
            let system = config.system.as_deref().unwrap();
            assert_eq!(system.contains("Eva"), told, "{route}, {knows}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
