//! Provider resolution, thread creation and per-conversation admission.
//! Both HTTP turn adapters run through the task owner.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use june_core::{IdKind, IdState, Thread, serialize_thread, thread_path};
use serde_json::{Map, Value, json};

use crate::added::{self, Again};
use crate::catalog::Catalog;
use crate::computer::{Computer, Facts};
use crate::disk;
use crate::fetch::Fetching;
use crate::held::{self, Kept};
use crate::load::Load;
use crate::net::HttpClient;
use crate::owner::{Failed, Fault};
use crate::providers::{self, ListError, Preset, Provider};
use crate::search::{self, Found, Waiting};
use crate::secrets::Secrets;
use crate::{clock, key, local, opening, prices, route, vault, web};

/// What a provider's listing gave for one model.
#[derive(Clone, Copy, Default, PartialEq)]
struct Listed {
    window: Option<u32>,
    output: Option<u32>,
}

/// The model limits a task compiles with.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Limits {
    /// The output a request asks for, when the model allows less than the
    /// default.
    pub cap: Option<u32>,
    /// Most tokens a request may take: the window less the output a
    /// request asks for. `None` when neither a listing nor the price table
    /// gave a window.
    pub context: Option<u32>,
}

impl Limits {
    /// Each limit from the listing where it gave one, else from the table.
    fn of(listed: Listed, table: Option<&prices::Model>) -> Self {
        let window = listed.window.or(table.map(|row| row.window));
        let output = listed.output.or(table.and_then(|row| row.output));
        let cap = output.filter(|cap| *cap < june_llm::DEFAULT_MAX_TOKENS);
        let asked = cap.unwrap_or(june_llm::DEFAULT_MAX_TOKENS);
        Self {
            cap,
            context: window.map(|window| Self::context(window, asked)),
        }
    }

    /// What a request may take of `window`. A small one keeps a quarter free
    /// for the reply, for all that a request asks for would leave nothing.
    fn context(window: u32, asked: u32) -> u32 {
        window - asked.min(window / 4)
    }

    /// The same limits where the model turns out to hold `window` tokens.
    pub(crate) fn holding(self, window: u32) -> Self {
        let asked = self.cap.unwrap_or(june_llm::DEFAULT_MAX_TOKENS);
        Self {
            context: Some(Self::context(window, asked)),
            ..self
        }
    }
}

/// The account of a route the person signs in to elsewhere. June cannot see
/// which one it is, so all of them count as one.
const SIGN_IN: &str = "sign-in";

pub struct Chat {
    vault: Arc<vault::VaultState>,
    pub(crate) config_dir: PathBuf,
    http: HttpClient,
    secrets: Arc<dyn Secrets>,
    presets: Vec<Preset>,
    pub(crate) catalog: Arc<Catalog>,
    computer: Arc<dyn Computer>,
    // (route, model) to what the provider listed for the model, filled by
    // listings.
    listed: Mutex<HashMap<(String, String), Listed>>,
    ids: Mutex<IdState>,
    busy: Mutex<HashSet<String>>,
    /// Held while a program is opened, so that two presses start one.
    opening: tokio::sync::Mutex<()>,
    pub(crate) fetching: Fetching,
    pub(crate) load: Load,
    /// What the searches of the web brought that no model has read yet.
    pub(crate) found: Waiting<Found>,
    /// The calls that go on now that the person allowed an address.
    pub(crate) again: Waiting<Again>,
    pub(crate) failed: Arc<Failed>,
}

impl Chat {
    pub fn new(
        vault: Arc<vault::VaultState>,
        config_dir: PathBuf,
        presets: Vec<Preset>,
        secrets: Arc<dyn Secrets>,
        http: HttpClient,
        catalog: Arc<Catalog>,
        computer: Arc<dyn Computer>,
    ) -> Self {
        Self {
            vault,
            config_dir,
            http,
            secrets,
            presets,
            catalog,
            computer,
            listed: Mutex::new(HashMap::new()),
            ids: Mutex::new(IdState::new()),
            busy: Mutex::new(HashSet::new()),
            opening: tokio::sync::Mutex::new(()),
            fetching: Fetching::default(),
            load: Load::default(),
            found: Waiting::default(),
            again: Waiting::default(),
            failed: Arc::default(),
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

    /// The open vault's folder.
    pub(crate) fn root(&self) -> Result<PathBuf, web::HttpError> {
        self.vault
            .get()
            .ok_or_else(|| web::HttpError::new(409, "open a vault first"))
    }

    /// Searches the web for `words`, which the person allowed for the
    /// conversation `thread`, and keeps what came back for its next turn.
    pub(crate) async fn search(
        &self,
        root: &Path,
        thread: &str,
        words: &str,
    ) -> Result<(), web::HttpError> {
        let found = search::run(&self.http, &self.catalog.places, root, thread, words);
        let found = found.await.map_err(|why| web::HttpError::new(502, why))?;
        self.found.put(thread, found);
        Ok(())
    }

    /// Lets the program that brought `tool` ask `host` from now on.
    pub(crate) async fn allow(&self, tool: &str, host: &str) -> Result<(), web::HttpError> {
        let _alone = added::CHANGING.lock().await;
        let programs = added::read(&self.config_dir).await;
        let mut programs = programs.map_err(web::HttpError::internal)?;
        let mut all = programs.iter_mut();
        let program = all.find(|one| one.tools.iter().any(|one| one.name == tool));
        if !program.is_some_and(|program| program.allow(host)) {
            let why = "this tool no longer asks there: ask June again";
            return Err(web::HttpError::new(409, why));
        }
        let written = added::write(&self.config_dir, &programs).await;
        written.map_err(web::HttpError::internal)?;
        self.catalog.add_all(programs);
        Ok(())
    }

    /// The preset for a route. Reads no key.
    pub(crate) fn preset(&self, route_id: &str) -> Result<Preset, web::HttpError> {
        let mut presets = self.presets.iter();
        presets
            .find(|preset| preset.route.id == route_id)
            .cloned()
            .ok_or_else(|| web::HttpError::new(404, format!("no route called {route_id}")))
    }

    /// A route ready to send, with its key when it takes one. A key is read
    /// only for a preset whose base URL is bound to its own host.
    async fn provider(&self, route_id: &str) -> Result<Provider, web::HttpError> {
        let preset = self.preset(route_id)?;
        let (mut key, mut key_id) = (None, None);
        if preset.needs_key {
            providers::check_key_binding(&preset)
                .map_err(|message| web::HttpError::new(400, message))?;
            let secrets = self.secrets.clone();
            let place = secrets.place();
            let route = preset.route.id;
            let read = tokio::task::spawn_blocking(move || key::read(&*secrets, route))
                .await
                .map_err(|error| web::HttpError::new(503, error.to_string()))?;
            match read {
                Ok(Some((secret, id))) => (key, key_id) = (Some(secret), Some(id)),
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
        if preset.through.is_some() {
            key_id = Some(SIGN_IN.to_owned());
        }
        Ok(Provider {
            route: preset.route,
            base_url: preset.base_url,
            protocol: preset.protocol,
            key,
            key_id,
        })
    }

    /// The key id a task on `preset` would record, for a preview: read
    /// without the key, and none for a route on this computer.
    pub(crate) async fn key_id(&self, preset: &Preset) -> Result<Option<String>, web::HttpError> {
        if !preset.needs_key {
            return Ok(preset.through.as_ref().map(|_| SIGN_IN.to_owned()));
        }
        let (secrets, route) = (self.secrets.clone(), preset.route.id);
        tokio::task::spawn_blocking(move || key::current_id(&*secrets, route))
            .await
            .map_err(|error| web::HttpError::new(503, error.to_string()))?
            .map_err(|error| web::HttpError::new(503, error.to_string()))
    }

    /// How the computer is now.
    pub(crate) async fn look(&self) -> Facts {
        let computer = Arc::clone(&self.computer);
        let look = tokio::task::spawn_blocking(move || computer.look());
        look.await.unwrap_or_default()
    }

    /// Why `model` is not to be asked on this computer: it does not fit, or it
    /// runs elsewhere. One that may be asked is looked at once.
    pub(crate) async fn unfit(&self, route_id: &str, model: &str) -> Option<Fault> {
        let preset = self.preset(route_id).ok()?;
        if route::is_elsewhere(route_id, model) {
            return Some(Fault::Elsewhere);
        }
        let known = self.load.is_known_to_fit(&preset.base_url, model);
        if known || !preset.tells_window {
            return None;
        }
        let size = match local::memory(model) {
            Some(measured) => measured,
            None => {
                let provider = self.provider(route_id).await.ok()?;
                match held::kept(&self.http, &provider, model, &self.root().ok()?).await? {
                    Kept::Here(size) => size,
                    Kept::Elsewhere => return Some(Fault::Elsewhere),
                }
            }
        };
        let facts = self.look().await;
        if facts.fits(size) {
            self.load.fits(&preset.base_url, model);
            return None;
        }
        let memory = facts.memory?;
        Some(Fault::TooBig { size, memory })
    }

    /// Frees the model that a task used at `provider`, while the computer is
    /// short of memory. It costs the next task a load.
    pub(crate) async fn spare(&self, provider: &Provider, vault: &Path) {
        if self.look().await.is_short() {
            held::free(&self.http, provider, vault, &self.load).await;
        }
    }

    /// The state of every route, or only of `route_id`, which then is the
    /// only one probed.
    pub async fn provider_infos(&self, route_id: Option<&str>) -> Vec<Value> {
        let mut presets = self.presets.clone();
        presets.retain(|preset| route_id.is_none_or(|id| preset.route.id == id));
        let vault = self.vault.get();
        let mut infos =
            providers::provider_infos(&self.http, &presets, &self.secrets, vault.as_deref()).await;
        let ollama = infos
            .iter_mut()
            .find(|info| info["route"]["id"] == route::OLLAMA);
        if let Some(ollama) = ollama {
            let facts = self.look().await;
            let there = ollama["models"].as_array().into_iter().flatten();
            let there: Vec<_> = there.filter_map(|model| model["id"].as_str()).collect();
            let best = local::best(facts, &there).map(str::to_owned);
            ollama["best"] = json!(best);
            ollama["suggested"] = Value::Array(local::offers(facts));
        }
        infos
    }

    /// Opens the program behind a route on this computer, because the person
    /// pressed for it, and answers once it runs.
    pub(crate) async fn open(&self, route_id: &str) -> Result<(), web::HttpError> {
        let preset = self.preset(route_id)?;
        if preset.openers.is_empty() {
            return Err(web::HttpError::new(404, "June opens no such program"));
        }
        let address = preset.address().ok_or_else(|| {
            web::HttpError::new(500, format!("{} is no address", preset.base_url))
        })?;
        let name = route::short(preset.route.name);
        let _one = self.opening.lock().await;
        let opened = opening::open(name, &preset.openers, &address).await;
        opened.map_err(|why| web::HttpError::new(502, why))
    }

    /// Has the program behind a route on this computer fetch `model`, because
    /// the person pressed for it: one that June offers on this computer.
    pub(crate) async fn fetch(&self, route_id: &str, model: &str) -> Result<(), web::HttpError> {
        let suits = match route_id == route::OLLAMA {
            true => local::offered(self.look().await, model),
            false => None,
        };
        let Some(size) = suits else {
            return Err(web::HttpError::new(404, "June offers no such model here"));
        };
        let (provider, vault) = (self.provider(route_id).await?, self.root()?);
        let http = self.http.clone();
        let begun = self.fetching.begin(http, provider, (model, size), &vault);
        begun.map_err(|why| web::HttpError::new(409, why))
    }

    /// Sorted ids, with names and limits where the provider gave them. A
    /// missing or refused key, a refused binding or a receipt that could not
    /// be written is an error; any other failure reads as an empty list.
    pub async fn models(&self, route_id: &str) -> Result<Value, web::HttpError> {
        let provider = self.provider(route_id).await?;
        let vault = self.root()?;
        let listed = match self.preset(route_id)?.through {
            // The program that hands the requests on lists its own models.
            Some(_) => Ok(prices::of(route_id).map(prices::Model::info).collect()),
            None => provider.list_models(&self.http, &vault).await,
        };
        let models = listed.map_err(|error| match error {
            ListError::Receipt(error) => web::HttpError::new(
                503,
                format!("the receipt could not be written, so nothing was sent: {error}"),
            ),
            ListError::Late(message) => web::HttpError::new(504, message),
            ListError::Refused(message) => web::HttpError::new(502, message),
        })?;
        {
            let mut listed = self
                .listed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for model in &models {
                let limits = Listed {
                    window: model.context_window,
                    output: model.max_output,
                };
                if limits != Listed::default() {
                    listed.insert((route_id.to_owned(), model.id.clone()), limits);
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
                if let Some(row) = prices::find(route_id, &model.id) {
                    object.insert("price".to_owned(), prices::json(row));
                }
                Value::Object(object)
            })
            .collect();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        Ok(json!({ "models": ids, "details": details }))
    }

    /// The provider, the limits and the client a task on `route_id` and
    /// `model` uses.
    pub(crate) async fn task_model(
        &self,
        route_id: &str,
        model: &str,
    ) -> Result<(Provider, Limits, HttpClient), web::HttpError> {
        let provider = self.provider(route_id).await?;
        Ok((provider, self.limits(route_id, model), self.http.clone()))
    }

    /// The limits from the model's last listing, else from the price table.
    pub(crate) fn limits(&self, route_id: &str, model: &str) -> Limits {
        let listed = self
            .listed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&(route_id.to_owned(), model.to_owned()))
            .copied()
            .unwrap_or_default();
        Limits::of(listed, prices::find(route_id, model))
    }

    pub async fn create_thread(&self, request: &Value) -> Result<Value, web::HttpError> {
        let root = self.root()?;
        let raw = request.get("title").and_then(Value::as_str);
        let title = match raw {
            Some(title) if !title.trim().is_empty() => truncate_utf16(title.trim(), 200),
            _ => vault::UNTITLED.to_owned(),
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
            projected: None,
            turns: Vec::new(),
        };
        let path = thread_path(&thread);
        if disk::read_file(&root, &path).await.is_some() {
            return Err(web::HttpError::new(
                500,
                format!("a thread already exists at {path}"),
            ));
        }
        disk::write_file(&root, &path, &serialize_thread(&thread))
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
        let root = self.root()?;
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
            projected: None,
            turns: source.turns[..=index].to_vec(),
        };
        let path = thread_path(&thread);
        disk::write_file(&root, &path, &serialize_thread(&thread))
            .await
            .map_err(web::HttpError::internal)?;
        Ok(vault::created_json(&thread))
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

    /// Whether a turn or task holds any of `threads`.
    pub(crate) fn any_reserved<'a>(&self, mut threads: impl Iterator<Item = &'a String>) -> bool {
        let busy = self
            .busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        threads.any(|thread| busy.contains(thread))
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

#[cfg(test)]
mod tests {
    use super::*;
    use june_llm::DEFAULT_MAX_TOKENS;

    #[test]
    fn a_listing_beats_the_price_table_which_fills_what_it_left_out() {
        let table = prices::find("openai", "gpt-6-luna");
        let unlisted = Limits::of(Listed::default(), table);
        assert_eq!(
            unlisted,
            Limits {
                cap: None,
                context: Some(922_000 - DEFAULT_MAX_TOKENS),
            }
        );
        let listed = Listed {
            window: Some(200_000),
            output: Some(8_000),
        };
        let expected = Limits {
            cap: Some(8_000),
            context: Some(192_000),
        };
        assert_eq!(Limits::of(listed, table), expected);
        assert_eq!(Limits::of(Listed::default(), None), Limits::default());
        assert_eq!(Limits::default().holding(32_768).context, Some(24_576));
        assert_eq!(Limits::default().holding(0).context, Some(0));
    }
}
