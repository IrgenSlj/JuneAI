//! Resolve both chat and explicit tasks from the same vault library.
use super::reads::Reads;
use super::{HttpError, facts, transcript};
use crate::catalog::{Catalog, Routine};
use crate::chat::Limits;
use crate::own::skills::Skill;
use crate::part::Line;
use crate::route::Route;
use crate::{config, console, local, own, prices, readiness, skills, vault};
use june_agent::ToolDef;
use june_core::Thread;
use june_harness::node::spec::{Autonomy, Egress};
use june_harness::node::{Host, Model, RunSpec, compile};
use june_harness::schedule::Slot;
use june_harness::task::{Meter, Pricing, Record, Remote, Scope, Task};
use june_llm::Protocol;
use june_protocol::LeftOut;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// What a start asks for.
pub(super) struct Start {
    pub(super) route: String,
    pub(super) model: String,
    pub(super) target: String,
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
    /// How long they want June's answers.
    pub(super) answers: Option<String>,
    /// Whether June may ask to search the web, as they set it.
    pub(super) searches: bool,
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
            answers: None,
            searches: false,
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
            answers: None,
            searches: false,
        })
    }

    /// Takes in what the person has set for their own messages.
    pub(super) async fn heed(&mut self, config_dir: &Path) {
        let settings = config::settings(config_dir).await;
        self.knows = settings[config::KNOWS] != false;
        self.answers = settings[config::ANSWERS].as_str().map(str::to_owned);
        self.searches = settings[config::SEARCH] == true;
    }

    /// Takes from their settings whether June may still search the web.
    pub(super) async fn may_search(&mut self, config_dir: &Path) {
        self.searches = config::settings(config_dir).await[config::SEARCH] == true;
    }

    /// One call of the visiting program `who`, for the words `said`. It has
    /// its own memory, so it gets nothing of what was said before.
    pub(super) fn visitor(who: &str, said: &str) -> Self {
        Self {
            route: Route::visitor().id.to_owned(),
            model: who.to_owned(),
            target: console::NODE.into(),
            request: Some(said.to_owned()),
            variables: BTreeMap::new(),
            profile: None,
            continues: false,
            disable_thinking: false,
            title: format!("Visit from {who}"),
            slot: None,
            knows: false,
            answers: None,
            searches: false,
        }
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
            answers: None,
            searches: false,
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
            answers: None,
            searches: false,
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
        let (spec, skills) = self
            .resolve(root, route.leaves_device, limits, catalog)
            .await?;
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
        let length = self.answers.as_deref();
        let asked = self.request.is_some() && self.slot.is_none();
        let rule = own::answers::rule(length).filter(|_| asked);
        let root = root.map(Path::to_owned);
        let (facts, bare) = tokio::task::spawn_blocking(move || {
            let known = root.as_deref().filter(|_| known).map(own::me::known);
            let limits = readiness::limits(root.as_deref());
            let known = known.unwrap_or_default();
            let now = |tools| facts::now(tools, &limits, &known, rule);
            (now(tools), again.then(|| now(false)))
        })
        .await
        .map_err(HttpError::internal)?;
        Ok(Reads::new(
            spec,
            &facts,
            bare.as_deref(),
            skills,
            route.leaves_device,
        ))
    }

    /// Whether June may hear and use facts of the person in a task offered
    /// these tools.
    pub(super) fn hears(&self, offered: &[ToolDef]) -> bool {
        self.knows && self.slot.is_none() && self.request.is_some() && own::may_save(offered)
    }

    /// The target compiled from the vault's library under the named profile
    /// and the grants of now, with the skills it may open, for a
    /// model that is `away` from this computer or on it; refused when the catalog has no such profile.
    pub(super) async fn resolve(
        &self,
        root: Option<&Path>,
        away: bool,
        limits: Limits,
        catalog: &Catalog,
    ) -> Result<(RunSpec, Vec<Skill>), HttpError> {
        let profile = self.profile.as_deref().map(|id| {
            catalog
                .find_profile(id)
                .ok_or_else(|| HttpError::new(400, format!("unknown profile `{id}`")))
        });
        let profile = profile.transpose()?;
        let skills = skills::library(root, self.target == console::NODE)
            .await?
            .map_err(|errors| refused("the skill library", &errors))?;
        if let Some(errors) = skills.aside.get(&self.target) {
            return Err(refused(&format!("the skill `{}`", self.target), errors));
        }
        // A chat opens skills; a task names in its node what it builds on.
        let to_open = match self.target == console::NODE {
            true => skills.to_open(),
            false => Vec::new(),
        };
        // On this computer June's code chooses the skill, not the model.
        let message = self.request.as_deref().unwrap_or_default();
        let opens = match away {
            true => !to_open.is_empty(),
            false => own::skills::first_look(message, &to_open).is_some(),
        };
        // Only the person changes how June answers, and only in so many words.
        let theirs = self.slot.is_none() && self.route != Route::visitor().id;
        let sets = theirs && own::answers::asked(message).is_some();
        // A program that the person added serves their own chat, and there it
        // needs no word in the vault. No file in a vault can call it.
        let added = catalog.added_names();
        let calls = theirs && self.target == console::NODE;
        let mut library = skills.library;
        if calls {
            library.allow(added.iter().cloned());
        }
        // A model on this computer offers a search too often, so there it is
        // for the person's own words. What a search brought is read alone:
        // no page can have another tool called.
        let reads = calls && own::web::goes_on(message);
        let decides = self.request.is_none();
        let searches =
            calls && self.searches && !reads && (away || decides || own::web::asked(message));
        for (name, on) in [(own::web::SEARCH, searches), (own::web::READ, reads)] {
            if on {
                library.allow([name.to_owned()]);
            }
        }
        let names: BTreeSet<String> = self.variables.keys().cloned().collect();
        let model = Model {
            name: &self.model,
            max_tokens: limits.cap,
            disable_thinking: self.disable_thinking,
            context: limits.context,
        };
        let spec = catalog
            .compile(&names, |host| {
                let mut granted = host.granted.clone();
                if !opens {
                    granted.remove(own::skills::READ);
                }
                if !sets {
                    granted.remove(own::answers::SET);
                }
                if !calls {
                    granted.retain(|name| !added.contains(name));
                }
                if !searches {
                    granted.remove(own::web::SEARCH);
                }
                granted.retain(|name| reads == (name == own::web::READ));
                let host = Host {
                    granted: &granted,
                    ..host
                };
                compile(&library, &self.target, profile, model, host)
            })
            .map_err(|errors| refused(&format!("node `{}`", self.target), &errors))?;
        let may = spec.bounds.tools.contains(own::skills::READ);
        Ok((spec, if may { to_open } else { Vec::new() }))
    }

    /// What a task on `route` shares its conversation under: the key, when its
    /// requests leave the device, and the profile, when it names one.
    pub(super) fn scope(&self, route: &Route, key_id: Option<&str>) -> Option<Scope> {
        let account = key_id.filter(|_| route.leaves_device);
        let remote = account.map(|account| Remote {
            route: route.id.to_owned(),
            account: account.to_owned(),
        });
        (remote.is_some() || self.profile.is_some()).then(|| Scope {
            remote,
            profile: self.profile.clone(),
        })
    }

    /// Whether June sums up what a conversation on `route` grows out of: on
    /// this computer alone, where it costs nothing and nobody waits for it.
    pub(super) fn sums_up(&self, route: &Route) -> bool {
        self.continues && self.slot.is_none() && route.is_local()
    }

    /// The task, scoped to `key_id` when its requests leave the device and
    /// to its profile when it names one; the list of what its model reads; and
    /// how many earlier exchanges it leaves out because they ran under another
    /// scope or are more than the model can read. Every remote route needs a key; only the preview, which records nothing, may pass none,
    /// and then shares no exchange.
    pub(super) fn task(
        &self,
        reads: Reads,
        protocol: Protocol,
        records: &[Record],
        thread: Option<&Thread>,
        route: &Route,
        key_id: Option<&str>,
    ) -> (Task, Vec<Line>, LeftOut) {
        let price = prices::pricing(route, &self.model);
        let local = !route.leaves_device;
        let scope = self.scope(route, key_id);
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
        let (mut task, lines, left_out) = reads.task(meter, history, self.request.as_deref());
        if let Some(scope) = scope {
            task = task.scoped(scope);
        }
        let left_out = LeftOut {
            withheld: withheld as u64,
            ..left_out
        };
        (task, lines, left_out)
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

/// A 400 that lists what is wrong with `what`.
fn refused(what: &str, errors: &[impl std::fmt::Display]) -> HttpError {
    let list: Vec<String> = errors.iter().map(ToString::to_string).collect();
    HttpError::new(400, format!("{what} does not compile: {}", list.join("; ")))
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

    #[tokio::test]
    async fn a_model_elsewhere_chooses_a_skill_and_june_chooses_for_one_here() {
        let name = format!("june-skills-{}", crate::random::hex::<8>());
        let root = std::env::temp_dir().join(name);
        std::fs::create_dir_all(root.join("skills/tea")).unwrap();
        let skill = "---\nname: tea\ndescription: How they like it.\n---\n\nSteep it long.\n";
        std::fs::write(root.join("skills/tea/SKILL.md"), skill).unwrap();
        for (route, model, text, listed, opens) in [
            ("anthropic", "claude-sonnet-5-6", "Hello", true, true),
            ("ollama", "m", "Hello", false, false),
            ("ollama", "m", "Make some tea.", false, true),
        ] {
            let body = json!({ "route": route, "model": model, "text": text });
            let start = Start::turn(&body).unwrap();
            let preset = presets(None).into_iter().find(|it| it.route.id == route);
            let route = preset.unwrap().route;
            let catalog = Catalog::shipped();
            let reads = start.compile(Some(&root), &route, Limits::default(), &catalog);
            let Ok(reads) = reads.await else {
                panic!("{text} is refused");
            };
            let config = &reads.spec.config;
            let system = config.system.as_deref().unwrap();
            assert_eq!(
                system.contains("- tea: How they like it."),
                listed,
                "{text}"
            );
            assert!(!system.contains("Steep"));
            assert_eq!(
                own::offers(&config.tools, own::skills::READ),
                opens,
                "{text}"
            );
            assert_eq!(reads.skills.len(), 1, "June can tell of it: {text}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
