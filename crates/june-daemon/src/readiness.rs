//! What June needs to do its work, and whether it has it: one list for every
//! reader, so the window, `june doctor` and the model never say two things. A
//! need that is not met speaks as June: what is wrong, and the one thing June
//! asks of the person.
//!
//! A feature adds its own minimum here. Looking spends no model request; it
//! asks a local runtime for its models, which leaves a receipt.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use june_harness::node::LibraryError;
use june_runtime::rights;
use serde::Serialize;
use serde_json::Value;

use crate::chat::Chat;
use crate::owner::Fault;
use crate::web::HttpError;
use crate::{clock, config, own, prices, providers, tasks, vault};

/// What June can do with a need as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ready,
    /// June answers, but something it offers does not work.
    Limited,
    /// June cannot answer.
    Stopped,
}

/// The place in June's window where the person can repair a need.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Offer {
    /// Choose another model.
    Model,
    /// Add the provider's key.
    Key,
    /// Start the program that runs the model.
    Open,
    /// Let nobody else into June's folders.
    Close,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Need {
    pub id: &'static str,
    pub level: Level,
    /// What is wrong, and what still works if June can answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrong: Option<String>,
    /// The step that repairs it, asked of the person in one sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repair: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offer: Option<Offer>,
}

impl Need {
    pub(crate) fn met(id: &'static str) -> Self {
        Self {
            id,
            level: Level::Ready,
            wrong: None,
            repair: None,
            offer: None,
        }
    }

    pub(crate) fn unmet(id: &'static str, level: Level, wrong: String, repair: &str) -> Self {
        Self {
            id,
            level,
            wrong: Some(wrong),
            repair: Some(repair.to_owned()),
            offer: None,
        }
    }

    /// All that June says of it; none when it is met.
    pub fn words(&self) -> Option<String> {
        Some(format!(
            "{} {}",
            self.wrong.as_ref()?,
            self.repair.as_ref()?
        ))
    }
}

/// Every need, for an answer from the model that `asked` names as `route`
/// and `model`, or else from the one the settings remember. Without a folder
/// June can write, that is the only need told: the rest stands on it.
pub(crate) async fn needs(
    chat: &Chat,
    config_dir: &Path,
    root: Option<PathBuf>,
    asked: &Value,
) -> Result<Vec<Need>, HttpError> {
    let Some(root) = root else {
        let remembered = config::read_vault(config_dir).await;
        return Ok(vec![no_folder(remembered.as_deref())]);
    };
    let folder = folder(&root).await;
    if folder.level == Level::Stopped {
        return Ok(vec![folder]);
    }
    let last = &config::settings(config_dir).await["lastChoice"];
    let choice = if asked["route"].is_string() {
        asked
    } else {
        last
    };
    let skills = tasks::library(Some(&root), true).await?;
    let route = choice["route"].as_str().unwrap_or(providers::OLLAMA);
    let infos = chat.provider_infos(Some(route)).await;
    let named = choice["model"].as_str();
    let mut model = model(route, infos.first(), named);
    // Each look clears it, also when something else stands in the way.
    if let Some(name) = named
        && let Some(fault) = chat.failed.take(route, name)
        && model.level == Level::Ready
    {
        model = failed(name, fault);
    }
    if let Some(name) = named
        && model.level == Level::Ready
        && let Some(fault) = chat.unfit(route, name).await
    {
        model = failed(name, fault);
    }
    let mut needs = vec![
        folder,
        private(config_dir, &root),
        self::skills(skills.map(|skills| skills.aside)),
        model,
    ];
    needs.extend(limits(Some(&root)));
    Ok(needs)
}

/// The needs without which June still answers. Looking at these asks no
/// other program, so each task does it as it starts, to tell the model.
/// The vault at `root` is looked at for what June's own tools need.
pub(crate) fn limits(root: Option<&Path>) -> Vec<Need> {
    let mut needs = vec![date(clock::local_ms().is_some())];
    if let Some(root) = root {
        needs.extend([
            own::habits::need(root),
            own::notes::need(root),
            own::reminders::need(root),
        ]);
    }
    needs
}

fn no_folder(remembered: Option<&Path>) -> Need {
    let (wrong, repair) = match remembered {
        None => (
            "I cannot answer yet: I have no folder to keep our conversations in.".to_owned(),
            "Can you open my window and choose one?",
        ),
        Some(root) => (
            format!(
                "I cannot answer: I keep our conversations in {}, and I cannot open it.",
                root.display()
            ),
            "Can you put that folder back, or choose another in my window?",
        ),
    };
    Need::unmet("vault", Level::Stopped, wrong, repair)
}

/// Writes a file in the vault and removes it: permissions alone do not tell
/// of a full or a read-only disk.
async fn folder(root: &Path) -> Need {
    let name = format!(".june-{}.look", crate::random::hex::<16>());
    let written = vault::write_bytes(root, &name, b"June looks whether it can write here.\n").await;
    let _ = tokio::fs::remove_file(root.join(&name)).await;
    match written {
        Ok(()) => Need::met("vault"),
        Err(error) => Need::unmet(
            "vault",
            Level::Stopped,
            format!(
                "I cannot answer: I cannot write in my folder, {}: {error}.",
                root.display()
            ),
            "Can you make room on the disk, or allow yourself to write there?",
        ),
    }
}

/// The folders of June's that another account on this computer can look into.
/// One that cannot be looked at is for another need to tell.
pub(crate) fn open_folders(config_dir: &Path, root: Option<&Path>) -> Vec<PathBuf> {
    let folders = root.into_iter().chain([config_dir]);
    let open = folders.filter(|folder| rights::is_open(folder).unwrap_or(false));
    open.map(Path::to_path_buf).collect()
}

fn private(config_dir: &Path, root: &Path) -> Need {
    let open = open_folders(config_dir, Some(root));
    if open.is_empty() {
        return Need::met("private");
    }
    let named: Vec<_> = open
        .iter()
        .map(|folder| folder.display().to_string())
        .collect();
    let wrong = format!(
        "Other accounts on this computer can read what I keep in {}.",
        named.join(" and ")
    );
    Need {
        offer: Some(Offer::Close),
        ..Need::unmet(
            "private",
            Level::Limited,
            wrong,
            "Shall I close it to them?",
        )
    }
}

fn skills(read: Result<BTreeMap<String, Vec<LibraryError>>, Vec<LibraryError>>) -> Need {
    let named = |errors: &[LibraryError]| {
        let errors: Vec<_> = errors.iter().map(ToString::to_string).collect();
        errors.join("; ")
    };
    let (level, wrong) = match read {
        Ok(aside) if aside.is_empty() => return Need::met("skills"),
        Ok(aside) => {
            let aside: Vec<_> = aside
                .iter()
                .map(|(folder, errors)| format!("`{folder}` ({})", named(errors)))
                .collect();
            let wrong = format!(
                "I leave out what I cannot read in my skills: {}. I can still answer.",
                aside.join(", ")
            );
            (Level::Limited, wrong)
        }
        Err(errors) => (
            Level::Stopped,
            format!(
                "I cannot answer: I cannot read my skills: {}.",
                named(&errors)
            ),
        ),
    };
    let repair = "Can you correct that folder in `skills`, inside my folder, or take it out?";
    Need::unmet("skills", level, wrong, repair)
}

/// Whether `model` can answer through `route`, as `info` tells of it; without
/// one, whether any on this computer can.
fn model(route: &str, info: Option<&Value>, model: Option<&str>) -> Need {
    let stopped = |wrong: String, repair| Need::unmet("model", Level::Stopped, wrong, repair);
    let offers = |offer, need| Need {
        offer: Some(offer),
        ..need
    };
    let other = |wrong, repair| offers(Offer::Model, stopped(wrong, repair));
    let Some(info) = info else {
        let wrong = format!("I cannot answer: I know no provider called {route}.");
        return other(wrong, "Can you choose another model?");
    };
    let name = info["route"]["name"].as_str().unwrap_or(route);
    let name = providers::short(name);
    if info["route"]["kind"] != "local" {
        let priced = model.is_none_or(|id| prices::find(route, id).is_some());
        return if info["needsKey"] == true && info["ready"] == false {
            let wrong = format!(
                "I cannot answer: I think with a model at {name}, and I have no key for {name}."
            );
            offers(Offer::Key, stopped(wrong, "Can you add your key?"))
        } else if !priced {
            let wrong = "I cannot answer: I do not know what this model costs, so I do not ask it.";
            other(wrong.to_owned(), "Can you choose another model?")
        } else {
            Need::met("model")
        };
    }
    let models = || info["models"].as_array().into_iter().flatten();
    // A runtime may leave the tag it takes by default out.
    let has = |asked: &str| {
        let latest = format!("{asked}:latest");
        models().any(|model| model["id"] == asked || model["id"] == latest.as_str())
    };
    match (info["running"].as_bool(), model) {
        (None, _) => stopped(
            "I cannot answer: I could not write a receipt, so I looked for no model.".to_owned(),
            "Can you allow yourself to write in `receipts`, inside my folder?",
        ),
        (Some(false), Some(_)) => {
            let offer = match info["canOpen"] == true {
                true => Offer::Open,
                false => Offer::Model,
            };
            let wrong = format!("I cannot answer: {name} does not answer me, and I think with it.");
            let repair = match route == providers::OLLAMA {
                true => "Can you open Ollama, or choose another model?",
                false => "Can you open it, or choose another model?",
            };
            offers(offer, stopped(wrong, repair))
        }
        (Some(true), Some(asked)) if !has(asked) => other(
            format!("I cannot answer: I think with {asked}, and it is not in {name} any more."),
            "Can you choose another model, or get this one again?",
        ),
        (_, None) if models().next().is_none() => other(
            "I cannot answer: I have no model to think with.".to_owned(),
            "Can you get one that runs on this computer, or add a provider's key?",
        ),
        _ => Need::met("model"),
    }
}

/// The need of a model on this computer that is there and cannot answer.
pub(crate) fn failed(model: &str, fault: Fault) -> Need {
    let (wrong, repair) = match fault {
        Fault::CannotRun => (
            format!("I cannot answer: I think with {model}, and this computer could not run it."),
            "Can you choose another model?",
        ),
        Fault::Holds(window) => (
            format!(
                "I cannot answer: {model} holds {window} tokens at once here, and I need more than \
                 that before your first word."
            ),
            "Can you set a longer context length in Ollama's settings, or choose another model?",
        ),
        Fault::TooBig { size, memory } => (
            format!(
                "I cannot answer: {model} alone takes {} GB, and this computer has {} GB of memory \
                 for all it does.",
                size.div_ceil(1_000_000_000),
                memory >> 30,
            ),
            "Can you choose a smaller model?",
        ),
        Fault::Elsewhere => (
            format!(
                "I cannot answer: {model} runs on Ollama's own computers, not on this one, and \
                 what you write would go there."
            ),
            "Can you choose a model that is on this computer?",
        ),
    };
    Need {
        offer: Some(Offer::Model),
        ..Need::unmet("model", Level::Stopped, wrong, repair)
    }
}

pub(crate) fn date(known: bool) -> Need {
    if known {
        return Need::met("date");
    }
    Need::unmet(
        "date",
        Level::Limited,
        "I do not know today's date, because I cannot read this computer's time zone. I can still \
         answer."
            .to_owned(),
        "Can you set the time zone in the computer's settings?",
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_model_without_its_tag_is_the_latest_and_a_read_only_record_is_said() {
        let info = |running: Value| {
            json!({
                "route": { "name": "Ollama (this Mac)", "kind": "local" },
                "needsKey": false,
                "ready": running == true,
                "running": running,
                "models": [{ "id": "qwen3:latest" }],
            })
        };
        let told = |running, asked| model("ollama", Some(&info(running)), asked);
        assert_eq!(told(json!(true), Some("qwen3")).level, Level::Ready);
        assert_eq!(told(json!(true), Some("qwen3:8b")).level, Level::Stopped);
        let unwritten = told(Value::Null, Some("qwen3")).wrong.unwrap();
        assert!(unwritten.contains("receipt"), "{unwritten}");
        let gone = model("gone", None, Some("any"));
        assert_eq!(
            (gone.level, gone.offer),
            (Level::Stopped, Some(Offer::Model))
        );
    }

    #[test]
    fn a_model_elsewhere_needs_a_key_and_a_known_price() {
        let info = |ready| {
            json!({
                "route": { "name": "Anthropic", "kind": "remote" },
                "needsKey": true,
                "ready": ready,
            })
        };
        let priced = prices::of("anthropic").next().unwrap().id();
        let told = |ready, asked| model("anthropic", Some(&info(ready)), Some(asked));
        assert_eq!(told(true, priced).level, Level::Ready);
        let keyless = told(false, priced);
        assert_eq!(
            (keyless.level, keyless.offer),
            (Level::Stopped, Some(Offer::Key))
        );
        let unknown = told(true, "no-such-model").wrong.unwrap();
        assert!(unknown.contains("costs"), "{unknown}");
    }

    #[test]
    fn every_need_that_is_not_met_says_what_is_wrong_and_the_repair() {
        let missing = || {
            let (dir, file) = ("x".to_owned(), "node.json");
            vec![LibraryError::MissingFile { dir, file }]
        };
        let unmet = [
            no_folder(None),
            no_folder(Some(Path::new("/gone"))),
            skills(Err(missing())),
            skills(Ok(BTreeMap::from([("x".to_owned(), missing())]))),
            model("gone", None, None),
            failed("qwen3:8b", Fault::CannotRun),
            failed("big", Fault::TooBig { size: 1, memory: 1 }),
            failed("big:cloud", Fault::Elsewhere),
            date(false),
        ];
        for need in unmet {
            assert_ne!(need.level, Level::Ready);
            let stops = need.level == Level::Stopped;
            let (wrong, repair) = (need.wrong.unwrap(), need.repair.unwrap());
            assert!(wrong.ends_with('.') && !wrong.contains(".."), "{wrong}");
            assert!(
                repair.starts_with("Can you ") && repair.ends_with('?'),
                "{repair}"
            );
            // June speaks of itself, and says at once whether it can answer.
            assert_eq!(wrong.starts_with("I cannot answer"), stops, "{wrong}");
            assert!(stops || wrong.contains("I can still answer"), "{wrong}");
            assert!(!wrong.contains("June") && !repair.contains("June"));
        }
    }
}
