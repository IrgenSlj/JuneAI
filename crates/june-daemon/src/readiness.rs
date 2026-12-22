//! What June needs to do its work, and whether it has it: one list for every
//! reader, so the window and `june doctor` never say two things. A need that
//! is not met says what is wrong in one sentence and which step repairs it.
//!
//! A feature adds its own minimum here. Looking spends no model request; it
//! asks a local runtime for its models, which leaves a receipt.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::chat::Chat;
use crate::web::HttpError;
use crate::{clock, config, prices, providers, tasks, vault};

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

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Need {
    pub id: &'static str,
    pub level: Level,
    /// What is wrong, in one sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrong: Option<String>,
    /// The step that repairs it, in one sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repair: Option<String>,
}

impl Need {
    fn met(id: &'static str) -> Self {
        Self {
            id,
            level: Level::Ready,
            wrong: None,
            repair: None,
        }
    }

    fn unmet(id: &'static str, level: Level, wrong: String, repair: &str) -> Self {
        Self {
            id,
            level,
            wrong: Some(wrong),
            repair: Some(repair.to_owned()),
        }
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
    let skills = skills.map(drop).map_err(|errors| {
        let errors: Vec<_> = errors.iter().map(ToString::to_string).collect();
        errors.join("; ")
    });
    let route = choice["route"].as_str().unwrap_or(providers::OLLAMA);
    let infos = chat.provider_infos(Some(route)).await;
    Ok(vec![
        folder,
        self::skills(skills),
        model(route, infos.first(), choice["model"].as_str()),
        date(clock::local_ms().is_some()),
    ])
}

fn no_folder(remembered: Option<&Path>) -> Need {
    let (wrong, repair) = match remembered {
        None => (
            "June has no folder for your conversations yet.".to_owned(),
            "Open June's window and choose one.",
        ),
        Some(root) => (
            format!("June cannot open its folder, {}.", root.display()),
            "Put it back where it was, or choose another in June's window.",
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
                "June cannot write in its folder, {}: {error}.",
                root.display()
            ),
            "Make room on the disk, or allow yourself to write there.",
        ),
    }
}

fn skills(read: Result<(), String>) -> Need {
    match read {
        Ok(()) => Need::met("skills"),
        Err(why) => Need::unmet(
            "skills",
            Level::Stopped,
            format!("June cannot read its skills: {why}."),
            "Correct that folder in `skills`, inside June's folder, or take it out.",
        ),
    }
}

/// Whether `model` can answer through `route`, as `info` tells of it; without
/// one, whether any on this computer can.
fn model(route: &str, info: Option<&Value>, model: Option<&str>) -> Need {
    let stopped = |wrong: String, repair| Need::unmet("model", Level::Stopped, wrong, repair);
    let Some(info) = info else {
        let wrong = format!("June knows no provider called {route}.");
        return stopped(wrong, "Choose another model.");
    };
    let name = info["route"]["name"].as_str().unwrap_or(route);
    // Without the place it adds: "Ollama (this Mac)".
    let name = name.split(" (").next().unwrap_or(name);
    if info["route"]["kind"] != "local" {
        let priced = model.is_none_or(|id| prices::find(route, id).is_some());
        return if info["needsKey"] == true && info["ready"] == false {
            let wrong = format!("June has no key for {name}.");
            stopped(wrong, "Add it where you choose a model.")
        } else if !priced {
            let wrong = "June does not know what this model costs, so it does not ask it.";
            stopped(wrong.to_owned(), "Choose another model.")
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
            "June could not write a receipt, so it looked for no model.".to_owned(),
            "Allow yourself to write in `receipts`, inside June's folder.",
        ),
        (Some(false), Some(_)) => stopped(
            format!("{name} does not answer, so June cannot either."),
            if route == providers::OLLAMA {
                "Open Ollama, or choose another model."
            } else {
                "Open it, or choose another model."
            },
        ),
        (Some(true), Some(asked)) if !has(asked) => stopped(
            format!("The model {asked} is not in {name} any more."),
            "Choose another model, or get this one again.",
        ),
        (_, None) if models().next().is_none() => stopped(
            "June has no model to answer with.".to_owned(),
            "Get one that runs on this computer, or add a provider's key.",
        ),
        _ => Need::met("model"),
    }
}

fn date(known: bool) -> Need {
    if known {
        return Need::met("date");
    }
    Need::unmet(
        "date",
        Level::Limited,
        "June does not know today's date: it cannot read this computer's time zone.".to_owned(),
        "Set the time zone in the computer's settings.",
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
        assert_eq!(model("gone", None, Some("any")).level, Level::Stopped);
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
        assert_eq!(told(false, priced).level, Level::Stopped);
        let unknown = told(true, "no-such-model").wrong.unwrap();
        assert!(unknown.contains("costs"), "{unknown}");
    }

    #[test]
    fn every_need_that_is_not_met_says_what_is_wrong_and_the_repair() {
        let unmet = [
            no_folder(None),
            no_folder(Some(Path::new("/gone"))),
            skills(Err("`x` has no node.json".to_owned())),
            model("gone", None, None),
            date(false),
        ];
        for need in unmet {
            assert_ne!(need.level, Level::Ready);
            for words in [need.wrong.unwrap(), need.repair.unwrap()] {
                assert!(words.ends_with('.') && !words.contains(".."), "{words}");
            }
        }
    }
}
