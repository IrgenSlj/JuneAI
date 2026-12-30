//! The `.june` file for the window. The window reads and writes the file
//! itself and hands June its bytes, so June opens no path that she is told.
//! A file opens only as it was shown, and one press takes it back.

use super::*;
use crate::skills;

/// The most of a skill's text that is shown, in characters.
const SHOWN: usize = 20_000;
const CHANGED: &str = "Something changed since you looked at this file. Look at it again. \
                       Nothing was changed.";
const BUSY: &str = "June is still at work in a conversation that this changes. Let it end, then \
                    press again. Nothing was changed.";

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let done = tokio::task::spawn_blocking(work).await;
    done.map_err(|error| error.to_string())?
}

/// What a file from here would hold: the settings, each skill with its text
/// and whether it is on, and how much there is that is private.
pub(crate) async fn mine(root: PathBuf, config_dir: &Path) -> Result<Value, String> {
    let setup = setup(&config::settings(config_dir).await).unwrap_or_default();
    let vault = root.clone();
    let private = blocking(move || {
        let counted = |counted: Result<(usize, Vec<String>), String>| match counted {
            Ok((count, left_out)) => json!({ "count": count, "leftOut": left_out }),
            Err(why) => json!({ "why": why }),
        };
        let memories = memories::of(&vault).map(|(files, left)| (files.len(), left));
        let conversations = conversations::of(&vault).map(|(_, count, left)| (count, left));
        Ok((counted(memories), counted(conversations)))
    });
    let skills = blocking(move || {
        let mut skills = Vec::new();
        for (place, on) in [(ON, true), (OFF, false)] {
            let names = names_in(&root.join(place)).map_err(|error| error.to_string())?;
            for (name, path) in names.into_iter().filter(|(_, path)| path.is_dir()) {
                let files = folder(&path);
                if files
                    .as_ref()
                    .is_ok_and(|files| files.is_empty() || console::shipped(&name, files))
                {
                    continue;
                }
                let text = files.map_or_else(|why| why, |files| text(&files));
                let own = is_own(&name);
                skills.push(json!({ "name": name, "on": on, "own": own, "text": text }));
            }
        }
        Ok(skills)
    });
    let (memories, conversations) = private.await?;
    Ok(json!({
        "setup": setup,
        "skills": skills.await?,
        "memories": memories,
        "conversations": conversations,
    }))
}

/// June's own nodes. One that the person changed travels, but only their hand
/// puts it in the place of June's.
fn is_own(name: &str) -> bool {
    name == "core" || name == console::NODE
}

fn text(files: &Folder) -> String {
    let Some(bytes) = files.get("SKILL.md") else {
        return "This folder has no SKILL.md.".to_owned();
    };
    let text = String::from_utf8_lossy(bytes);
    let mut shown: String = text.chars().take(SHOWN).collect();
    if shown.len() < text.len() {
        shown.push_str("\n\nThis is not all of it: the rest is in the file.");
    }
    shown
}

/// Makes the file with these `parts`, locked if there is a `phrase`.
pub(crate) async fn file(
    root: PathBuf,
    config_dir: &Path,
    home: PathBuf,
    parts: Vec<Part>,
    phrase: Option<String>,
) -> Result<Vec<u8>, String> {
    let settings = config::settings(config_dir).await;
    blocking(move || make(&root, &settings, &home, &parts)?.shut(phrase.as_deref())).await
}

/// The parts that a call names. A private one needs a file with a lock.
pub(crate) fn parts(names: &str, locked: bool) -> Result<Vec<Part>, String> {
    let parts = Part::all_in(names)?;
    match parts.iter().find(|part| part.is_private() && !locked) {
        Some(part) => Err(format!(
            "The {} go only into a file with a pass phrase.",
            part.name()
        )),
        None => Ok(parts),
    }
}

/// A file that the window gave, with its lock open.
pub(crate) struct Given {
    carried: Carried,
    digest: String,
}

/// Reads the file in `body`, after its pass phrase in a line of its own if it
/// comes `with_phrase`. None if it has a lock and no phrase came.
pub(crate) async fn given(body: Bytes, with_phrase: bool) -> Result<Option<Given>, String> {
    blocking(move || {
        let digest = |bytes: &[u8]| hex(&Sha256::digest(bytes));
        if !with_phrase {
            if age::is_locked(&body) {
                return Ok(None);
            }
            let (carried, digest) = (read(&body)?, digest(&body));
            return Ok(Some(Given { carried, digest }));
        }
        let end = body.iter().position(|byte| *byte == b'\n').ok_or(ODD)?;
        let phrase = str::from_utf8(&body[..end]).map_err(|_| ODD)?;
        let bytes = unlock(&body[end + 1..], phrase)?;
        let (carried, digest) = (check(&bytes)?, digest(&bytes));
        Ok(Some(Given { carried, digest }))
    })
    .await
}

/// What opening the file `given` would do here. Its `seen` names both.
pub(crate) async fn look(
    root: PathBuf,
    config_dir: &Path,
    given: Option<Given>,
) -> Result<Value, String> {
    match given {
        Some(given) => Ok(meet(root, config_dir, given).await?.1),
        None => Ok(json!({ "locked": true })),
    }
}

async fn meet(
    root: PathBuf,
    config_dir: &Path,
    given: Given,
) -> Result<(Carried, Value, Value), String> {
    let saved = config::load_config(config_dir).await;
    let saved = Value::Object(saved.map_err(|error| error.to_string())?);
    blocking(move || {
        let Given { carried, digest } = given;
        let plan = plan(&carried, &root, &saved, &Part::ALL)?;
        let mut told = plan.told();
        let texts: Map<String, Value> = plan
            .arrive
            .iter()
            .map(|(name, files)| (name.clone(), text(files).into()))
            .collect();
        told["texts"] = texts.into();
        told["setup"] = carried.setup.clone().unwrap_or_default().into();
        told["here"] = setup(&saved).unwrap_or_default().into();
        let mut seen = Sha256::new();
        seen.update(canonical_json(&told));
        seen.update(digest);
        told["seen"] = hex(&seen.finalize()).into();
        Ok((carried, told, saved))
    })
    .await
}

/// How the person wants a file opened.
pub(crate) struct Wanted<'a> {
    /// What `look` told of it.
    pub(crate) seen: &'a str,
    pub(crate) parts: &'a [Part],
    pub(crate) use_settings: bool,
    /// Of each conversation only its title and days.
    pub(crate) compact: bool,
}

/// Opens the file `given` as `wanted`, if it and what is here are still what
/// the person saw, and no conversation that changes is `busy`. Returns what
/// arrived and what an undo needs.
pub(crate) async fn open_seen(
    root: PathBuf,
    config_dir: &Path,
    given: Given,
    wanted: Wanted<'_>,
    busy: impl Fn(&[String]) -> bool,
) -> Result<Value, String> {
    let (mut carried, told, saved) = meet(root.clone(), config_dir, given).await?;
    if told["seen"] != wanted.seen {
        return Err(CHANGED.to_owned());
    }
    if wanted.compact {
        carried.compact();
    }
    let (at, parts) = (root.clone(), wanted.parts.to_vec());
    let (carried, plan) = blocking(move || {
        let plan = plan(&carried, &at, &saved, &parts)?;
        Ok((carried, plan))
    })
    .await?;
    let ids = plan.changes.iter().filter_map(|change| change.of.clone());
    if busy(&ids.collect::<Vec<_>>()) {
        return Err(BUSY.to_owned());
    }
    let arrived: Vec<String> = plan.arrive.keys().cloned().collect();
    let (memories, conversations) = plan.counts();
    let undo = open(&carried, plan, &root, config_dir, wanted.use_settings).await?;
    Ok(json!({
        "arrived": arrived,
        "memories": memories,
        "conversations": conversations,
        "undo": undo,
    }))
}

/// Takes back what [`open`] did, as `undo` tells it. What was changed since
/// stays, and is named.
pub(crate) async fn take_back(
    root: PathBuf,
    config_dir: &Path,
    undo: &Value,
    busy: impl Fn(&[String]) -> bool,
) -> Result<Value, String> {
    let changes = undo["changes"].clone();
    if busy(&changes::conversations_in(&changes)) {
        return Err(BUSY.to_owned());
    }
    let skills = undo["skills"].as_object().cloned().unwrap_or_default();
    let mut left = blocking(move || {
        let undone = changes::undo_told(&root, &changes);
        let mut left = undone.map_err(|error| error.to_string())?;
        for (name, digest) in skills {
            let path = root.join(OFF).join(&name);
            let same = is_plain(&name) && folder(&path).is_ok_and(|files| mark(&files) == digest);
            // Out of sight in one step, so it is never there in part.
            let gone = root
                .join(".june")
                .join(format!("undone-{}", crate::random::hex::<8>()));
            if same && std::fs::rename(&path, &gone).is_ok() {
                let _ = std::fs::remove_dir_all(gone);
            } else {
                left.push(name);
            }
        }
        Ok(left)
    })
    .await?;
    let settings = undo["settings"].as_object().cloned().unwrap_or_default();
    if settings.is_empty() {
        return Ok(json!({ "left": left }));
    }
    let changed = config::update_config(config_dir, |config| {
        for (name, set) in settings {
            let from = &set["from"];
            // Only a setting that a file may bring, and only its plain value.
            let known = |value: &Value| {
                let alone = Value::Object(Map::from_iter([(name.clone(), value.clone())]));
                setup(&alone).is_ok_and(|setup| Value::Object(setup) == alone)
            };
            let is_ours = known(&set["to"]) && config.get(&name) == Some(&set["to"]);
            if is_ours && from.is_null() {
                config.remove(&name);
            } else if is_ours && known(from) {
                config.insert(name, from.clone());
            } else {
                left.push(name);
            }
        }
    });
    changed.await.map_err(|error| error.to_string())?;
    Ok(json!({ "left": left }))
}

/// Switches the skill `name` on or off, by moving its folder. One comes on
/// only if June can use it.
pub(crate) async fn switch(root: PathBuf, name: String, on: bool) -> Result<(), String> {
    blocking(move || {
        let from = root.join(if on { OFF } else { ON }).join(&name);
        if !is_plain(&name) || !from.is_dir() {
            return Err("There is no skill of that name there.".to_owned());
        }
        let base = name.strip_suffix(')').and_then(|name| {
            let (base, _) = name.split_once(" (from file")?;
            Some(base)
        });
        let base = base.unwrap_or(&name);
        if is_own(base) {
            return Err(format!(
                "`{base}` is one of June's own. Change it by hand, in the folder skills."
            ));
        }
        let to = if on {
            let to = root.join(ON).join(base);
            if to.symlink_metadata().is_ok() {
                return Err(format!(
                    "A skill called {base} is on already: switch that one off first."
                ));
            }
            let named = |(path, bytes): (String, Vec<u8>)| {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                (format!("{base}/{path}"), text)
            };
            let files = folder(&from)?.into_iter().map(named).collect();
            let wrong = skills::misfit(&root, base, files).map_err(|error| error.to_string())?;
            if !wrong.is_empty() {
                let wrong: Vec<_> = wrong.iter().map(ToString::to_string).collect();
                return Err(format!(
                    "June cannot use {name}, so it stays off: {}.",
                    wrong.join("; ")
                ));
            }
            to
        } else {
            free(&root.join(OFF), &name)?
        };
        let moved = to.parent().map_or(Ok(()), rights::make_folder);
        moved
            .and_then(|()| std::fs::rename(&from, &to))
            .map_err(|error| format!("Nothing was changed: {error}"))
    })
    .await
}

/// A place in the folder `at` for the skill `name`, beside others of its name.
fn free(at: &Path, name: &str) -> Result<PathBuf, String> {
    (1..=MOST)
        .map(|turn| at.join(beside(name, turn)))
        .find(|to| to.symlink_metadata().is_err())
        .ok_or_else(|| format!("There are too many skills called {name}."))
}
