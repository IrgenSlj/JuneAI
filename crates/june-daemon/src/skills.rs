//! The skills in a vault, as June loads them: one that is wrong stops only itself.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use june_harness::node::spec::NodeKind;
use june_harness::node::{Library, LibraryError};
use serde_json::{Value, json};

use crate::console;
use crate::own::skills::Skill;
use crate::web::HttpError;

/// The skills that June can use, and those she leaves aside.
pub(crate) struct Skills {
    pub library: Library,
    /// What is wrong with each one left aside, by its folder.
    pub aside: BTreeMap<String, Vec<LibraryError>>,
}

impl Skills {
    /// Those a chat may open: neither the core nor the chat's own node, nor
    /// one with steps, which June runs and nobody reads.
    pub(crate) fn to_open(&self) -> Vec<Skill> {
        let nodes = self.library.nodes().filter(|node| {
            node.spec.kind != NodeKind::Core
                && node.id != console::NODE
                && node.spec.steps.is_empty()
        });
        nodes
            .map(|node| {
                let rules = node.spec.rules.iter();
                let rules = rules.map(|rule| format!("\n- {}", rule.text));
                Skill {
                    name: node.id.clone(),
                    description: node.front.description.clone(),
                    text: node.body.trim().to_owned() + &rules.collect::<String>(),
                }
            })
            .collect()
    }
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
    let alone = alone(&files);
    files.extend(alone.iter().map(|(p, t)| (p.as_str(), t.as_str())));
    load(&files, chat)
}

/// The `node.json` of each skill that comes as `SKILL.md` alone: the narrowest
/// limits there are. The core and the chat node need their own.
fn alone(files: &[(&str, &str)]) -> Vec<(String, String)> {
    let folder = |path: &str| path.split('/').next().unwrap_or_default().to_owned();
    let Some(core) = files.iter().find(|file| is_core(file)) else {
        return Vec::new();
    };
    let core = folder(core.0);
    let limits = json!({
        "schema": 1,
        "kind": "procedure",
        "parents": [core],
        "tools": { "allow": [] },
        "caveats": { "effects": [], "data": [], "autonomy": "ask", "egress": ["local"] },
    });
    let given: BTreeSet<_> = files.iter().map(|(path, _)| *path).collect();
    let skills = files.iter().filter(|(path, _)| path.ends_with("/SKILL.md"));
    skills
        .map(|(path, _)| folder(path))
        .filter(|name| *name != core && name != console::NODE)
        .map(|name| format!("{name}/node.json"))
        .filter(|path| !given.contains(&path[..]))
        .map(|path| (path, limits.to_string()))
        .collect()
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
