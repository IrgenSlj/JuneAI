//! The `.june` file: June's set-up and skills in one file, for another
//! computer, a backup or a friend (`docs/june-file.md`). It holds no lock and
//! so nothing private. A skill from a file arrives switched off, in
//! `skills-off/`, where nothing reads it as a skill.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use june_core::{canonical_json, hex};
use june_runtime::rights;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::disk;
use crate::{config, console};

pub mod command;
mod private;
pub(crate) mod served;
mod zip;

use zip::Entry;

const MIME: &str = "application/x-june";
const VERSION: u64 = 1;
const SETUP: &str = "setup.json";
const ON: &str = "skills";
const OFF: &str = "skills-off";
/// The most a file may hold, in bytes and in entries.
pub(crate) const LARGEST: u64 = 64 * 1024 * 1024;
const MOST: usize = 4_096;
const TOO_LARGE: &str = "That is more than a .june file holds: 64 MB, or 4,096 files.";
const ODD: &str = "This is no whole .june file: it is damaged, cut short or changed by another \
                   program. Nothing was changed.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Setup,
    Skills,
}

impl Part {
    pub const ALL: [Self; 2] = [Self::Setup, Self::Skills];

    pub fn name(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Skills => "skills",
        }
    }

    /// The parts in `names`, with commas between them.
    fn all_in(names: &str) -> Result<Vec<Self>, String> {
        let part = |name: &str| {
            let known = Self::ALL.into_iter().find(|part| part.name() == name);
            known.ok_or_else(|| {
                format!("`{name}` is no part of a .june file yet. There are setup and skills.")
            })
        };
        names.split(',').map(|name| part(name.trim())).collect()
    }

    /// The part that the entry at `path` belongs to.
    fn of(path: &str) -> Option<Self> {
        let skill = path.strip_prefix("skills/");
        if path == SETUP {
            Some(Self::Setup)
        } else {
            skill
                .filter(|rest| rest.contains('/'))
                .map(|_| Self::Skills)
        }
    }
}

/// A folder of one skill: its files by their path in it.
type Folder = BTreeMap<String, Vec<u8>>;

/// A `.june` file that was checked whole.
#[derive(Debug, Default, PartialEq)]
pub struct Carried {
    setup: Option<Map<String, Value>>,
    skills: BTreeMap<String, Folder>,
}

/// A new file and what stayed out of it.
#[derive(Debug)]
pub struct Made {
    pub bytes: Vec<u8>,
    pub skills: Vec<String>,
    pub left_out: Vec<String>,
}

/// Makes a file of `parts` from the vault at `root` and June's `settings`,
/// or says what in them must not leave. `home` is the person's folder.
pub fn make(root: &Path, settings: &Value, home: &Path, parts: &[Part]) -> Result<Made, String> {
    let own: Vec<String> = [root, home]
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .filter(|path| path.len() > 1)
        .collect();
    let mut entries = Vec::new();
    if parts.contains(&Part::Setup) {
        let setup = Value::Object(setup(settings)?);
        entries.push((SETUP.to_owned(), canonical_json(&setup).into_bytes()));
    }
    let (mut skills, mut left_out) = (BTreeMap::new(), Vec::new());
    if parts.contains(&Part::Skills) {
        (skills, left_out) = skills_of(root)?;
    }
    for (name, folder) in &skills {
        for (path, bytes) in folder {
            entries.push((format!("{ON}/{name}/{path}"), bytes.clone()));
        }
    }
    for (path, bytes) in &entries {
        let text = String::from_utf8_lossy(bytes);
        if let Some((line, what)) = private::found(&text, &own) {
            return Err(format!(
                "No file was made: {path}, line {line}, holds {what}. Take it out first."
            ));
        }
    }
    let bytes = pack(entries);
    // What is made must open.
    read(&bytes).map_err(|_| TOO_LARGE)?;
    let skills = skills.into_keys().collect();
    Ok(Made {
        bytes,
        skills,
        left_out,
    })
}

/// The settings that may travel, and no other: a new one stays out until it
/// is added here. That June gets to know the person goes only switched off,
/// so no file can switch it on.
fn setup(settings: &Value) -> Result<Map<String, Value>, String> {
    let mut setup = Map::new();
    let transparency = &settings["transparency"];
    if ["quiet", "glance", "full"]
        .iter()
        .any(|one| transparency == one)
    {
        setup.insert("transparency".to_owned(), transparency.clone());
    }
    let last = &settings["lastChoice"];
    if let (Some(route), Some(model)) = (last["route"].as_str(), last["model"].as_str()) {
        let plain =
            |name: &str| !name.is_empty() && name.len() <= 200 && !name.contains(char::is_control);
        if !plain(route) || !plain(model) {
            return Err("The last model chosen has no plain name.".to_owned());
        }
        let choice = json!({ "route": route, "model": model });
        setup.insert("lastChoice".to_owned(), choice);
    }
    if settings[config::KNOWS] == false {
        setup.insert(config::KNOWS.to_owned(), json!(false));
    }
    Ok(setup)
}

/// The skills in the vault at `root`, on or off, and what stays out: a file
/// that is in no skill, and one switched off beside another of its name. The
/// nodes June ships are in every vault, so they go only once changed.
fn skills_of(root: &Path) -> Result<(BTreeMap<String, Folder>, Vec<String>), String> {
    let (mut skills, mut left_out) = (BTreeMap::new(), Vec::new());
    let unread = |error: io::Error| format!("June cannot read the skills: {error}");
    for place in [ON, OFF] {
        for (name, path) in names_in(&root.join(place)).map_err(unread)? {
            let shown = format!("{place}/{name}");
            if !path.is_dir() || skills.contains_key(&name) {
                left_out.push(shown);
                continue;
            }
            let folder = folder(&path)?;
            if !folder.is_empty() && !console::shipped(&name, &folder) {
                skills.insert(name, folder);
            }
        }
    }
    Ok((skills, left_out))
}

/// Every file in the folder at `path`, by its path there.
fn folder(path: &Path) -> Result<Folder, String> {
    let mut files = Folder::new();
    let mut open = vec![(String::new(), path.to_owned())];
    let mut size = 0;
    while let Some((before, path)) = open.pop() {
        let told = path.symlink_metadata();
        let read = told.and_then(|told| {
            if told.is_symlink() {
                let link = "it is a link, and June does not follow links in a skill";
                return Err(io::Error::other(link));
            }
            if told.is_dir() {
                for (name, path) in names_in(&path)? {
                    open.push((format!("{before}/{name}"), path));
                }
                return Ok(());
            }
            size += told.len();
            if size > LARGEST || files.len() >= MOST {
                return Err(io::Error::other(TOO_LARGE));
            }
            let name = before.strip_prefix('/').ok_or_else(|| {
                let file = "it is a file, and a skill is a folder";
                io::Error::other(file)
            })?;
            files.insert(name.to_owned(), std::fs::read(&path)?);
            Ok(())
        });
        read.map_err(|error| format!("June cannot take {}: {error}", path.display()))?;
    }
    Ok(files)
}

/// What the folder at `path` holds, but for hidden files; nothing if it is
/// not there.
fn names_in(path: &Path) -> io::Result<BTreeMap<String, PathBuf>> {
    let entries = match std::fs::read_dir(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        entries => entries?,
    };
    let mut names = BTreeMap::new();
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().into_string();
        let name =
            name.map_err(|name| io::Error::other(format!("odd name: {}", name.display())))?;
        if name.starts_with('.') {
            continue;
        }
        if !is_plain(&name) {
            return Err(io::Error::other(format!(
                "`{name}` is a name that not every computer can hold"
            )));
        }
        names.insert(name, entry.path());
    }
    Ok(names)
}

/// Whether every system can hold a file called `name`, and none reads more
/// into it than a name.
fn is_plain(name: &str) -> bool {
    let odd = |c: char| c.is_control() || "/\\:*?\"<>|".contains(c);
    let stem = name.split('.').next().unwrap_or_default().to_lowercase();
    let port = |kind: &str| {
        let number = stem.strip_prefix(kind);
        number.is_some_and(|number| number.len() == 1 && number.parse::<u8>().is_ok())
    };
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && !name.ends_with(['.', ' '])
        && !name.contains(odd)
        && !["con", "prn", "aux", "nul"].contains(&&*stem)
        && !port("com")
        && !port("lpt")
}

fn pack(mut entries: Vec<Entry>) -> Vec<u8> {
    entries.sort();
    let manifest = manifest(&entries).into_bytes();
    let mut all = vec![
        ("mimetype".to_owned(), MIME.into()),
        ("manifest.json".to_owned(), manifest),
    ];
    all.append(&mut entries);
    zip::write(&all)
}

fn manifest(entries: &[Entry]) -> String {
    let mut parts = Map::new();
    for part in Part::ALL {
        let files = entries
            .iter()
            .filter(|(path, _)| Part::of(path) == Some(part));
        let files: Vec<Value> = files
            .map(|(path, bytes)| {
                let digest = hex(&Sha256::digest(bytes));
                json!({ "path": path, "size": bytes.len(), "sha256": digest })
            })
            .collect();
        if !files.is_empty() {
            parts.insert(part.name().to_owned(), json!({ "files": files }));
        }
    }
    canonical_json(&json!({
        "kind": "june",
        "formatVersion": VERSION,
        "minReader": VERSION,
        "parts": parts,
    }))
}

/// Checks `bytes` whole and reads them; on any doubt it says why not. Only
/// what June itself would write for that content passes.
pub fn read(bytes: &[u8]) -> Result<Carried, String> {
    let mut entries = zip::read(bytes).ok_or(ODD)?;
    if entries.len() < 2 || entries.len() > MOST || bytes.len() as u64 > LARGEST {
        return Err(ODD.to_owned());
    }
    let files = entries.split_off(2);
    let told: Value = serde_json::from_slice(&entries[1].1).map_err(|_| ODD)?;
    if entries[0].1 != MIME.as_bytes() || told["kind"] != "june" {
        return Err("This is not a .june file. Nothing was changed.".to_owned());
    }
    let newer = |field: &str| {
        told[field]
            .as_u64()
            .is_some_and(|version| version > VERSION)
    };
    if newer("formatVersion") || newer("minReader") {
        return Err(
            "A newer June made this file. Update June to open it. Nothing was changed.".into(),
        );
    }
    if pack(files.clone()) != bytes {
        return Err(ODD.to_owned());
    }
    let mut carried = Carried::default();
    let mut names = std::collections::BTreeSet::new();
    for (path, content) in files {
        // Some systems hold "A" and "a" as one file.
        let plain = path.split('/').all(is_plain) && names.insert(path.to_lowercase());
        match Part::of(&path).filter(|_| plain) {
            Some(Part::Setup) => {
                let told: Value = serde_json::from_slice(&content).map_err(|_| ODD)?;
                let known = setup(&told).map_err(|_| ODD)?;
                if Value::Object(known.clone()) != told {
                    return Err(
                        "The file holds a setting June does not know. Nothing was changed.".into(),
                    );
                }
                carried.setup = Some(known);
            }
            Some(Part::Skills) => {
                let mut parts = path.splitn(3, '/').skip(1).map(str::to_owned);
                let (Some(skill), Some(file)) = (parts.next(), parts.next()) else {
                    return Err(ODD.to_owned());
                };
                carried
                    .skills
                    .entry(skill)
                    .or_default()
                    .insert(file, content);
            }
            None => {
                return Err(
                    "The file holds something June does not know. Nothing was changed.".into(),
                );
            }
        }
    }
    Ok(carried)
}

/// What opening a file would do: by part, what is new, what is here already
/// and what differs from what is here.
#[derive(Debug, Default, PartialEq)]
pub struct Plan {
    setup: Option<Meets>,
    skills: Option<Meets>,
    /// Each skill that arrives, by the folder it gets in `skills-off/`.
    arrive: BTreeMap<String, Folder>,
}

#[derive(Debug, Default, PartialEq)]
struct Meets {
    new: Vec<String>,
    same: Vec<String>,
    differ: Vec<String>,
}

impl Meets {
    fn told(&self) -> Value {
        json!({ "new": self.new, "same": self.same, "differ": self.differ })
    }
}

impl Plan {
    pub fn told(&self) -> Value {
        let mut parts = Map::new();
        for (part, meets) in [(Part::Setup, &self.setup), (Part::Skills, &self.skills)] {
            if let Some(meets) = meets {
                parts.insert(part.name().to_owned(), meets.told());
            }
        }
        json!({ "parts": parts, "arrive": self.arrive.keys().collect::<Vec<_>>() })
    }
}

/// Compares `parts` of the file with the vault at `root` and June's
/// `settings` there. Nothing is written.
pub fn plan(carried: &Carried, root: &Path, saved: &Value, parts: &[Part]) -> Result<Plan, String> {
    let mut plan = Plan::default();
    if let Some(setup) = carried
        .setup
        .as_ref()
        .filter(|_| parts.contains(&Part::Setup))
    {
        let meets = plan.setup.insert(Meets::default());
        for (name, value) in setup {
            let kind = match saved.get(name) {
                None => &mut meets.new,
                Some(here) if here == value => &mut meets.same,
                Some(_) => &mut meets.differ,
            };
            kind.push(name.clone());
        }
    }
    if parts.contains(&Part::Skills) && !carried.skills.is_empty() {
        let meets = plan.skills.insert(Meets::default());
        for (name, files) in &carried.skills {
            let kind = match place(root, name, files)? {
                None => &mut meets.same,
                Some(to) => {
                    let kind = if to == *name {
                        &mut meets.new
                    } else {
                        &mut meets.differ
                    };
                    plan.arrive.insert(to, files.clone());
                    kind
                }
            };
            kind.push(name.clone());
        }
    }
    Ok(plan)
}

/// The name under which the skill `name` arrives, or none if one with the
/// same files is here.
fn place(root: &Path, name: &str, files: &Folder) -> Result<Option<String>, String> {
    let is_free = |place: &str, name: &str| root.join(place).join(name).symlink_metadata().is_err();
    let is_same = |place: &str, name: &str| {
        folder(&root.join(place).join(name)).is_ok_and(|here| here == *files)
    };
    if is_same(ON, name) {
        return Ok(None);
    }
    for turn in 1..=MOST {
        let to = beside(name, turn);
        if is_same(OFF, &to) {
            return Ok(None);
        }
        if is_free(OFF, &to) && (turn > 1 || is_free(ON, &to)) {
            return Ok(Some(to));
        }
    }
    Err(format!("There are too many skills called {name}."))
}

/// What a skill called `name` is called at its `turn`, where others have
/// that name.
fn beside(name: &str, turn: usize) -> String {
    match turn {
        1 => name.to_owned(),
        2 => format!("{name} (from file)"),
        _ => format!("{name} (from file {})", turn - 1),
    }
}

/// Does what [`plan`] told, all of it or nothing. A setting that differs
/// stays as it is here, unless `use_settings`. The caller holds the vault's
/// lock. Returns what [`served::take_back`] needs to undo it.
pub async fn open(
    carried: &Carried,
    plan: Plan,
    root: &Path,
    config_dir: &Path,
    use_settings: bool,
) -> Result<Value, String> {
    let marks: Map<String, Value> = plan
        .arrive
        .iter()
        .map(|(name, files)| (name.clone(), mark(files).into()))
        .collect();
    let mut set = Map::new();
    let failed = |error: io::Error| format!("Nothing was changed: {error}");
    let vault = root.to_owned();
    let arrive = move || arrive(&vault, &plan.arrive).map(|came| (came, plan.setup.is_some()));
    let arrived = tokio::task::spawn_blocking(arrive).await;
    let (came, sets) = arrived
        .map_err(io::Error::other)
        .flatten()
        .map_err(failed)?;
    let Some(setup) = carried.setup.as_ref().filter(|_| sets) else {
        return Ok(json!({ "skills": marks, "settings": set }));
    };
    let changed = config::update_config(config_dir, |config| {
        for (name, value) in setup {
            if use_settings || !config.contains_key(name) {
                let from = config.insert(name.clone(), value.clone());
                if from.as_ref() != Some(value) {
                    set.insert(name.clone(), json!({ "from": from, "to": value }));
                }
            }
        }
    });
    if let Err(error) = changed.await {
        take_back(&came);
        return Err(failed(error));
    }
    Ok(json!({ "skills": marks, "settings": set }))
}

/// A digest over the files in `folder` and their names.
fn mark(folder: &Folder) -> String {
    let entry = |(path, bytes): (&String, &Vec<u8>)| (format!("{ON}/x/{path}"), bytes.clone());
    let entries: Vec<Entry> = folder.iter().map(entry).collect();
    hex(&Sha256::digest(manifest(&entries)))
}

/// Puts each skill in its folder of `skills-off/`, and returns those folders.
/// They are made elsewhere first, so none is ever there in part.
fn arrive(root: &Path, skills: &BTreeMap<String, Folder>) -> io::Result<Vec<PathBuf>> {
    if skills.is_empty() {
        return Ok(Vec::new());
    }
    let made = root
        .join(".june")
        .join(format!("import-{}", crate::random::hex::<8>()));
    let mut came = Vec::new();
    let put = || {
        for (name, files) in skills {
            for (path, bytes) in files {
                let target = made.join(name).join(path);
                rights::make_folder(target.parent().unwrap_or(&made))?;
                disk::replace(&target, bytes)?;
            }
        }
        rights::make_folder(&root.join(OFF))?;
        for name in skills.keys() {
            let target = root.join(OFF).join(name);
            std::fs::rename(made.join(name), &target)?;
            came.push(target);
        }
        Ok(())
    };
    let put: io::Result<()> = { put }();
    let _ = std::fs::remove_dir_all(&made);
    if let Err(error) = put {
        take_back(&came);
        return Err(error);
    }
    Ok(came)
}

/// Takes away folders that came a moment ago.
fn take_back(came: &[PathBuf]) {
    for folder in came {
        let _ = std::fs::remove_dir_all(folder);
    }
}

#[cfg(test)]
mod tests;
