//! June in one file: making a `.june` file, looking into one and opening it,
//! and the person's skills. The window reads and writes the file; June gets
//! its bytes and says what they hold.

use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use super::{Drawer, Talk, Told, text};
use crate::link::http;
use crate::system;

/// What June takes, in bytes.
const LARGEST: u64 = 64 * 1024 * 1024;
/// The most files of a folder that are offered.
const OFFERED: usize = 5;
const ONLY: &str = "June opens .june files that are dropped here, and no others yet.";
const NOT_YET: &str = "June has no folder yet. Choose one, then drop the file again.";

/// A skill, and what it tells June.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub on: bool,
    /// One of June's own, which the person changed.
    pub own: bool,
    pub text: String,
}

/// What a file from here would hold.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mine {
    /// Each setting in a few words.
    pub settings: Vec<String>,
    pub skills: Vec<Skill>,
}

/// A file that June looked into, and what opening it would do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Looked {
    pub name: String,
    bytes: Arc<Vec<u8>>,
    /// June's mark for the file and what is here, as they were shown.
    seen: String,
    /// Settings that are not set here, and those that are set otherwise.
    pub new: Vec<String>,
    pub differ: Vec<String>,
    /// Each skill that would arrive, with its text.
    pub skills: Vec<(String, String)>,
    /// What is here already.
    pub same: Vec<String>,
    pub with: Parts,
    /// The file's settings take the place of those here.
    pub over: bool,
}

/// The parts of a file that the person wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    pub setup: bool,
    pub skills: bool,
}

impl Parts {
    const ALL: Self = Self {
        setup: true,
        skills: true,
    };

    pub fn any(self) -> bool {
        self.setup || self.skills
    }

    fn named(self) -> String {
        let parts = [(self.setup, "setup"), (self.skills, "skills")];
        let parts = parts.iter().filter(|(on, _)| *on).map(|(_, name)| *name);
        parts.collect::<Vec<_>>().join(",")
    }
}

/// What the drawer holds.
#[derive(Debug)]
pub struct Carry {
    pub mine: Option<Result<Mine, String>>,
    /// The parts of the file to make.
    pub with: Parts,
    pub looked: Option<Looked>,
    /// The `.june` files in the person's downloads, once looked for.
    pub found: Option<Vec<PathBuf>>,
    /// The skill whose text shows.
    pub reads: Option<String>,
    /// What came of the last press.
    pub said: Option<String>,
    /// The file made last.
    pub made: Option<PathBuf>,
    pub busy: bool,
}

/// What the person asks for in the drawer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wish {
    Make,
    /// Show the file made last, in its folder.
    Show,
    /// Look for files in the person's downloads.
    Find,
    LookInto(PathBuf),
    Open,
    /// Put the file away unopened.
    Leave,
    TakeBack,
    Switch(String, bool),
}

/// What came of it.
pub(super) enum News {
    Mine(Result<Mine, String>),
    Found(io::Result<Vec<PathBuf>>),
    Made(PathBuf),
    Looked(Looked),
    /// What arrived, and what takes it back.
    Opened(Vec<String>, Value),
    /// What was changed since and so stays.
    TakenBack(Vec<String>),
    Switched(String),
    Failed(String),
}

impl Talk {
    /// What the drawer holds, while it shows in place of the conversation.
    pub fn carry(&self) -> Option<&Carry> {
        match &self.drawer {
            Some(Drawer::Carry(carry)) => Some(carry),
            _ => None,
        }
    }

    pub fn open_carry(&mut self) {
        if self.can_open_settings() {
            self.drawer = Some(Drawer::Carry(Carry {
                mine: None,
                with: Parts::ALL,
                looked: None,
                found: None,
                reads: None,
                said: None,
                made: None,
                busy: false,
            }));
            self.look_at_mine();
        }
    }

    /// Whether a file was opened here that can be taken back.
    pub fn can_take_back_file(&self) -> bool {
        self.came.is_some()
    }

    /// Files dropped on the window: June looks into the first that is hers.
    pub fn dropped(&mut self, files: &[PathBuf]) {
        let ours = files.iter().find(|file| is_june(file));
        match ours {
            None if files.is_empty() => {}
            None => self.note = Some(ONLY.to_owned()),
            Some(_) if !self.can_open_settings() => self.note = Some(NOT_YET.to_owned()),
            Some(file) => {
                if self.carry().is_none() {
                    self.open_carry();
                }
                self.wish(Wish::LookInto(file.clone()));
            }
        }
    }

    fn look_at_mine(&self) {
        self.line.run(
            |why| Told::Carry(News::Mine(Err(why))),
            |at, tell| {
                let mine = mine(&http::call(at, "/api/carry", None)?);
                tell(Told::Carry(News::Mine(Ok(mine))));
                Ok(())
            },
        );
    }

    /// Does what the person asks, one thing at a time.
    pub fn wish(&mut self, wish: Wish) {
        let Some(Drawer::Carry(carry)) = &mut self.drawer else {
            return;
        };
        if carry.busy {
            return;
        }
        self.note = None;
        let failed = |why| Told::Carry(News::Failed(why));
        let news = |news| Told::Carry(news);
        match wish {
            Wish::Leave => {
                carry.looked = None;
                return;
            }
            Wish::Show => {
                if let Some(file) = &carry.made
                    && let Err(error) = system::reveal(file)
                {
                    carry.said = Some(error.to_string());
                }
                return;
            }
            Wish::Make => {
                let path = format!("/api/carry/file?parts={}", carry.with.named());
                let folder = self.downloads.clone();
                carry.made = None;
                self.line.run(failed, move |at, tell| {
                    let bytes = http::fetch(at, &path, LARGEST)?;
                    tell(news(match put(&folder, &bytes) {
                        Ok(file) => News::Made(file),
                        Err(error) => {
                            News::Failed(format!("{}: {error}", folder.to_string_lossy()))
                        }
                    }));
                    Ok(())
                });
            }
            Wish::Find => {
                let folder = self.downloads.clone();
                self.line.run(failed, move |_, tell| {
                    tell(news(News::Found(files_in(&folder))));
                    Ok(())
                });
            }
            Wish::LookInto(file) => {
                carry.looked = None;
                carry.reads = None;
                self.line.run(failed, move |at, tell| {
                    let name = file.file_name().unwrap_or_default().to_string_lossy();
                    let bytes = match whole(&file) {
                        Ok(bytes) => bytes,
                        Err(error) => {
                            tell(news(News::Failed(format!("{name}: {error}"))));
                            return Ok(());
                        }
                    };
                    let told = http::hand(at, "/api/carry/look", &bytes)?;
                    tell(news(News::Looked(looked(name.into_owned(), bytes, &told))));
                    Ok(())
                });
            }
            Wish::Open => {
                let Some(looked) = carry.looked.clone().filter(|looked| looked.with.any()) else {
                    return;
                };
                let path = format!(
                    "/api/carry/open?parts={}&seen={}{}",
                    looked.with.named(),
                    looked.seen,
                    if looked.over { "&settings=file" } else { "" }
                );
                self.line.run(failed, move |at, tell| {
                    let done = http::hand(at, &path, &looked.bytes)?;
                    let arrived = names(&done["arrived"]);
                    tell(news(News::Opened(arrived, done["undo"].clone())));
                    Ok(())
                });
            }
            Wish::TakeBack => {
                let Some(undo) = self.came.clone() else {
                    return;
                };
                self.line.run(failed, move |at, tell| {
                    let done = http::call(at, "/api/carry/undo", Some(&undo))?;
                    tell(news(News::TakenBack(names(&done["left"]))));
                    Ok(())
                });
            }
            Wish::Switch(name, on) => {
                self.line.run(failed, move |at, tell| {
                    let body = json!({ "name": name, "on": on });
                    http::call(at, "/api/skills/switch", Some(&body))?;
                    let state = if on { "on" } else { "off" };
                    tell(news(News::Switched(format!("{name} is {state} now."))));
                    Ok(())
                });
            }
        }
        carry.busy = true;
        carry.said = None;
    }

    pub(super) fn hear_carry(&mut self, news: News) {
        // It may name another model, which answers from now on.
        let sets = |undo: &Value| !undo["settings"]["lastChoice"].is_null();
        let mut chooses = false;
        let mut looks = true;
        match &news {
            News::Opened(_, undo) => {
                chooses = sets(undo);
                self.came = Some(undo.clone());
            }
            News::TakenBack(_) => chooses = self.came.take().is_some_and(|undo| sets(&undo)),
            News::Switched(_) => {}
            _ => looks = false,
        }
        let said = match &news {
            News::Made(file) => Some(format!("Made {}.", file.to_string_lossy())),
            News::Opened(arrived, _) if arrived.is_empty() => Some("The settings are in.".into()),
            News::Opened(arrived, _) => {
                Some(format!("Arrived, switched off: {}.", arrived.join(", ")))
            }
            News::TakenBack(left) if left.is_empty() => Some("Taken back.".to_owned()),
            News::TakenBack(left) => Some(format!(
                "Taken back, but for what changed since: {}.",
                left.join(", ")
            )),
            News::Switched(said) | News::Failed(said) => Some(said.clone()),
            News::Found(Err(error)) => Some(format!(
                "June cannot look into {}: {error}",
                self.downloads.to_string_lossy()
            )),
            _ => None,
        };
        match &mut self.drawer {
            Some(Drawer::Carry(carry)) => {
                match news {
                    News::Mine(mine) => {
                        carry.mine = Some(mine);
                        return;
                    }
                    News::Found(found) => carry.found = found.ok(),
                    News::Made(file) => carry.made = Some(file),
                    News::Looked(looked) => carry.looked = Some(looked),
                    News::Opened(..) => carry.looked = None,
                    _ => {}
                }
                carry.busy = false;
                carry.said = said;
                if looks {
                    self.look_at_mine();
                }
            }
            // They left the drawer meanwhile.
            _ => self.note = said.or(self.note.take()),
        }
        if looks {
            self.look_at_settings();
        }
        if chooses && self.can_choose() {
            self.asked = None;
            self.open();
        }
    }
}

fn is_june(file: &Path) -> bool {
    let kind = file.extension().unwrap_or_default();
    kind.eq_ignore_ascii_case("june")
}

fn names(list: &Value) -> Vec<String> {
    let list = list.as_array().into_iter().flatten();
    list.filter_map(|name| name.as_str().map(str::to_owned))
        .collect()
}

fn mine(told: &Value) -> Mine {
    let skills = told["skills"].as_array().into_iter().flatten();
    Mine {
        settings: ["lastChoice", "transparency", "knowsPerson"]
            .iter()
            .filter_map(|name| setting(name, &told["setup"][*name]))
            .collect(),
        skills: skills
            .map(|skill| Skill {
                name: text(skill, "name"),
                on: skill["on"] == true,
                own: skill["own"] == true,
                text: text(skill, "text"),
            })
            .collect(),
    }
}

/// A setting in a few words, if it is one.
fn setting(name: &str, value: &Value) -> Option<String> {
    match name {
        "lastChoice" => {
            let (route, model) = (value["route"].as_str()?, value["model"].as_str()?);
            Some(format!("the model {model} through {route}"))
        }
        "transparency" => {
            let much = match value.as_str()? {
                "quiet" => "little",
                "full" => "all",
                _ => "some",
            };
            Some(format!("June shows {much} of its work"))
        }
        "knowsPerson" => Some(match value.as_bool()? {
            true => "June gets to know you".to_owned(),
            false => "June does not get to know you".to_owned(),
        }),
        _ => None,
    }
}

fn looked(name: String, bytes: Vec<u8>, told: &Value) -> Looked {
    let settings = |kind: &str| -> Vec<(String, String)> {
        let names = names(&told["parts"]["setup"][kind]).into_iter();
        names
            .filter_map(|name| {
                let words = setting(&name, &told["setup"][&name])?;
                Some((name, words))
            })
            .collect()
    };
    let words = |list: Vec<(String, String)>| list.into_iter().map(|(_, words)| words).collect();
    let differ = settings("differ").into_iter().map(|(name, words)| {
        let here = setting(&name, &told["here"][&name]).unwrap_or_default();
        format!("{words} (here: {here})")
    });
    let mut same: Vec<String> = words(settings("same"));
    same.extend(names(&told["parts"]["skills"]["same"]));
    let texts = |name: String| {
        let words = text(&told["texts"], &name);
        (name, words)
    };
    Looked {
        name,
        bytes: Arc::new(bytes),
        seen: text(told, "seen"),
        new: words(settings("new")),
        differ: differ.collect(),
        skills: names(&told["arrive"]).into_iter().map(texts).collect(),
        same,
        with: Parts::ALL,
        over: false,
    }
}

/// The person's downloads, or their folder where there are none.
pub(super) fn downloads() -> PathBuf {
    let home = std::env::home_dir().unwrap_or_default();
    let downloads = home.join("Downloads");
    if downloads.is_dir() { downloads } else { home }
}

/// The newest `.june` files in `folder`.
fn files_in(folder: &Path) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let told = entry.metadata()?;
        if told.is_file() && is_june(&entry.path()) {
            files.push((told.modified()?, entry.path()));
        }
    }
    files.sort_by(|a, b| b.cmp(a));
    files.truncate(OFFERED);
    Ok(files.into_iter().map(|(_, file)| file).collect())
}

fn whole(file: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let file = std::fs::File::open(file)?;
    file.take(LARGEST + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LARGEST {
        return Err(io::Error::other("it is larger than a .june file can be"));
    }
    Ok(bytes)
}

/// Writes `bytes` to a new file in `folder`, over none that is there.
fn put(folder: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    for turn in 1..1_000 {
        let name = match turn {
            1 => "June.june".to_owned(),
            _ => format!("June {turn}.june"),
        };
        let path = folder.join(name);
        let mut file = match options.open(&path) {
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            file => file?,
        };
        if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(error);
        }
        return Ok(path);
    }
    Err(io::Error::other("there are too many June files"))
}
