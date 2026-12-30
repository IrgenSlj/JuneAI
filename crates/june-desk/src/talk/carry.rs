//! June in one file: making a `.june` file, looking into one and opening it,
//! and the person's skills. The window reads and writes the file; June gets
//! its bytes and says what they hold.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::{self, Read, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use june_protocol::{Endpoint, plainly};
use serde_json::{Value, json};

use super::{Drawer, Talk, Told, text};
use crate::link::http;
use crate::system;

/// What June takes, in bytes, with a lock.
const LARGEST: u64 = (64 * 1024 + 64) * 1024;
/// The most files of a folder that are offered.
const OFFERED: usize = 5;
const ONLY: &str = "June opens .june files that are dropped here, and no others yet.";
const TWO: &str = "The two pass phrases differ. Type both again. No file was made.";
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
    pub memories: Private,
    pub conversations: Private,
}

/// What there is of something that goes only under a lock.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Private {
    pub count: u64,
    /// What June would leave out of the file.
    pub left_out: Vec<String>,
    /// Why June cannot take it.
    pub why: Option<String>,
}

/// A pass phrase, as far as it is typed. It shows in no record.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Phrase(pub String);

impl std::fmt::Debug for Phrase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Phrase(..)")
    }
}

/// A file with a lock, before its pass phrase.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shut {
    pub name: String,
    bytes: Arc<Vec<u8>>,
    pub phrase: Phrase,
    /// It has not shown yet: the caret goes to its field.
    pub is_new: bool,
}

/// A file that June looked into, and what opening it would do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Looked {
    pub name: String,
    /// With its pass phrase in a line before it, if it has a lock.
    bytes: Arc<Vec<u8>>,
    is_locked: bool,
    /// June's mark for the file and what is here, as they were shown.
    seen: String,
    /// Settings that are not set here, and those that are set otherwise.
    pub new: Vec<String>,
    pub differ: Vec<String>,
    /// Each skill that would arrive, with its text.
    pub skills: Vec<(String, String)>,
    /// What is here already.
    pub same: Vec<String>,
    /// The files of memories that arrive, if the file holds some.
    pub memories: Option<Vec<String>>,
    pub conversations: Option<Talks>,
    pub with: Parts,
    /// The file's settings take the place of those here.
    pub over: bool,
    /// Of each conversation only its title and days.
    pub compact: bool,
}

/// How many conversations of a file are what here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Talks {
    pub new: usize,
    /// They go on where the one here ends.
    pub longer: usize,
    /// They went another way than the one here.
    pub parted: usize,
    pub erased: usize,
}

impl Talks {
    pub fn arrive(self) -> usize {
        self.new + self.longer + self.parted
    }
}

/// The parts of a file that the person wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    pub setup: bool,
    pub skills: bool,
    pub memories: bool,
    pub conversations: bool,
}

impl Parts {
    const ALL: Self = Self {
        setup: true,
        skills: true,
        memories: true,
        conversations: true,
    };
    /// What goes in if the person says no more.
    const PLAIN: Self = Self {
        memories: false,
        conversations: false,
        ..Self::ALL
    };

    pub fn any(self) -> bool {
        self.setup || self.skills || self.is_private()
    }

    /// Whether they go only under a lock.
    pub fn is_private(self) -> bool {
        self.memories || self.conversations
    }

    fn named(self) -> String {
        let parts = [
            (self.setup, "setup"),
            (self.skills, "skills"),
            (self.memories, "memories"),
            (self.conversations, "conversations"),
        ];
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
    /// The pass phrase for it, typed twice.
    pub phrase: [Phrase; 2],
    /// A file that waits for its pass phrase.
    pub shut: Option<Shut>,
    pub looked: Option<Looked>,
    /// The `.june` files in the person's downloads, once looked for.
    pub found: Option<Vec<PathBuf>>,
    /// The skill whose text shows.
    pub reads: Option<String>,
    /// What came of the last press.
    pub said: Option<String>,
    /// It is new, and comes into view where the person has scrolled away.
    pub is_news: bool,
    /// The file made last.
    pub made: Option<PathBuf>,
    pub busy: bool,
}

impl Looked {
    /// Where June opens it, with what the person chose.
    fn opens(&self) -> String {
        let over = if self.over { "&settings=file" } else { "" };
        let compact = if self.compact { "&compact=yes" } else { "" };
        let phrase = if self.is_locked { "&phrase=first" } else { "" };
        let (parts, seen) = (self.with.named(), &self.seen);
        format!("/api/carry/open?parts={parts}&seen={seen}{over}{compact}{phrase}")
    }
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
    /// Open the lock of the file that waits for its pass phrase.
    Unlock,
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
    Shut(Shut),
    Looked(Looked),
    /// What arrived, and what takes it back.
    Opened(String, Value),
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
            self.drawer = Some(Drawer::Carry(Box::new(Carry {
                mine: None,
                with: Parts::PLAIN,
                phrase: Default::default(),
                shut: None,
                looked: None,
                found: None,
                reads: None,
                said: None,
                is_news: false,
                made: None,
                busy: false,
            })));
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

    /// Shows the conversation in view anew if `undo` names it as changed, or
    /// leaves it if it was new and is `gone` again.
    fn show_again(&mut self, undo: &Value, gone: bool) {
        let Some(thread) = self.thread.clone() else {
            return;
        };
        let changes = undo["changes"].as_array().into_iter().flatten();
        let mut own = changes.filter(|change| change["of"] == thread.as_str());
        let Some(change) = own.next() else {
            return;
        };
        let drawer = self.drawer.take();
        self.put_away();
        self.drawer = drawer;
        if !gone || !change["before"].is_null() {
            self.listen(thread);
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
                carry.shut = None;
                return;
            }
            Wish::Show => {
                if let Some(file) = &carry.made
                    && let Err(error) = system::reveal(file)
                {
                    carry.said = Some(plainly(&error.to_string()));
                }
                return;
            }
            Wish::Make => {
                let parts = carry.with.named();
                let folder = self.downloads.clone();
                carry.made = None;
                let mut path = "/api/carry/file".to_owned();
                let mut asked = None;
                if carry.with.is_private() {
                    let [phrase, again] = std::mem::take(&mut carry.phrase);
                    if phrase != again {
                        carry.said = Some(TWO.to_owned());
                        return;
                    }
                    asked = Some(json!({ "parts": parts, "phrase": phrase.0 }));
                } else {
                    let _ = write!(path, "?parts={parts}");
                }
                self.line.run(failed, move |at, tell| {
                    let bytes = http::fetch(at, &path, asked.as_ref(), LARGEST)?;
                    tell(news(kept(&folder, &bytes)));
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
                carry.shut = None;
                carry.reads = None;
                self.line.run(failed, move |at, tell| {
                    tell(news(look_into(at, &file)?));
                    Ok(())
                });
            }
            Wish::Unlock => {
                let Some(shut) = &mut carry.shut else {
                    return;
                };
                let (name, bytes) = (shut.name.clone(), Arc::clone(&shut.bytes));
                let phrase = std::mem::take(&mut shut.phrase).0;
                self.line.run(failed, move |at, tell| {
                    let bytes = [phrase.as_bytes(), b"\n", &bytes].concat();
                    let told = http::hand(at, "/api/carry/look?phrase=first", &bytes)?;
                    let looked = looked(name, Arc::new(bytes), true, &told);
                    tell(news(News::Looked(looked)));
                    Ok(())
                });
            }
            Wish::Open => {
                let Some(looked) = carry.looked.clone().filter(|looked| looked.with.any()) else {
                    return;
                };
                let path = looked.opens();
                self.line.run(failed, move |at, tell| {
                    let done = http::hand(at, &path, &looked.bytes)?;
                    tell(news(News::Opened(arrived(&done), done["undo"].clone())));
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
        // A switch leaves the person where they are, among the skills.
        let switched = matches!(news, News::Switched(_));
        match &news {
            News::Opened(_, undo) => {
                chooses = sets(undo);
                self.came = Some(undo.clone());
                self.show_again(undo, false);
            }
            News::TakenBack(_) => {
                if let Some(undo) = self.came.take() {
                    chooses = sets(&undo);
                    self.show_again(&undo, true);
                }
            }
            News::Switched(_) => {}
            _ => looks = false,
        }
        let said = match &news {
            News::Made(file) => Some(format!("Made {}.", file.to_string_lossy())),
            News::Opened(arrived, _) => Some(arrived.clone()),
            News::TakenBack(left) if left.is_empty() => Some("Taken back.".to_owned()),
            News::TakenBack(left) => Some(format!(
                "Taken back, but for what changed since: {}.",
                left.join(", ")
            )),
            News::Switched(said) => Some(said.clone()),
            News::Failed(said) => Some(plainly(said)),
            News::Found(Err(error)) => Some(format!(
                "June cannot look into {}: {}",
                self.downloads.to_string_lossy(),
                plainly(&error.to_string())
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
                    News::Shut(shut) => carry.shut = Some(shut),
                    News::Looked(looked) => {
                        carry.shut = None;
                        carry.looked = Some(looked);
                    }
                    News::Opened(..) => carry.looked = None,
                    _ => {}
                }
                carry.busy = false;
                carry.is_news = said.is_some() && !switched;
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

/// What came of putting the file of `bytes` into `folder`.
fn kept(folder: &Path, bytes: &[u8]) -> News {
    match put(folder, bytes) {
        Ok(file) => News::Made(file),
        Err(error) => News::Failed(format!("{}: {error}", folder.to_string_lossy())),
    }
}

/// What June finds in `file`, or that it has a lock.
fn look_into(at: &Endpoint, file: &Path) -> Result<News, http::CallError> {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let bytes = match whole(file) {
        Ok(bytes) => bytes,
        Err(error) => return Ok(News::Failed(format!("{name}: {error}"))),
    };
    let told = http::hand(at, "/api/carry/look", &bytes)?;
    let (name, bytes) = (name.into_owned(), Arc::new(bytes));
    if told["locked"] != true {
        return Ok(News::Looked(looked(name, bytes, false, &told)));
    }
    let phrase = Phrase::default();
    Ok(News::Shut(Shut {
        name,
        bytes,
        phrase,
        is_new: true,
    }))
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
        settings: ["lastChoice", "transparency", "answers", "knowsPerson"]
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
        memories: private(&told["memories"]),
        conversations: private(&told["conversations"]),
    }
}

fn private(told: &Value) -> Private {
    Private {
        count: told["count"].as_u64().unwrap_or(0),
        left_out: names(&told["leftOut"]),
        why: told["why"].as_str().map(str::to_owned),
    }
}

/// What an opened file brought, in a sentence or two.
fn arrived(done: &Value) -> String {
    let count = |part: &str| done[part].as_u64().unwrap_or(0);
    let mut came = Vec::new();
    match count("memories") {
        0 => {}
        1 => came.push("1 file of memories".to_owned()),
        count => came.push(format!("{count} files of memories")),
    }
    match count("conversations") {
        0 => {}
        1 => came.push("1 conversation".to_owned()),
        count => came.push(format!("{count} conversations")),
    }
    let skills = names(&done["arrived"]).join(", ");
    match (came.is_empty(), skills.is_empty()) {
        (true, true) => "The settings are in.".to_owned(),
        (true, false) => format!("Arrived, switched off: {skills}."),
        (false, true) => format!("Arrived: {}.", came.join(" and ")),
        (false, false) => {
            format!(
                "Arrived: {}. Skills, switched off: {skills}.",
                came.join(" and ")
            )
        }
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
        "answers" => {
            let long = match value.as_str()? {
                "short" => "short",
                "long" => "long",
                _ => "of the usual length",
            };
            Some(format!("June's answers are {long}"))
        }
        "knowsPerson" => Some(match value.as_bool()? {
            true => "June gets to know you".to_owned(),
            false => "June does not get to know you".to_owned(),
        }),
        _ => None,
    }
}

fn looked(name: String, bytes: Arc<Vec<u8>>, is_locked: bool, told: &Value) -> Looked {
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
    let memories = &told["parts"]["memories"];
    let memories = memories.is_object().then(|| {
        let mut arrive = names(&memories["new"]);
        arrive.extend(names(&memories["differ"]));
        arrive
    });
    let talks = &told["parts"]["conversations"];
    let count = |kind: &str| talks[kind].as_array().map_or(0, Vec::len);
    let conversations = talks.is_object().then(|| Talks {
        new: count("new"),
        longer: count("longer"),
        parted: count("parted"),
        erased: count("erased"),
    });
    Looked {
        name,
        bytes,
        is_locked,
        seen: text(told, "seen"),
        new: words(settings("new")),
        differ: differ.collect(),
        skills: names(&told["arrive"]).into_iter().map(texts).collect(),
        same,
        with: Parts {
            memories: memories.is_some(),
            conversations: conversations.is_some(),
            ..Parts::ALL
        },
        memories,
        conversations,
        over: false,
        compact: false,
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
