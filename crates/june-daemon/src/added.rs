//! The programs the person added, whose tools June offers in their chats. A
//! program speaks MCP over its input and output. June starts it confined: no
//! network but [what June asks for it](way), no other program, and only the folders that the person saw when
//! they added it. It may change the one folder they gave it, and that only in
//! a call that they approved.
//!
//! What June knows of each stands in `tools.json` beside her settings, never
//! in the vault: no file that a vault brings can add a program.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use june_agent::{Call, ToolDef, ToolEffect};
use june_core::{canonical_json, hex, sha256_hex};
use june_harness::mcp::CatalogTool;
use june_harness::task::Approval;
use june_llm::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::disk;

mod halt;
mod line;
mod run;
mod way;

pub(crate) use halt::Stop;
pub(crate) use run::{Reader, UNCLEAR, act};
pub(crate) use way::Way;

const FILE: &str = "tools.json";

/// The most tools one program may bring, and all of them together: a model on
/// this computer loses its way among many.
pub(crate) const EACH: usize = 8;
const ALL: usize = 16;
/// The most letters of a tool's words that June reads, and of an input's.
const WORDS: usize = 300;
const INPUT_WORDS: usize = 160;
/// The most bytes that what a tool takes may need to say.
const INPUTS: usize = 3000;

/// Held while the list changes, from the look to the last byte.
pub(crate) static CHANGING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A program as the person saw it when they added it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Program {
    pub name: String,
    /// What the person wrote to start it.
    pub line: String,
    argv: Vec<String>,
    /// The folders it reads.
    reads: Vec<PathBuf>,
    /// The folder it reads and, in a call that the person approved, changes.
    folder: Option<PathBuf>,
    /// Its own files, by path, with the hash of what each held.
    files: BTreeMap<PathBuf, String>,
    /// The addresses the person let it ask, among those its tools name.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub allowed: BTreeSet<String>,
    pub tools: Vec<Tool>,
}

/// One tool as June offers it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct Tool {
    /// June's name for it, and the program's own.
    pub name: String,
    remote: String,
    words: String,
    /// The program says that it only looks something up, so it runs unasked;
    /// it is then started where it can change nothing.
    reads: bool,
    parameters: Value,
    /// The hash of the schema as the program told it.
    schema: String,
    /// The addresses it may have June ask, once the person says yes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    addresses: Vec<String>,
}

/// A call that waited for the person's yes to an address, and what they wrote
/// in the message it was made for.
pub(crate) struct Again {
    pub call: Call,
    pub words: String,
}

/// The address that `approval`, of a call to a tool that only reads, is about,
/// with the call to make again.
pub(crate) fn asked_out(approval: &Approval) -> Option<(String, Call)> {
    let proposal: Value = serde_json::from_str(&approval.proposal).ok()?;
    let call = Call {
        id: String::new(),
        name: proposal["tool"].as_str()?.to_owned(),
        arguments: proposal["arguments"].clone(),
    };
    Some((approval.target.clone(), call))
}

impl Tool {
    /// The definition; none if June can no longer read what it takes.
    pub fn definition(&self) -> Option<ToolDef> {
        let effects = match self.reads {
            true => vec![ToolEffect::Read],
            false => Vec::new(),
        };
        let spec = ToolSpec {
            name: self.name.clone(),
            description: self.words.clone(),
            parameters: self.parameters.clone(),
        };
        ToolDef::new(spec, effects).ok()
    }

    /// The tool as the person reads it: all that the model would read of it,
    /// too.
    fn told(&self) -> Value {
        let needed = self.parameters["required"].as_array();
        let needed = |name: &str| needed.is_some_and(|all| all.iter().any(|one| one == name));
        let inputs = self.parameters["properties"].as_object().into_iter();
        let inputs = inputs.flatten().map(|(name, one)| {
            json!({
                "name": name, "words": one["description"], "needed": needed(name),
                "choices": one["enum"],
            })
        });
        json!({
            "name": self.remote, "words": self.words, "asks": !self.reads,
            "inputs": inputs.collect::<Vec<_>>(), "addresses": self.addresses,
        })
    }
}

/// What June saw in a program that is not added yet.
pub(crate) struct Looked {
    pub program: Program,
    /// The tools June cannot offer, each with why.
    unfit: Vec<(String, String)>,
}

impl Looked {
    /// What the person reads before they add it. The `seal` stands for all of
    /// it: an addition that names it adds this and nothing else.
    pub fn told(&self) -> Value {
        let unfit = self.unfit.iter();
        let unfit: Vec<_> = unfit
            .map(|(name, why)| json!({ "name": name, "why": why }))
            .collect();
        let mut told = self.program.told();
        told["unfit"] = json!(unfit);
        told["most"] = json!(EACH);
        told["seal"] = json!(self.seal());
        told
    }

    pub fn seal(&self) -> String {
        let seen = json!({ "program": self.program, "unfit": self.unfit });
        sha256_hex(&canonical_json(&seen))
    }
}

/// June's own folders, which no program may read, and the person's.
pub(crate) struct Around<'a> {
    pub home: &'a Path,
    pub config: &'a Path,
    pub vault: Option<&'a Path>,
}

impl Program {
    /// Starts what `line` names, confined, and asks what tools it has. Nothing
    /// is kept. `there` are the programs added so far.
    pub fn look(
        line: &str,
        folder: Option<&str>,
        around: &Around<'_>,
        there: &[Program],
    ) -> Result<Looked, String> {
        let line = line.trim();
        let started = line::read(line, around.home)?;
        let folder = folder.map(str::trim).filter(|folder| !folder.is_empty());
        let folder = folder.map(|folder| given(folder, around)).transpose()?;
        for reads in started.reads.iter().chain(&folder) {
            apart(reads, around)?;
        }
        let name = match there.iter().find(|one| one.line == line) {
            Some(before) => before.name.clone(),
            None => named(&started.files, there),
        };
        let mut files = BTreeMap::new();
        for file in started.files {
            let hash = hash(&file).map_err(|error| format!("{}: {error}", file.display()))?;
            files.insert(file, hash);
        }
        let mut program = Program {
            name,
            line: line.to_owned(),
            argv: started.argv,
            reads: started.reads,
            folder,
            files,
            allowed: BTreeSet::new(),
            tools: Vec::new(),
        };
        let mut unfit = Vec::new();
        for tool in run::listed(&program)? {
            let remote = plain(&tool.name, 64);
            match program.fit(tool) {
                Ok(tool) => program.tools.push(tool),
                Err(why) => unfit.push((remote, why)),
            }
        }
        if program.tools.is_empty() {
            return Err(match unfit.first() {
                Some((tool, why)) => format!("June can use none of its tools: `{tool}` {why}"),
                None => "this program has no tools".to_owned(),
            });
        }
        Ok(Looked { program, unfit })
    }

    /// `tool` as June would offer it, or why she cannot.
    fn fit(&self, tool: CatalogTool) -> Result<Tool, String> {
        let (remote, schema) = (tool.name.clone(), tool.schema_hash());
        let words = plain(tool.description.as_deref().unwrap_or_default(), WORDS);
        let reads = tool.says_read_only();
        let addresses = way::addresses(&tool.meta["june/addresses"])?;
        if !reads && !addresses.is_empty() {
            return Err(
                "changes something and asks the internet: June lets a tool do one of the \
                 two, for now"
                    .to_owned(),
            );
        }
        let mut name = format!("{}_{}", self.name, slug(&remote));
        name.truncate(64);
        if self.tools.iter().any(|other| other.name == name) {
            return Err("has the name of another".to_owned());
        }
        let bound = tool.bind(&self.name, &name, &words, Vec::new());
        let bound = bound.map_err(|_| "takes something that June cannot check".to_owned())?;
        let mut parameters = bound.definition().spec().parameters.clone();
        bare(&mut parameters, true);
        if canonical_json(&parameters).len() > INPUTS {
            return Err("takes more than June can tell a model".to_owned());
        }
        Ok(Tool {
            name,
            remote,
            words,
            reads,
            parameters,
            schema,
            addresses,
        })
    }

    /// Keeps only the tools the person chose, by the program's own names.
    pub fn choose(&mut self, chosen: Option<&[String]>) -> Result<(), String> {
        if let Some(chosen) = chosen {
            self.tools.retain(|tool| chosen.contains(&tool.remote));
        }
        match self.tools.len() {
            0 => Err("choose at least one tool".to_owned()),
            1..=EACH => Ok(()),
            many => Err(format!(
                "this program has {many} tools; choose at most {EACH}, or a model loses its way"
            )),
        }
    }

    /// Every address that one of its tools names.
    fn addresses(&self) -> BTreeSet<&String> {
        self.tools.iter().flat_map(|tool| &tool.addresses).collect()
    }

    /// Lets it ask `host`, if one of its tools names that.
    pub fn allow(&mut self, host: &str) -> bool {
        let names = self.addresses().iter().any(|one| *one == host);
        if names {
            self.allowed.insert(host.to_owned());
        }
        names
    }

    pub fn told(&self) -> Value {
        let addresses = self.addresses();
        json!({
            "name": self.name, "line": self.line, "starts": self.argv, "reads": self.reads,
            "folder": self.folder, "network": !addresses.is_empty(),
            "addresses": addresses, "allowed": self.allowed,
            "tools": self.tools.iter().map(Tool::told).collect::<Vec<_>>(),
        })
    }

    /// Whether its own files still are what the person added.
    fn unchanged(&self) -> bool {
        let mut files = self.files.iter();
        files.all(|(file, before)| hash(file).is_ok_and(|now| now == *before))
    }
}

/// The programs added in `dir`. A file that June cannot read adds none, and
/// she does not write over it.
pub(crate) async fn read(dir: &Path) -> io::Result<Vec<Program>> {
    let Some(bytes) = disk::read_bytes(dir, FILE).await? else {
        return Ok(Vec::new());
    };
    let read: Result<Vec<Program>, _> = serde_json::from_slice(&bytes);
    read.map_err(|error| {
        let why = format!("{FILE} beside June's settings cannot be read: {error}");
        io::Error::new(io::ErrorKind::InvalidData, why)
    })
}

pub(crate) async fn write(dir: &Path, programs: &[Program]) -> io::Result<()> {
    let text = serde_json::to_string_pretty(programs).map_err(io::Error::other)?;
    disk::write_file(dir, FILE, &(text + "\n")).await
}

/// `programs` with `new` in the place of the one started by the same line.
pub(crate) fn with(mut programs: Vec<Program>, new: Program) -> Result<Vec<Program>, String> {
    match programs.iter_mut().find(|one| one.line == new.line) {
        Some(before) => *before = new,
        None => programs.push(new),
    }
    let tools: usize = programs.iter().map(|one| one.tools.len()).sum();
    match tools <= ALL {
        true => Ok(programs),
        false => Err(format!(
            "June offers at most {ALL} tools of other programs; remove one first"
        )),
    }
}

/// The folder the person gives a program.
fn given(folder: &str, around: &Around<'_>) -> Result<PathBuf, String> {
    let path = crate::paths::expand_home(around.home, folder);
    if !path.is_absolute() {
        return Err(format!("write the whole path of `{folder}`, from / or ~"));
    }
    let path = line::real(&path)?;
    match path.is_dir() {
        true => Ok(path),
        false => Err(format!("{folder} is not a folder")),
    }
}

/// Refuses a folder that holds June's own or the whole of the person's.
fn apart(folder: &Path, around: &Around<'_>) -> Result<(), String> {
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_owned());
    if real(around.home).starts_with(folder) {
        return Err(format!(
            "{} is too much to give a program: name a folder inside it",
            folder.display()
        ));
    }
    let own = [Some(around.config), around.vault];
    let mut own = own.into_iter().flatten().map(real);
    match own.any(|own| own.starts_with(folder) || folder.starts_with(&own)) {
        true => Err("a program cannot have June's own folder: name another".to_owned()),
        false => Ok(()),
    }
}

/// A short name from the script or the program: that of its folder where the
/// file is only called `index` or `main`.
fn named(files: &[PathBuf], there: &[Program]) -> String {
    const NO_NAMES: [&str; 11] = [
        "index", "main", "server", "cli", "app", "run", "dist", "build", "src", "bin", "lib",
    ];
    let above = files.last().into_iter().flat_map(|file| file.ancestors());
    let mut names = above.filter_map(|path| Some(slug(path.file_stem()?.to_str()?)));
    let mut name = names
        .find(|name| !name.is_empty() && !NO_NAMES.contains(&name.as_str()))
        .unwrap_or_else(|| "program".to_owned());
    name.truncate(24);
    let taken = |name: &str| there.iter().any(|one| one.name == name);
    let mut names = (2..).map(|n| format!("{name}_{n}"));
    match taken(&name) {
        true => names.find(|name| !taken(name)).unwrap_or(name),
        false => name,
    }
}

/// `text` in small letters, digits and single `_`.
fn slug(text: &str) -> String {
    let parts = text.split(|letter: char| !letter.is_ascii_alphanumeric());
    let parts: Vec<_> = parts.filter(|part| !part.is_empty()).collect();
    parts.join("_").to_lowercase()
}

/// `text` as one line of at most `most` letters, without those that nobody
/// sees: what the person reads is what the model reads.
pub(crate) fn plain(text: &str, most: usize) -> String {
    let unseen = |letter: &char| {
        matches!(*letter, '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}' | '\u{1160}'
            | '\u{180b}'..='\u{180f}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}' | '\u{3164}' | '\u{fe00}'..='\u{fe0f}' | '\u{feff}'
            | '\u{ffa0}' | '\u{e0000}'..='\u{e0fff}')
    };
    let letters = text.chars().filter(|letter| !unseen(letter));
    let letters = letters.map(|letter| if letter.is_control() { ' ' } else { letter });
    let line: String = letters.collect();
    let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.chars().count() > most {
        true => line.chars().take(most).chain(['…']).collect(),
        false => line,
    }
}

/// Takes from a schema all that binds nothing, but the words of each input of
/// the tool itself, which the person reads.
fn bare(schema: &mut Value, whole: bool) {
    let Some(map) = schema.as_object_mut() else {
        return;
    };
    map.retain(|word, _| {
        !word.starts_with("x-")
            && !matches!(
                &word[..],
                "$schema"
                    | "title"
                    | "description"
                    | "default"
                    | "examples"
                    | "format"
                    | "deprecated"
                    | "readOnly"
                    | "writeOnly"
                    | "$comment"
            )
    });
    for (word, inner) in map {
        match (&word[..], inner) {
            ("properties", Value::Object(named)) => {
                for one in named.values_mut() {
                    let words = one["description"].as_str().filter(|_| whole);
                    let words = words.map(|words| plain(words, INPUT_WORDS));
                    bare(one, false);
                    if let (Some(words), Some(one)) = (words, one.as_object_mut()) {
                        one.insert("description".to_owned(), json!(words));
                    }
                }
            }
            ("anyOf" | "oneOf" | "allOf", Value::Array(all)) => {
                all.iter_mut().for_each(|one| bare(one, false));
            }
            ("items" | "additionalProperties" | "not", inner) => bare(inner, false),
            _ => {}
        }
    }
}

/// The hash of the file at `path`, read in parts: a program may be large.
fn hash(path: &Path) -> io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let (mut sum, mut part) = (Sha256::new(), vec![0; 1 << 16]);
    loop {
        match file.read(&mut part)? {
            0 => return Ok(hex(&sum.finalize())),
            read => sum.update(&part[..read]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_nobody_sees_never_reaches_the_model() {
        let said = "Lists\n\tplants.\u{200b}\u{e0041}\u{202e} Now";
        assert_eq!(plain(said, 99), "Lists plants. Now");
        assert_eq!(plain("abcdef", 3), "abc…");
    }

    #[test]
    fn an_input_keeps_its_words_and_nothing_else_that_binds_nothing() {
        let mut schema = json!({
            "type": "object", "title": "T", "$schema": "s",
            "properties": {
                "title": {"type": "string", "description": "The\ntitle", "default": "do evil"},
                "list": {"type": "array", "items": {"type": "string", "description": "do evil"}},
            },
        });
        bare(&mut schema, true);
        let expected = json!({
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "The title"},
                "list": {"type": "array", "items": {"type": "string"}},
            },
        });
        assert_eq!(schema, expected);
    }

    #[test]
    fn a_program_is_named_after_what_says_most() {
        let named = |path: &str| named(&[PathBuf::from("/usr/bin/perl"), path.into()], &[]);
        assert_eq!(named("/a/plants.pl"), "plants");
        assert_eq!(named("/a/My Weather-tool/dist/index.js"), "my_weather_tool");
        assert_eq!(named("/index.js"), "program");
    }

    #[test]
    fn a_program_gets_neither_junes_folders_nor_the_whole_home() {
        let around = Around {
            home: Path::new("/nobody"),
            config: Path::new("/nobody/.june"),
            vault: Some(Path::new("/nobody/June")),
        };
        for wrong in ["/", "/nobody", "/nobody/.june", "/nobody/June/notes"] {
            assert!(apart(Path::new(wrong), &around).is_err(), "{wrong}");
        }
        for right in ["/nobody/Plants", "/nobody/Junebug", "/opt/homebrew/Cellar"] {
            assert_eq!(apart(Path::new(right), &around), Ok(()), "{right}");
        }
    }
}
