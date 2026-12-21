//! Builders for small libraries in unit tests.

use std::collections::BTreeSet;

use june_agent::{ToolDef, ToolEffect};
use june_llm::ToolSpec;
use serde_json::{Value, json};

use super::compile::{CompileError, Host, Model, RunSpec, compile};
use super::library::{Library, LibraryError};

pub fn skill(name: &str) -> String {
    format!("---\nname: {name}\ndescription: Test node {name}.\n---\n\n# {name}\n")
}

pub const CORE: &str = r#"{"schema": 1, "kind": "core",
    "tools": {"allow": ["a", "b"]},
    "caveats": {"effects": ["read"], "data": ["notes"], "autonomy": "ask", "egress": ["local"]},
    "budget": {"turns": 4, "tokens": 1000, "usd_micros": 0, "wall_s": 60}}"#;

pub fn child(kind: &str, parents: &[&str], uses: &[&str]) -> String {
    let uses: Vec<String> = uses
        .iter()
        .map(|u| format!(r#"{{"node": "{u}"}}"#))
        .collect();
    format!(
        r#"{{"schema": 1, "kind": "{kind}", "parents": {parents:?}, "uses": [{}]}}"#,
        uses.join(",")
    )
}

pub struct Files(pub Vec<(String, String)>);

impl Files {
    pub fn new() -> Self {
        Files(Vec::new())
    }
    pub fn node(mut self, id: &str, manifest: &str) -> Self {
        self.0.push((format!("nodes/{id}/SKILL.md"), skill(id)));
        self.0
            .push((format!("nodes/{id}/node.json"), manifest.to_owned()));
        self
    }
    pub fn load(&self) -> Result<Library, Vec<LibraryError>> {
        let files: Vec<(&str, &str)> = self
            .0
            .iter()
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .collect();
        Library::load(&files)
    }
}

pub fn names(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

/// A tool whose named properties take any value.
pub fn tool(name: &str, effect: ToolEffect, properties: &[&str]) -> ToolDef {
    let properties: serde_json::Map<String, Value> = properties
        .iter()
        .map(|p| ((*p).to_owned(), json!({})))
        .collect();
    let spec = ToolSpec {
        name: name.into(),
        description: name.into(),
        parameters: json!({"type": "object", "properties": properties, "additionalProperties": false}),
    };
    ToolDef::new(spec, vec![effect]).unwrap()
}

/// A domain node under `core`, with `manifest` merged over it.
pub fn node(manifest: Value) -> String {
    let mut value = json!({"schema": 1, "kind": "domain", "parents": ["core"]});
    let object = value.as_object_mut().unwrap();
    object.extend(manifest.as_object().unwrap().clone());
    value.to_string()
}

/// [`CORE`] with `extra` merged over it.
pub fn core(extra: Value) -> String {
    let mut value: Value = serde_json::from_str(CORE).unwrap();
    let object = value.as_object_mut().unwrap();
    object.extend(extra.as_object().unwrap().clone());
    value.to_string()
}

/// A host with tools `a` and `b` (read) and `w` (write), all granted.
pub struct Fixture {
    pub registry: Vec<ToolDef>,
    pub granted: BTreeSet<String>,
    pub variables: BTreeSet<String>,
    pub checks: BTreeSet<String>,
}

impl Fixture {
    pub fn new() -> Self {
        Fixture {
            registry: vec![
                tool("a", ToolEffect::Read, &["from", "n", "q"]),
                tool("b", ToolEffect::Read, &["q"]),
                tool("w", ToolEffect::Write, &["text"]),
            ],
            granted: names(&["a", "b", "w"]),
            variables: names(&["today"]),
            checks: names(&["ok"]),
        }
    }

    pub fn compile(&self, files: &Files, target: &str) -> Result<RunSpec, Vec<CompileError>> {
        let library = files.load().unwrap();
        let host = Host {
            registry: &self.registry,
            granted: &self.granted,
            variables: &self.variables,
            checks: &self.checks,
            sources: &BTreeSet::new(),
        };
        let model = Model {
            name: "m",
            max_tokens: Some(512),
            disable_thinking: false,
            context: Some(30_000),
        };
        compile(&library, target, None, model, host)
    }
}
