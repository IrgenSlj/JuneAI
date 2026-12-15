//! Builders for small libraries in unit tests.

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
