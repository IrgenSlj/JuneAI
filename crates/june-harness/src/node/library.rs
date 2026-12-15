//! The set of nodes June can see, loaded from file text the host supplies.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use june_core::{canonical_json, sha256_hex};
use serde_json::{Value, json};

use super::frontmatter::{self, FrontMatter, NodeError};
use super::spec::{self, NodeKind, NodeSpec, SpecError};

const SKILL: &str = "SKILL.md";
const MANIFEST: &str = "node.json";

/// One node: a directory holding `SKILL.md` and `node.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The front-matter name, which is also the directory name.
    pub id: String,
    /// Digest of both files; any edit changes it.
    pub revision: String,
    pub front: FrontMatter,
    /// `SKILL.md` after the front matter.
    pub body: String,
    pub spec: NodeSpec,
}

/// Every loaded node by ID, checked as a graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Library {
    nodes: BTreeMap<String, Node>,
}

/// Why a library was refused. `load` reports every error it finds.
#[derive(Clone, Debug, PartialEq)]
pub enum LibraryError {
    DuplicateFile { path: String },
    MissingFile { dir: String, file: &'static str },
    FrontMatter { path: String, error: NodeError },
    Manifest { path: String, error: SpecError },
    NameMismatch { dir: String, name: String },
    DuplicateNode { id: String },
    MissingNode { node: String, missing: String },
    Cycle { path: Vec<String> },
    CoreCount { found: usize },
    CoreHasParents { node: String },
    NoParent { node: String },
    CoreUnbounded { node: String, field: &'static str },
}

impl fmt::Display for LibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateFile { path } => write!(f, "`{path}` is given twice"),
            Self::MissingFile { dir, file } => write!(f, "`{dir}` has no {file}"),
            Self::FrontMatter { path, error } => write!(f, "{path}: {error}"),
            Self::Manifest { path, error } => write!(f, "{path}: {error}"),
            Self::NameMismatch { dir, name } => {
                write!(
                    f,
                    "`{dir}` holds a node named `{name}`; the names must match"
                )
            }
            Self::DuplicateNode { id } => write!(f, "two nodes are named `{id}`"),
            Self::MissingNode { node, missing } => {
                write!(f, "node `{node}` refers to missing node `{missing}`")
            }
            Self::Cycle { path } => write!(f, "nodes form a cycle: {}", path.join(" -> ")),
            Self::CoreCount { found } => write!(f, "expected one core node, found {found}"),
            Self::CoreHasParents { node } => {
                write!(f, "core node `{node}` cannot have parents")
            }
            Self::NoParent { node } => write!(f, "node `{node}` needs a parent"),
            Self::CoreUnbounded { node, field } => {
                write!(
                    f,
                    "core node `{node}` must set `{field}`, which bounds every node"
                )
            }
        }
    }
}

impl std::error::Error for LibraryError {}

impl Library {
    /// Loads `(path, text)` pairs. Only files named `SKILL.md` or `node.json`
    /// count; their parent directory is the node. File order never matters.
    pub fn load(files: &[(&str, &str)]) -> Result<Library, Vec<LibraryError>> {
        let mut paths = BTreeSet::new();
        let mut twice = BTreeSet::new();
        let mut dirs: BTreeMap<&str, (Option<&str>, Option<&str>)> = BTreeMap::new();
        for &(path, text) in files {
            if !paths.insert(path) {
                twice.insert(path);
            }
            let (dir, file) = path.rsplit_once('/').unwrap_or(("", path));
            let entry = dirs.entry(dir).or_default();
            match file {
                SKILL => entry.0 = Some(text),
                MANIFEST => entry.1 = Some(text),
                _ => {}
            }
        }

        let mut errors: Vec<LibraryError> = twice
            .into_iter()
            .map(|path| LibraryError::DuplicateFile {
                path: path.to_owned(),
            })
            .collect();
        let mut nodes = BTreeMap::new();
        for (dir, files) in dirs {
            match node(dir, files) {
                Ok(node) => {
                    if nodes.contains_key(&node.id) {
                        errors.push(LibraryError::DuplicateNode { id: node.id });
                    } else {
                        nodes.insert(node.id.clone(), node);
                    }
                }
                Err(mut found) => errors.append(&mut found),
            }
        }
        let library = Library { nodes };
        library.check(&mut errors);
        if errors.is_empty() {
            Ok(library)
        } else {
            Err(errors)
        }
    }

    pub fn get(&self, id: &str) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// Nodes in ID order.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// The target and all its ancestors through `parents`: every node after
    /// its parents, independent nodes in ID order, the target last.
    pub fn lineage(&self, target: &str) -> Option<Vec<&Node>> {
        let mut members = BTreeSet::new();
        let mut stack = vec![target];
        while let Some(id) = stack.pop() {
            let node = self.nodes.get(id)?;
            if members.insert(id) {
                stack.extend(node.spec.parents.iter().map(String::as_str));
            }
        }
        // Topological order taking the smallest ready ID each time.
        let mut waiting: BTreeMap<&str, usize> = BTreeMap::new();
        let mut children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for &id in &members {
            let parents = &self.nodes[id].spec.parents;
            waiting.insert(id, parents.len());
            for parent in parents {
                children.entry(parent).or_default().push(id);
            }
        }
        let mut ready: BTreeSet<&str> = waiting
            .iter()
            .filter(|(_, n)| **n == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut order = Vec::with_capacity(members.len());
        while let Some(id) = ready.pop_first() {
            order.push(&self.nodes[id]);
            for child in children.get(id).into_iter().flatten() {
                let left = waiting.get_mut(child)?;
                *left -= 1;
                if *left == 0 {
                    ready.insert(child);
                }
            }
        }
        // A cycle leaves members unplaced; `load` refuses those libraries.
        (order.len() == members.len()).then_some(order)
    }

    fn check(&self, errors: &mut Vec<LibraryError>) {
        let cores: Vec<&Node> = self
            .nodes
            .values()
            .filter(|n| n.spec.kind == NodeKind::Core)
            .collect();
        if cores.len() != 1 {
            errors.push(LibraryError::CoreCount { found: cores.len() });
        }
        for core in cores {
            core_bounds(core, errors);
        }
        for node in self.nodes.values() {
            let is_core = node.spec.kind == NodeKind::Core;
            if is_core && !node.spec.parents.is_empty() {
                errors.push(LibraryError::CoreHasParents {
                    node: node.id.clone(),
                });
            }
            if !is_core && node.spec.parents.is_empty() {
                errors.push(LibraryError::NoParent {
                    node: node.id.clone(),
                });
            }
            for missing in edges(node).filter(|id| !self.nodes.contains_key(*id)) {
                errors.push(LibraryError::MissingNode {
                    node: node.id.clone(),
                    missing: missing.to_owned(),
                });
            }
        }
        if let Some(path) = self.cycle() {
            errors.push(LibraryError::Cycle { path });
        }
    }

    /// The first cycle through `parents` and `uses`, searched depth first
    /// in ID order. Iterative, so a long chain cannot exhaust the stack.
    fn cycle(&self) -> Option<Vec<String>> {
        let mut done = BTreeSet::new();
        for start in self.nodes.keys() {
            // The current path; each frame holds the index of its next edge.
            let mut path: Vec<(&str, usize)> = vec![(start, 0)];
            let mut on_path = BTreeSet::from([start.as_str()]);
            while let Some(frame) = path.last_mut() {
                let (id, edge) = *frame;
                frame.1 += 1;
                let Some(next) = edges(&self.nodes[id]).nth(edge) else {
                    done.insert(id);
                    on_path.remove(id);
                    path.pop();
                    continue;
                };
                if on_path.contains(next) {
                    let at = path.iter().position(|(p, _)| *p == next)?;
                    let mut cycle: Vec<String> =
                        path[at..].iter().map(|(p, _)| (*p).to_owned()).collect();
                    cycle.push(next.to_owned());
                    return Some(cycle);
                }
                if !done.contains(next) && self.nodes.contains_key(next) {
                    on_path.insert(next);
                    path.push((next, 0));
                }
            }
        }
        None
    }
}

fn edges(node: &Node) -> impl Iterator<Item = &str> {
    let parents = node.spec.parents.iter().map(String::as_str);
    parents.chain(node.spec.uses.iter().map(|u| u.node.as_str()))
}

fn core_bounds(core: &Node, errors: &mut Vec<LibraryError>) {
    let spec = &core.spec;
    let caveats = spec.caveats.clone().unwrap_or_default();
    let budget = spec.budget.unwrap_or_default();
    let allow = spec.tools.as_ref().and_then(|t| t.allow.as_ref());
    let unset = [
        ("tools.allow", allow.is_none()),
        ("caveats.effects", caveats.effects.is_none()),
        ("caveats.data", caveats.data.is_none()),
        ("caveats.autonomy", caveats.autonomy.is_none()),
        ("caveats.egress", caveats.egress.is_none()),
        ("budget.turns", budget.turns.is_none()),
        ("budget.tokens", budget.tokens.is_none()),
        ("budget.usd_micros", budget.usd_micros.is_none()),
        ("budget.wall_s", budget.wall_s.is_none()),
    ];
    for (field, missing) in unset {
        if missing {
            errors.push(LibraryError::CoreUnbounded {
                node: core.id.clone(),
                field,
            });
        }
    }
}

fn node(dir: &str, files: (Option<&str>, Option<&str>)) -> Result<Node, Vec<LibraryError>> {
    let missing = |file| {
        vec![LibraryError::MissingFile {
            dir: dir.to_owned(),
            file,
        }]
    };
    let skill = files.0.ok_or_else(|| missing(SKILL))?;
    let manifest = files.1.ok_or_else(|| missing(MANIFEST))?;
    let path = |file: &str| {
        if dir.is_empty() {
            file.to_owned()
        } else {
            format!("{dir}/{file}")
        }
    };

    let mut errors = Vec::new();
    let front = frontmatter::parse(skill).map_err(|error| LibraryError::FrontMatter {
        path: path(SKILL),
        error,
    });
    // The revision hashes the same JSON value the spec is read from.
    let value = serde_json::from_str::<Value>(manifest)
        .map_err(|e| SpecError::Json(e.to_string()))
        .and_then(|value| Ok((spec::from_value(value.clone())?, value)))
        .map_err(|error| LibraryError::Manifest {
            path: path(MANIFEST),
            error,
        });
    let (front, body, spec, manifest) = match (front, value) {
        (Ok((front, body)), Ok((spec, manifest))) => (front, body, spec, manifest),
        (front, value) => {
            errors.extend(front.err());
            errors.extend(value.err());
            return Err(errors);
        }
    };
    let name = dir.rsplit('/').next().unwrap_or(dir);
    if front.name != name {
        return Err(vec![LibraryError::NameMismatch {
            dir: dir.to_owned(),
            name: front.name,
        }]);
    }
    let revision = sha256_hex(&canonical_json(&json!({
        "version": 1,
        "skill": skill,
        "node": manifest,
    })));
    Ok(Node {
        id: front.name.clone(),
        revision,
        front,
        body: body.to_owned(),
        spec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(name: &str) -> String {
        format!("---\nname: {name}\ndescription: Test node {name}.\n---\n\n# {name}\n")
    }

    const CORE: &str = r#"{"schema": 1, "kind": "core",
        "tools": {"allow": ["a", "b"]},
        "caveats": {"effects": ["read"], "data": ["notes"], "autonomy": "ask", "egress": ["local"]},
        "budget": {"turns": 4, "tokens": 1000, "usd_micros": 0, "wall_s": 60}}"#;

    fn child(kind: &str, parents: &[&str], uses: &[&str]) -> String {
        let uses: Vec<String> = uses
            .iter()
            .map(|u| format!(r#"{{"node": "{u}"}}"#))
            .collect();
        format!(
            r#"{{"schema": 1, "kind": "{kind}", "parents": {parents:?}, "uses": [{}]}}"#,
            uses.join(",")
        )
    }

    struct Files(Vec<(String, String)>);

    impl Files {
        fn new() -> Self {
            Files(Vec::new())
        }
        fn node(mut self, id: &str, manifest: &str) -> Self {
            self.0.push((format!("nodes/{id}/SKILL.md"), skill(id)));
            self.0
                .push((format!("nodes/{id}/node.json"), manifest.to_owned()));
            self
        }
        fn load(&self) -> Result<Library, Vec<LibraryError>> {
            let files: Vec<(&str, &str)> = self
                .0
                .iter()
                .map(|(p, t)| (p.as_str(), t.as_str()))
                .collect();
            Library::load(&files)
        }
    }

    #[test]
    fn lineage_puts_parents_first_and_ties_in_id_order() {
        let files = Files::new()
            .node("core", CORE)
            .node("zeta", &child("domain", &["core"], &[]))
            .node("alpha", &child("domain", &["core"], &[]))
            .node("task", &child("task", &["zeta", "alpha"], &[]))
            .node("extra", &child("skill", &["core"], &["task"]));
        let library = files.load().unwrap();
        let ids: Vec<&str> = library
            .lineage("task")
            .unwrap()
            .iter()
            .map(|n| n.id.as_str())
            .collect();
        assert_eq!(ids, ["core", "alpha", "zeta", "task"]);
        // `uses` refers to a node; it does not make it an ancestor.
        assert_eq!(library.lineage("extra").unwrap().len(), 2);
        assert!(library.lineage("absent").is_none());

        let mut reversed = Files(files.0.clone());
        reversed.0.reverse();
        assert_eq!(reversed.load().unwrap(), library);
    }

    #[test]
    fn revision_changes_with_either_file_but_not_json_layout() {
        let one = Files::new().node("core", CORE).load().unwrap();
        let compact: Value = serde_json::from_str(CORE).unwrap();
        let two = Files::new()
            .node("core", &compact.to_string())
            .load()
            .unwrap();
        assert_eq!(
            one.get("core").unwrap().revision,
            two.get("core").unwrap().revision
        );

        let mut edited = Files::new().node("core", CORE);
        edited.0[0].1.push_str("One more line.\n");
        let three = edited.load().unwrap();
        assert_ne!(
            one.get("core").unwrap().revision,
            three.get("core").unwrap().revision
        );
    }

    #[test]
    fn reports_every_graph_error() {
        let errors = Files::new()
            .node("core", CORE)
            .node("a", &child("domain", &["b"], &[]))
            .node("b", &child("domain", &["a"], &[]))
            .node("c", &child("task", &[], &["ghost"]))
            .load()
            .unwrap_err();
        assert_eq!(
            errors,
            vec![
                LibraryError::NoParent { node: "c".into() },
                LibraryError::MissingNode {
                    node: "c".into(),
                    missing: "ghost".into()
                },
                LibraryError::Cycle {
                    path: vec!["a".into(), "b".into(), "a".into()]
                },
            ]
        );
    }

    #[test]
    fn uses_edges_count_for_cycles() {
        let errors = Files::new()
            .node("core", CORE)
            .node("a", &child("procedure", &["core"], &["b"]))
            .node("b", &child("procedure", &["core"], &["a"]))
            .load()
            .unwrap_err();
        assert_eq!(
            errors,
            vec![LibraryError::Cycle {
                path: vec!["a".into(), "b".into(), "a".into()]
            }]
        );
    }

    #[test]
    fn needs_one_bounded_core() {
        assert_eq!(
            Files::new()
                .node("a", &child("domain", &["core"], &[]))
                .load(),
            Err(vec![
                LibraryError::CoreCount { found: 0 },
                LibraryError::MissingNode {
                    node: "a".into(),
                    missing: "core".into()
                },
            ])
        );
        let errors = Files::new()
            .node(
                "core",
                r#"{"schema": 1, "kind": "core", "parents": ["core"], "budget": {"turns": 1}}"#,
            )
            .load()
            .unwrap_err();
        let unbounded = |field| LibraryError::CoreUnbounded {
            node: "core".into(),
            field,
        };
        assert!(errors.contains(&LibraryError::CoreHasParents {
            node: "core".into()
        }));
        assert!(errors.contains(&unbounded("caveats.autonomy")));
        assert!(!errors.contains(&unbounded("budget.turns")));

        let errors = Files::new()
            .node("core", CORE)
            .node("other", CORE)
            .load()
            .unwrap_err();
        assert_eq!(errors, vec![LibraryError::CoreCount { found: 2 }]);
    }

    #[test]
    fn a_long_chain_loads_without_recursion() {
        let mut files = Files::new().node("core", CORE);
        let mut parent = "core".to_owned();
        for i in 0..20_000 {
            let id = format!("n{i}");
            files = files.node(&id, &child("skill", &[&parent], &[]));
            parent = id;
        }
        let library = files.load().unwrap();
        assert_eq!(library.lineage(&parent).unwrap().len(), 20_001);
    }

    #[test]
    fn a_path_given_twice_is_refused() {
        let mut files = Files::new().node("core", CORE);
        files.0.push(files.0[0].clone());
        assert_eq!(
            files.load(),
            Err(vec![LibraryError::DuplicateFile {
                path: "nodes/core/SKILL.md".into()
            }])
        );
    }

    #[test]
    fn refuses_missing_files_mismatched_names_and_duplicates() {
        let mut files = Files::new().node("core", CORE);
        files
            .0
            .push(("nodes/lonely/SKILL.md".into(), skill("lonely")));
        files
            .0
            .push(("nodes/named/SKILL.md".into(), skill("other")));
        files.0.push(("nodes/named/node.json".into(), CORE.into()));
        files.0.push(("copy/core/SKILL.md".into(), skill("core")));
        files.0.push(("copy/core/node.json".into(), CORE.into()));
        files
            .0
            .push(("nodes/core/notes.txt".into(), "ignored".into()));
        let errors = files.load().unwrap_err();
        assert_eq!(
            errors,
            vec![
                LibraryError::DuplicateNode { id: "core".into() },
                LibraryError::MissingFile {
                    dir: "nodes/lonely".into(),
                    file: MANIFEST
                },
                LibraryError::NameMismatch {
                    dir: "nodes/named".into(),
                    name: "other".into()
                },
            ]
        );
    }

    #[test]
    fn reports_both_files_of_a_broken_node() {
        let mut files = Files::new().node("core", CORE);
        files
            .0
            .push(("nodes/bad/SKILL.md".into(), "no fence".into()));
        files.0.push(("nodes/bad/node.json".into(), "{".into()));
        let errors = files.load().unwrap_err();
        assert!(matches!(
            &errors[..],
            [
                LibraryError::FrontMatter { path, error: NodeError::NoFrontMatter },
                LibraryError::Manifest { error: SpecError::Json(_), .. },
            ] if path == "nodes/bad/SKILL.md"
        ));
    }
}
