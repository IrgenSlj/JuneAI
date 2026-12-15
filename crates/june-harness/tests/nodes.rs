//! The synthetic node library in `tests/fixtures/nodes/`.

use june_harness::node::Library;

macro_rules! node_files {
    ($($id:literal),*) => {
        [$(
            (concat!($id, "/SKILL.md"), include_str!(concat!("fixtures/nodes/", $id, "/SKILL.md"))),
            (concat!($id, "/node.json"), include_str!(concat!("fixtures/nodes/", $id, "/node.json"))),
        )*]
    };
}

const FILES: [(&str, &str); 12] = node_files!(
    "bills",
    "core",
    "days",
    "money",
    "morning-brief",
    "week-planning"
);

fn ids<'a>(nodes: impl IntoIterator<Item = &'a june_harness::node::Node>) -> Vec<&'a str> {
    nodes.into_iter().map(|n| n.id.as_str()).collect()
}

#[test]
fn fixture_library_loads_in_any_file_order() {
    let library = Library::load(&FILES).unwrap();
    assert_eq!(
        ids(library.nodes()),
        [
            "bills",
            "core",
            "days",
            "money",
            "morning-brief",
            "week-planning"
        ]
    );
    assert_eq!(
        ids(library.lineage("morning-brief").unwrap()),
        ["core", "days", "morning-brief"]
    );
    assert_eq!(
        ids(library.lineage("bills").unwrap()),
        ["core", "money", "bills"]
    );

    let mut files = FILES;
    files.reverse();
    for _ in 0..files.len() {
        files.rotate_left(5);
        assert_eq!(Library::load(&files).unwrap(), library);
    }
}
