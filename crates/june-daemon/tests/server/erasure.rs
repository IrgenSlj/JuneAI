use super::*;

use june_core::{IdKind, format_id};

#[tokio::test]
async fn erasure_preview_lists_the_root_and_all_descendants() {
    let fixture = Fixture::new(false).await;
    let port = fixture.port();
    let opened = post(port, "/api/vault/open", r#"{"path":"~/June"}"#).await;
    assert_eq!(opened.status, 200);
    let root = fixture.home.join("June");
    let threads = root.join("threads");
    std::fs::create_dir_all(&threads).unwrap();
    let id = |seed| format_id(IdKind::Thread, 1_765_000_000_000, seed);
    let (parent, child, grandchild, sibling) = (id(1), id(2), id(3), id(4));
    let thread = |id: &str, parent: Option<&str>| {
        june_core::serialize_thread(&june_core::Thread {
            id: id.into(),
            title: "Synthetic conversation".into(),
            source: "june".into(),
            source_id: None,
            lane: None,
            started: None,
            updated: None,
            parent: parent.map(|id| format!("{id}#m1")),
            turns: Vec::new(),
        })
    };
    // These names differ from the generated names. Front matter owns the id.
    for (name, id, parent) in [
        ("z.md", &parent, None),
        ("y.md", &child, Some(parent.as_str())),
        ("a.md", &grandchild, Some(child.as_str())),
        ("c.md", &sibling, Some(parent.as_str())),
    ] {
        std::fs::write(threads.join(name), thread(id, parent)).unwrap();
    }
    let path = format!("/api/threads/{child}/erasure");
    assert_eq!(get_without_token(port, &path).await.status, 401);
    let preview = get(port, &path).await;
    assert_eq!(preview.status, 200);
    assert_eq!(preview.headers["cache-control"], "no-store");
    assert_eq!(
        json(&preview),
        serde_json::json!({ "conversations": [child, grandchild] })
    );
    let preview = get(port, &format!("/api/threads/{parent}/erasure")).await;
    assert_eq!(
        json(&preview),
        serde_json::json!({ "conversations": [parent, child, grandchild, sibling] })
    );

    let journal_only = id(5);
    let path = root.join("journals").join(format!("{journal_only}.jsonl"));
    drop(june_runtime::Disk::create(&path).unwrap());
    let preview = get(port, &format!("/api/threads/{journal_only}/erasure")).await;
    assert_eq!(
        json(&preview),
        serde_json::json!({ "conversations": [journal_only] })
    );
    assert_eq!(
        get(port, &format!("/api/threads/{}/erasure", id(6)))
            .await
            .status,
        404
    );

    // A damaged record may be a descendant. A partial preview is unsafe.
    std::fs::write(threads.join("damaged.md"), "incomplete thread").unwrap();
    let preview = get(port, &format!("/api/threads/{parent}/erasure")).await;
    assert_eq!(preview.status, 409);
    assert_eq!(std::fs::read_dir(&threads).unwrap().count(), 5);
    assert!(path.exists());
    std::fs::remove_file(threads.join("damaged.md")).unwrap();
    std::fs::write(threads.join("z.md"), thread(&parent, Some(&grandchild))).unwrap();
    let preview = get(port, &format!("/api/threads/{parent}/erasure")).await;
    assert_eq!(preview.status, 409);
    std::fs::write(threads.join("z.md"), thread(&child, None)).unwrap();
    let preview = get(port, &format!("/api/threads/{child}/erasure")).await;
    assert_eq!(preview.status, 409);
}
