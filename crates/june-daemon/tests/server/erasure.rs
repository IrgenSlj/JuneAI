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

#[tokio::test]
async fn pending_erasure_fences_replay_writers_and_salt_creation_after_restart() {
    use june_daemon::{console, owner::Conversation, receipts, vault};
    use june_harness::schedule::Schedule;

    let mut fixture = Fixture::new(false).await;
    let port = fixture.port();
    let opened = post(port, "/api/vault/open", r#"{"path":"~/June"}"#).await;
    assert_eq!(opened.status, 200);
    let root = fixture.home.join("June");
    let created = post(port, "/api/threads", r#"{"title":"Synthetic draft"}"#).await;
    assert_eq!(created.status, 201);
    let id = json(&created)["id"].as_str().unwrap().to_owned();
    drop(Conversation::open(&root, &id).unwrap());
    assert_eq!(
        console::last_conversation(&root).await.unwrap(),
        Some(id.clone())
    );

    let slot = Schedule::at(1_765_000_000_000, 1000, 0, None)
        .unwrap()
        .due("synthetic", 1_765_000_000_000, 0)
        .unwrap();
    let job = serde_json::json!({
        "version": 1,
        "jobs": { (&id): { "conversations": [&id, slot.conversation()], "complete": false } }
    });
    std::fs::write(root.join("erasures.json"), job.to_string()).unwrap();
    // This record might belong to the job, so the job stays pending.
    let blocker = root.join("threads/damaged.md");
    std::fs::write(&blocker, "incomplete thread").unwrap();
    fixture.restart(false).await;
    let port = fixture.port();

    assert_eq!(console::last_conversation(&root).await.unwrap(), None);
    assert!(console::last_seq(&root, &id).await.is_err());
    assert!(Conversation::open(&root, &id).is_err());
    assert!(Conversation::claim_slot(&root, &slot).unwrap().is_none());
    assert!(
        !root
            .join("journals")
            .join(format!("{}.jsonl", slot.conversation()))
            .exists()
    );
    assert!(vault::find_thread(&root, &id).await.is_none());
    let list = get(port, "/api/threads").await;
    assert_eq!(json(&list), serde_json::json!([]));
    let thread = format!("/api/threads/{id}");
    assert_eq!(get(port, &thread).await.status, 410);
    assert_eq!(get(port, &format!("{thread}/events")).await.status, 410);
    for action in ["turns", "tasks", "branch", "label"] {
        assert_eq!(
            post(port, &format!("{thread}/{action}"), "{}").await.status,
            410
        );
    }
    let draft = june_core::ReceiptDraft {
        kind: "model.send".into(),
        actor: "june".into(),
        targets: vec![id.clone()],
        payload: serde_json::json!("Synthetic input"),
        meta: None,
    };
    assert!(receipts::append(&root, draft).await.is_err());
    assert!(!root.join("salts").join(&id).exists());
    assert!(!root.join("journals").join(format!("{id}.jsonl")).exists());
    assert_eq!(vault::thread_files(&root), std::slice::from_ref(&blocker));

    // Once the record is repaired, the next open finishes the job.
    std::fs::remove_file(&blocker).unwrap();
    fixture.restart(false).await;
    let port = fixture.port();
    let state = std::fs::read(root.join("erasures.json")).unwrap();
    let state: Value = serde_json::from_slice(&state).unwrap();
    assert_eq!(state["jobs"][&id]["complete"], true);
    assert_eq!(get(port, &thread).await.status, 410);

    // Refuse to serve or continue content if the durable decision is unreadable.
    std::fs::write(root.join("erasures.json"), "{").unwrap();
    assert_eq!(get(port, "/api/threads").await.status, 500);
    assert_eq!(get(port, &thread).await.status, 500);
    assert!(console::last_conversation(&root).await.is_err());
    assert!(Conversation::open(&root, &id).is_err());
}

#[tokio::test]
async fn erasure_recovery_finishes_each_partial_cleanup_once() {
    use june_daemon::{owner::Conversation, receipts, vault};

    const V1: &str = include_str!("../../../../tests/fixtures/receipts/valid/2026-11.jsonl");
    for removed in 0..=3 {
        let mut fixture = Fixture::new(false).await;
        let port = fixture.port();
        assert_eq!(
            post(port, "/api/vault/open", r#"{"path":"~/June"}"#)
                .await
                .status,
            200
        );
        let root = fixture.home.join("June");
        let created = post(port, "/api/threads", r#"{"title":"Synthetic draft"}"#).await;
        let id = json(&created)["id"].as_str().unwrap().to_owned();
        let thread = vault::thread_files(&root).pop().unwrap();
        drop(Conversation::open(&root, &id).unwrap());
        std::fs::create_dir_all(root.join("receipts")).unwrap();
        let legacy = root.join("receipts/2000-01.jsonl");
        std::fs::write(&legacy, V1).unwrap();
        let draft = june_core::ReceiptDraft {
            kind: "send".into(),
            actor: "june".into(),
            targets: vec![id.clone()],
            payload: serde_json::json!("Synthetic input"),
            meta: None,
        };
        let original = receipts::append(&root, draft).await.unwrap();
        let salt = root.join("salts").join(&id);
        let journal = root.join("journals").join(format!("{id}.jsonl"));
        let scratch = root.join("threads/scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        let scratch = scratch.join(".june-00000000000000000000000000000001.tmp");
        let salt_temp = root.join("salts/.june-00000000000000000000000000000002.tmp");
        std::fs::write(&scratch, "Synthetic abandoned copy").unwrap();
        std::fs::write(&salt_temp, [5; 32]).unwrap();

        let job = serde_json::json!({
            "version": 1,
            "jobs": { (&id): { "conversations": [&id], "complete": false } }
        });
        let state = root.join("erasures.json");
        std::fs::write(&state, job.to_string()).unwrap();
        for path in [&salt, &journal, &thread].into_iter().take(removed) {
            std::fs::remove_file(path).unwrap();
        }
        fixture.restart(false).await;
        for path in [&salt, &journal, &thread, &scratch, &salt_temp] {
            assert!(!path.exists(), "cleanup stopped after boundary {removed}");
        }
        let chain = receipts::verify(&root).await.unwrap();
        assert!(chain.ok);
        assert_eq!(chain.count, original.seq + 1);
        assert_eq!(std::fs::read_to_string(&legacy).unwrap(), V1);
        let tail = receipts::list(&root, original.seq - 1, 2).await.unwrap();
        assert_eq!(tail[0]["hash"], original.hash);
        assert_eq!(tail[1]["kind"], "conversation.erase");
        assert_eq!(tail[1]["targets"], serde_json::json!([id]));
        assert!(tail[1].get("meta").is_none());
        assert_eq!(
            serde_json::from_slice::<Value>(&std::fs::read(&state).unwrap()).unwrap()["jobs"][&id]
                ["complete"],
            true
        );

        // A crash after the tombstone flush but before the completion update.
        std::fs::write(&state, job.to_string()).unwrap();
        fixture.restart(false).await;
        assert_eq!(
            receipts::list(&root, original.seq - 1, 3).await.unwrap(),
            tail
        );
        assert!(!salt.exists());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn confirmed_erasure_refuses_busy_or_stale_scope_then_closes_streams_and_removes_content() {
    use super::events::Stream;
    use super::tasks::{library, stalled_provider, start};
    use june_daemon::{receipts, vault};

    let fixture = ProviderFixture::new(stalled_provider().await).await;
    let port = fixture.open_vault().await;
    let root = fixture.vault.clone();
    library(&fixture);
    let id = fixture.new_thread().await;
    let thread = format!("/api/threads/{id}");
    let route = format!("{thread}/tasks");
    let erasure = format!("{thread}/erasure");
    let confirm = |ids: &[&String]| serde_json::json!({ "conversations": ids }).to_string();
    let state = root.join("erasures.json");

    assert_eq!(post(port, &route, &start("reply")).await.status, 202);
    let mut events = Stream::get(port, &format!("{thread}/events"), None).await;
    let shown = events.take(3).await;
    assert_eq!(
        json(&get(port, &erasure).await)["conversations"],
        serde_json::json!([id])
    );
    let busy = post(port, &erasure, &confirm(&[&id])).await;
    assert_eq!(busy.status, 409, "{}", busy.body);
    assert!(!state.exists());

    let interrupt = format!("{thread}/interrupt");
    let began = std::time::Instant::now();
    while post(port, &interrupt, "{}").await.status == 202 {
        assert!(began.elapsed() < Duration::from_secs(5), "the task ended");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let turn = json(&get(port, &thread).await)["turns"][0]["id"].clone();
    let branch = || async {
        let body = serde_json::json!({ "turn": turn }).to_string();
        post(port, &format!("{thread}/branch"), &body).await
    };
    let child = branch().await;
    assert_eq!(child.status, 201, "{}", child.body);
    let child = json(&child)["id"].as_str().unwrap().to_owned();
    // Refused as busy until the task lets go, then as stale.
    let stale = loop {
        let stale = post(port, &erasure, &confirm(&[&id])).await;
        if !stale.body.contains("still running") {
            break stale;
        }
        assert!(began.elapsed() < Duration::from_secs(5), "the task let go");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(stale.status, 409, "{}", stale.body);
    assert!(!state.exists());
    assert!(root.join("salts").join(&id).exists());
    assert_eq!(vault::thread_files(&root).len(), 2);

    // A branch either lands before the fence and makes the confirmation
    // stale, or comes after it and is refused.
    let before = receipts::verify(&root).await.unwrap().count;
    let earlier = receipts::list(&root, 0, 100).await.unwrap();
    let both = confirm(&[&id, &child]);
    let (erased, late) = tokio::join!(post(port, &erasure, &both), branch());
    let erased = if erased.status == 200 {
        assert_eq!(late.status, 410, "{}", late.body);
        erased
    } else {
        assert_eq!((erased.status, late.status), (409, 201), "{}", erased.body);
        let scope = json(&get(port, &erasure).await)["conversations"].clone();
        post(
            port,
            &erasure,
            &serde_json::json!({ "conversations": scope }).to_string(),
        )
        .await
    };
    assert_eq!(erased.status, 200, "{}", erased.body);
    let erased = json(&erased);
    assert_eq!(erased["complete"], true);
    let scope = erased["conversations"].as_array().unwrap();
    assert!(scope.len() >= 2 && scope.contains(&Value::from(id.clone())));

    assert!(events.ends().await, "the open stream ends");
    assert!(vault::thread_files(&root).is_empty());
    for conversation in scope {
        let conversation = conversation.as_str().unwrap();
        assert!(!root.join("salts").join(conversation).exists());
        assert!(
            !root
                .join("journals")
                .join(format!("{conversation}.jsonl"))
                .exists()
        );
    }
    let chain = receipts::verify(&root).await.unwrap();
    assert!(chain.ok);
    assert_eq!(chain.count, before + 1);
    let all = receipts::list(&root, 0, 100).await.unwrap();
    assert_eq!(all[..before as usize], earlier[..]);
    assert_eq!(all[before as usize]["kind"], "conversation.erase");
    assert_eq!(&all[before as usize]["targets"], &erased["conversations"]);
    let fence: Value = serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
    assert_eq!(fence["jobs"][&id]["complete"], true);

    assert_eq!(get(port, &thread).await.status, 410);
    assert_eq!(get(port, &erasure).await.status, 410);
    assert_eq!(post(port, &erasure, &confirm(&[&id])).await.status, 410);
    assert_eq!(branch().await.status, 410);
    let last = shown[2].seq.0.to_string();
    let replay = Stream::get(port, &format!("{thread}/events"), Some(&last)).await;
    assert_eq!(replay.status, 410);
}
