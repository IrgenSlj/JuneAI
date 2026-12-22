//! Turn streaming and task continuation share the same journal.
use super::*;
use june_daemon::{console, vault};
use serde_json::json;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_preflight_never_replays_the_unsent_draft() {
    let (url, _, upstream) = fake_provider_echo().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let id = fixture.new_thread().await;
    let receipts = fixture.vault.join("receipts");
    std::fs::write(&receipts, "block receipt creation").unwrap();
    let failed = fixture.turn(&id, "m", "unsent").await;
    assert_eq!(parse_sse_frames(&failed.body)[1]["stage"], "receipt");
    std::fs::remove_file(receipts).unwrap();

    let draft = json!({"route":"ollama","model":"m","text":"retry"});
    let preview = post(
        port,
        &format!("/api/threads/{id}/label"),
        &draft.to_string(),
    )
    .await;
    let retry = fixture.turn(&id, "m", "retry").await;
    let frames = parse_sse_frames(&retry.body);
    let sent = upstream.await.unwrap().body;
    assert!(!sent.to_string().contains("unsent"), "{sent}");
    assert_eq!(json(&preview), frames[0]["label"]);
    assert_eq!(frames[0]["label"]["totalChars"], 5);
    let saved = vault::find_thread(&fixture.vault, &id).await.unwrap();
    assert_eq!(saved.turns.len(), 2);
    assert_eq!(saved.turns[0].text, "retry");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_branch_uses_its_own_corrections_and_the_vault_chat_skill() {
    let reply = |text: &str| ScriptedTurn {
        chunks: vec![text.to_owned()],
        complete: true,
    };
    let (url, upstream) =
        fake_provider_scripted(vec![reply("One."), reply("Two."), reply("Three.")]).await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    console::seed(&fixture.vault).await.unwrap();
    std::fs::write(
        fixture.vault.join("skills/chat/SKILL.md"),
        "---\nname: chat\ndescription: Chat.\n---\n\nUse short sentences.\n",
    )
    .unwrap();
    let parent = fixture.new_thread().await;
    assert_eq!(fixture.turn(&parent, "m", "first").await.status, 200);
    let branch = post(
        port,
        &format!("/api/threads/{parent}/branch"),
        r#"{"turn":"m2"}"#,
    )
    .await;
    let id = json(&branch)["id"].as_str().unwrap().to_owned();
    assert_eq!(fixture.turn(&id, "m", "second").await.status, 200);
    let (path, _, mut thread) = vault::find_thread_file(&fixture.vault, &id).await.unwrap();
    thread.turns[2].text = "revised".into();
    std::fs::write(
        fixture.vault.join(path),
        june_core::serialize_thread(&thread),
    )
    .unwrap();
    let draft = json!({"route":"ollama","model":"m","text":"third"});
    let preview = post(
        port,
        &format!("/api/threads/{id}/label"),
        &draft.to_string(),
    )
    .await;
    let response = fixture.turn(&id, "m", "third").await;
    let frames = parse_sse_frames(&response.body);
    assert_eq!(frames[0]["label"], json(&preview));
    let requests = upstream.await.unwrap();
    let messages = requests[2]["messages"].as_array().unwrap();
    assert!(
        messages[0]["content"]
            .as_str()
            .unwrap()
            .contains("Use short sentences.\n\nWhat is true now:")
    );
    let text: Vec<_> = messages[1..]
        .iter()
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert_eq!(text, ["first", "One.", "revised", "Two.", "third"]);
    assert_eq!(
        vault::find_thread(&fixture.vault, &parent)
            .await
            .unwrap()
            .turns
            .len(),
        2
    );
    assert_eq!(
        vault::find_thread(&fixture.vault, &id)
            .await
            .unwrap()
            .turns
            .len(),
        6
    );
    let verified = json(&post(port, "/api/receipts/verify", "{}").await);
    assert_eq!(verified["count"], 3);
    assert_eq!(verified["ok"], true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preview_preserves_import_origin_when_a_system_turn_is_filtered_out() {
    let (url, _, upstream) = fake_provider_echo().await;
    let fixture = ProviderFixture::new(url).await;
    let port = fixture.open_vault().await;
    let id = fixture.new_thread().await;
    let (path, mut markdown, _) = vault::find_thread_file(&fixture.vault, &id).await.unwrap();
    markdown.push_str(
        r#"<!-- june:turn {"id":"m1","role":"system"} -->
## System

Do not send.

<!-- june:turn {"id":"m2","role":"user","meta":{"sourceId":"import"}} -->
## User

Earlier

"#,
    );
    std::fs::write(fixture.vault.join(path), markdown).unwrap();
    let draft = json!({"route":"ollama","model":"m","text":"next"});
    let preview = post(
        port,
        &format!("/api/threads/{id}/label"),
        &draft.to_string(),
    )
    .await;
    assert!(!fixture.vault.join("journals").exists());
    let response = fixture.turn(&id, "m", "next").await;
    let frames = parse_sse_frames(&response.body);
    assert_eq!(json(&preview), frames[0]["label"]);
    assert_eq!(
        frames[0]["label"]["parts"][0],
        json!({"kind":"imported","turns":1,"chars":7})
    );
    let messages = upstream.await.unwrap().body["messages"].clone();
    assert_eq!(messages[1]["content"], "Earlier");
    assert!(!messages.to_string().contains("Do not send."));
}
