//! What a task may send, checked before anything leaves.

use super::*;

/// A core for the rig's vault whose runs may send only to `egress` and
/// spend at most `usd_micros`.
fn core(rig: &Rig, egress: &str, usd_micros: u64) {
    let core = rig.root.0.join("vault/skills/core");
    std::fs::create_dir_all(&core).unwrap();
    std::fs::write(
        core.join("SKILL.md"),
        "---\nname: core\ndescription: The rules every run keeps.\n---\n\nKeep replies short.\n",
    )
    .unwrap();
    let node = json!({
        "schema": 1,
        "kind": "core",
        "tools": {"allow": []},
        "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": [egress]},
        "budget": {"turns": 4, "tokens": 100000, "usd_micros": usd_micros, "wall_s": 60},
    });
    std::fs::write(core.join("node.json"), node.to_string()).unwrap();
}

async fn receipts(rig: &Rig) -> usize {
    let (status, body) = rig.call("GET", "/api/receipts", None).await;
    assert_eq!(status, 200, "{body}");
    serde_json::from_str::<Vec<Value>>(&body).unwrap().len()
}

/// One route serves every request of a task, summaries included, so a
/// refusal at start keeps each of them from leaving.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_kept_on_this_device_sends_nothing_to_a_remote_route() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;
    core(&rig, "local", 1_000_000);
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 403, "{body}");
    assert!(
        body.contains("does not allow route `anthropic`, which leaves this device"),
        "{body}"
    );
    let label = json!({"route": "anthropic", "model": "claude-sonnet-5-6", "text": "hello"});
    let (status, body) = rig
        .call("POST", "/api/label", Some(&label.to_string()))
        .await;
    assert_eq!(status, 403, "{body}");
    assert!(faux.requests().is_empty());
    assert_eq!(receipts(&rig).await, 0);
    assert_eq!(rig.thread_turns(&thread).await.len(), 0);

    core(&rig, "remote", 1_000_000);
    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(faux.requests().len(), 1);
    assert_eq!(receipts(&rig).await, 1);
}

/// The listing gives Haiku 200,000 tokens in and 8,000 out, less than the
/// price table, and the listing wins; June counts three bytes a token, so a
/// prompt of more than 576,000 bytes cannot fit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_past_the_listed_window_sends_nothing() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;
    let (status, body) = rig
        .call("GET", "/api/providers/anthropic/models", None)
        .await;
    assert_eq!(status, 200, "{body}");
    let listed = faux.requests().len();
    let thread = rig.new_thread().await;

    let long =
        json!({"route": "anthropic", "model": "claude-haiku-5-5", "text": "x".repeat(576_003)});
    let path = format!("/api/threads/{thread}/turns");
    let (status, body) = rig.call("POST", &path, Some(&long.to_string())).await;
    assert_eq!(status, 200, "{body}");
    let error = frames(&body)
        .into_iter()
        .find(|frame| frame["type"] == "error")
        .expect("an error frame");
    assert_eq!(error["stage"], "context", "{body}");
    assert_eq!(faux.requests().len(), listed, "no request was sent");
    assert_eq!(receipts(&rig).await, listed, "one for each listing page");
    assert_eq!(
        rig.thread_turns(&thread).await.len(),
        1,
        "the person's turn is kept"
    );

    let short = rig.new_thread().await;
    let (status, body) = rig.turn(&short, "claude-haiku-5-5").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(faux.requests().len(), listed + 1);
}

/// A remote model without a known price cannot be held to the node's money
/// limit, so nothing is saved or sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_remote_model_without_a_price_sends_nothing() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;
    core(&rig, "remote", 1_000_000);
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-test").await;
    assert_eq!(status, 403, "{body}");
    assert!(body.contains("has no known price"), "{body}");
    let label = json!({"route": "anthropic", "model": "claude-test", "text": "hello"});
    let (status, body) = rig
        .call("POST", "/api/label", Some(&label.to_string()))
        .await;
    assert_eq!(status, 403, "{body}");
    assert!(faux.requests().is_empty());
    assert_eq!(receipts(&rig).await, 0);
    assert_eq!(rig.thread_turns(&thread).await.len(), 0);
}

/// A listed model is metered at its price, and any request to it costs at
/// least one micro-dollar, so under a zero money limit the task ends on
/// money before it sends anything.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_priced_model_is_held_to_the_money_limit() {
    let faux = Faux::start(Mode::Reply).await;
    let rig = Rig::new(&faux, None, true).await;
    core(&rig, "remote", 0);
    let thread = rig.new_thread().await;

    let (status, body) = rig.turn(&thread, "claude-sonnet-5-6").await;
    assert_eq!(status, 200, "{body}");
    assert!(faux.requests().is_empty());
    let journal = rig.root.0.join(format!("vault/journals/{thread}.jsonl"));
    let journal = std::fs::read_to_string(journal).unwrap();
    let end: Value = journal
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .rfind(|record| record["type"] == "end")
        .expect("the task ended");
    assert_eq!(
        end["outcome"],
        json!({"type": "open", "why": {"type": "budget", "limit": "money"}})
    );
}
