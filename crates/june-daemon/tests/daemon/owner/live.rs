//! The morning brief on a local model, ignored by default.

use super::*;

/// Run with `cargo test -p june-daemon --test daemon owner:: -- --ignored --nocapture`.
#[test]
#[ignore = "needs a local Ollama with the model pulled"]
fn the_morning_brief_runs_on_a_local_model() {
    let name = std::env::var("JUNE_LIVE_MODEL").unwrap_or_else(|_| "qwen3:8b".to_owned());
    let disable_thinking = std::env::var_os("JUNE_LIVE_NO_THINKING").is_some();
    let vault = TempDir::new();
    let root = vault.0.clone();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let provider = ollama();
    let http = HttpClient::new().with_timeouts(Duration::from_secs(10), Duration::from_secs(120));
    let mut gate = ReceiptLog::new(
        &root,
        runtime.handle().clone(),
        &conversation_id(),
        &provider,
    );
    let mut local = ProviderModel::new(runtime.handle().clone(), http, provider);
    let mut sent = 0;
    let began = Instant::now();
    let mut model = |request: &Request, until: Option<Instant>| -> Message {
        sent += 1;
        let asked = Instant::now();
        let reply = local.complete(request, until, None);
        let seconds = asked.elapsed().as_secs_f32();
        println!(
            "request {sent}: {seconds:.1} s, stop {:?}, usage {:?}, failure {:?}",
            reply.stop, reply.usage, reply.failure
        );
        reply
    };
    let mut conversation = Conversation::open(&root, &conversation_id()).unwrap();
    let stopped = run(
        &mut conversation,
        brief(&name, disable_thinking),
        &mut model,
        &mut gate,
    );
    let seconds = began.elapsed().as_secs_f32();
    drop(conversation);

    let records = records(&root);
    let answer = records.iter().rev().find_map(|record| match record {
        Record::Run(Entry::Assistant { parts, .. }) => Some(
            parts
                .iter()
                .filter_map(|part| match part {
                    Part::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>(),
        ),
        _ => None,
    });
    let verified = runtime.block_on(receipts::verify(&root)).unwrap();
    println!("model {name}, {seconds:.1} s, {stopped:?}");
    println!("answer: {}", answer.unwrap_or_default().trim());
    for record in &records {
        if let Record::Checked { check, passed } = record {
            println!("check {check}: {passed}");
        }
    }
    println!("receipts: {} verified {}", verified.count, verified.ok);
    assert!(matches!(stopped, Stopped::Done(_)));
    assert!(verified.ok);
    assert_eq!(verified.count, sent as u64);
    assert!(sent >= 1);
}
