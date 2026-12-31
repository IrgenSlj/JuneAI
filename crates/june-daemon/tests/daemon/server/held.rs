//! How much a model on this computer holds: asked before the first request,
//! told to the person, and said when it is too little.

use std::sync::Mutex;

use june_daemon::computer::Facts;

use super::provider::ProviderFixture;
use super::*;

/// The bytes of the model `big` on the disk.
const BIG: u64 = 40_000_000_000;

/// How the stand-in notes a request for a summary.
const SUMMARY: &str = "summary";

/// What the stand-in saw and holds.
#[derive(Default)]
pub(super) struct Seen {
    /// Each request but the listings; one that frees a model names it.
    asked: Vec<String>,
    loaded: Vec<Value>,
    /// The replies being written now, and the most there were at once.
    replies: usize,
    most: usize,
    /// Its owner is not signed in at Ollama's own computers.
    pub(super) signed_out: bool,
    /// Replies wait while this is set.
    held: bool,
    /// Summaries wait while this is set.
    held_sums: bool,
    /// The first message of the last request for a reply.
    pub(super) first: String,
    /// How much thinking the last reply was asked for.
    effort: Value,
}

pub(super) type Saw = Arc<Mutex<Seen>>;

/// A stand-in for Ollama that loads a model when asked and then holds
/// `window` tokens. Its lists and its replies take `slow`, as on a busy
/// computer.
pub(super) async fn ollama(window: u32, slow: Duration) -> (String, Saw) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let saw = Saw::default();
    let told = Arc::clone(&saw);
    tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.unwrap();
            tokio::spawn(answer(socket, window, slow, Arc::clone(&told)));
        }
    });
    (url, saw)
}

async fn answer(mut socket: tokio::net::TcpStream, window: u32, slow: Duration, saw: Saw) {
    let mut line = [0; 40];
    let read = socket.peek(&mut line).await.unwrap();
    let line = String::from_utf8_lossy(&line[..read]).into_owned();
    let path = line.split(' ').nth(1).unwrap_or_default().to_owned();
    let mut status = "200 OK";
    let (kind, body) = match &path[..] {
        "/v1/models" => {
            tokio::time::sleep(slow).await;
            let list = r#"{"data":[{"id":"a-model"},{"id":"big"},{"id":"far:cloud"},{"id":"nomic-embed-text:latest"}]}"#;
            ("application/json", list.into())
        }
        "/api/tags" => {
            let size = |name, size: u64| serde_json::json!({ "name": name, "size": size });
            let mut models = [
                size("a-model", 5_000_000_000),
                size("big", BIG),
                size("mine:latest", 384),
            ];
            models[2]["remote_host"] = "https://models.example:443".into();
            let list = serde_json::json!({ "models": models });
            ("application/json", list.to_string())
        }
        "/api/ps" => {
            saw.lock().unwrap().asked.push(path);
            tokio::time::sleep(slow).await;
            let list = serde_json::json!({ "models": saw.lock().unwrap().loaded });
            ("application/json", list.to_string())
        }
        "/api/generate" => {
            let body = read_http_request(&mut socket).await;
            let mut saw = saw.lock().unwrap();
            if body["keep_alive"] == 0 {
                saw.asked.push(format!("free {}", body["model"]));
                saw.loaded.retain(|held| held["name"] != body["model"]);
            } else {
                saw.asked.push(path);
                let held = serde_json::json!({ "name": body["model"], "context_length": window });
                saw.loaded.push(held);
            }
            ("application/json", r#"{"done":true}"#.into())
        }
        _ if saw.lock().unwrap().signed_out => {
            read_http_request(&mut socket).await;
            status = "401 Unauthorized";
            let page = "https://ollama.com/connect?key=their-key";
            let told = serde_json::json!({ "error": "unauthorized", "signin_url": page });
            ("application/json", told.to_string())
        }
        _ => {
            let body = read_http_request(&mut socket).await;
            let message = |at: usize| body["messages"][at]["content"].as_str().unwrap_or("");
            let sums = message(1).contains("Summarise the conversation above");
            if sums {
                saw.lock().unwrap().asked.push(SUMMARY.to_owned());
                while saw.lock().unwrap().held_sums {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            } else {
                let mut saw = saw.lock().unwrap();
                saw.first = message(1).to_owned();
                saw.effort = body["reasoning_effort"].clone();
                saw.asked.push(path);
                saw.replies += 1;
                saw.most = saw.most.max(saw.replies);
            }
            if !sums {
                tokio::time::sleep(slow).await;
                while saw.lock().unwrap().held {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                saw.lock().unwrap().replies -= 1;
            }
            let words = if sums {
                "Eva comes on 14 March."
            } else {
                "Hi."
            };
            let said =
                serde_json::json!({ "delta": { "content": words }, "finish_reason": "stop" });
            let said = serde_json::json!({ "choices": [said] });
            let body = format!("data: {said}\n\ndata: [DONE]\n\n");
            ("text/event-stream", body)
        }
    };
    let head = format!("Content-Type: {kind}\r\nConnection: close");
    let length = body.len();
    let answer = format!("HTTP/1.1 {status}\r\n{head}\r\nContent-Length: {length}\r\n\r\n{body}");
    let _ = socket.write_all(answer.as_bytes()).await;
    let _ = socket.shutdown().await;
    let _ = tokio::io::copy(&mut socket, &mut tokio::io::sink()).await;
}

/// June with that model, and a conversation.
pub(super) async fn june(window: u32, slow: Duration) -> (ProviderFixture, String, Saw) {
    june_on(Facts::default(), window, slow).await
}

/// The same on a computer that stays as `facts` say.
async fn june_on(facts: Facts, window: u32, slow: Duration) -> (ProviderFixture, String, Saw) {
    let (url, saw) = ollama(window, slow).await;
    let mut presets = chats_at(&url);
    presets[0].tells_window = true;
    let catalog = Arc::new(Catalog::shipped());
    let june = ProviderFixture::on(facts, presets, catalog).await;
    june.open_vault().await;
    let thread = june.new_thread().await;
    (june, thread, saw)
}

/// The same once the person said "Hello".
async fn hello(window: u32, slow: Duration) -> (ProviderFixture, String, Saw) {
    let (june, thread, saw) = june(window, slow).await;
    june.turn(&thread, "a-model", "Hello").await;
    (june, thread, saw)
}

pub(super) fn asked(saw: &Saw) -> Vec<String> {
    saw.lock().unwrap().asked.clone()
}

/// Holds the replies back, or lets them go.
pub(super) fn hold(saw: &Saw, held: bool) {
    saw.lock().unwrap().held = held;
}

/// Returns once a reply is being written.
pub(super) async fn replying(saw: &Saw) {
    while saw.lock().unwrap().replies == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn model(june: &ProviderFixture) -> Value {
    need_of(june, "a-model").await
}

async fn need_of(june: &ProviderFixture, model: &str) -> Value {
    let choice = serde_json::json!({ "route": "ollama", "model": model }).to_string();
    let needs = json(&post(june.port(), "/api/readiness", &choice).await);
    let needs = needs.as_array().unwrap();
    let found = needs.iter().find(|need| need["id"] == "model").unwrap();
    found.clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_that_holds_too_little_is_said_and_gets_no_request() {
    let (june, _, saw) = hello(2_048, Duration::ZERO).await;
    let loaded = ["/api/ps", "/api/generate", "/api/ps"];
    assert_eq!(asked(&saw), loaded, "no request was cut short");
    let need = model(&june).await;
    let wrong = need["wrong"].as_str().unwrap();
    assert!(wrong.contains("a-model holds 2048 tokens"), "{wrong}");
    assert_eq!(need["offer"], "model");
    // The person may have changed it, so the next look lets June try again.
    assert_eq!(model(&june).await["level"], "ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_is_loaded_once_and_asked_again_for_each_message() {
    let (june, thread, saw) = hello(32_768, Duration::ZERO).await;
    june.turn(&thread, "a-model", "And again").await;
    let first = [
        "/api/ps",
        "/api/generate",
        "/api/ps",
        "/v1/chat/completions",
    ];
    let second = ["/api/ps", "/v1/chat/completions"];
    assert_eq!(asked(&saw), [&first[..], &second].concat());
    assert_eq!(model(&june).await["level"], "ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_busy_ollama_is_waited_for_and_not_called_absent() {
    let (june, _, saw) = hello(2_048, Duration::from_secs(1)).await;
    let loaded = ["/api/ps", "/api/generate", "/api/ps"];
    assert_eq!(asked(&saw), loaded, "no request was cut short");
    let need = model(&june).await;
    let wrong = need["wrong"].as_str().unwrap();
    assert!(wrong.contains("a-model holds 2048 tokens"), "{wrong}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_frees_her_own_model_before_another_and_leaves_what_others_loaded() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    let theirs = serde_json::json!({ "name": "theirs", "context_length": 4_096 });
    saw.lock().unwrap().loaded.push(theirs);
    june.turn(&thread, "a-model", "Hello").await;
    june.turn(&thread, "b-model", "And you?").await;
    let freed = |asked: &String| asked.starts_with("free");
    let freed: Vec<_> = asked(&saw).into_iter().filter(freed).collect();
    assert_eq!(freed, [r#"free "a-model""#]);
    let loaded = saw.lock().unwrap().loaded.clone();
    let names: Vec<_> = loaded.iter().map(|held| &held["name"]).collect();
    assert_eq!(names, ["theirs", "b-model"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_task_at_a_time_works_on_this_computer() {
    let (june, thread, saw) = june(32_768, Duration::from_millis(300)).await;
    let other = june.new_thread().await;
    tokio::join!(
        june.turn(&thread, "a-model", "Hello"),
        june.turn(&other, "a-model", "Hello")
    );
    let chats = asked(&saw)
        .iter()
        .filter(|path| path.ends_with("completions"))
        .count();
    assert_eq!((chats, saw.lock().unwrap().most), (2, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_that_waits_its_turn_can_be_stopped() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    hold(&saw, true);
    let other = june.new_thread().await;
    let stop = async {
        replying(&saw).await;
        let path = format!("/api/threads/{other}/interrupt");
        while post(june.port(), &path, "{}").await.status == 409 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let second = async {
        replying(&saw).await;
        june.turn(&other, "a-model", "Hello").await;
        assert_eq!(saw.lock().unwrap().replies, 1, "the first goes on");
        hold(&saw, false);
    };
    tokio::join!(june.turn(&thread, "a-model", "Hello"), second, stop);
    let chats = asked(&saw);
    let chats = chats.iter().filter(|path| path.ends_with("completions"));
    assert_eq!(chats.count(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_that_does_not_fit_is_said_and_never_loaded() {
    let facts = Facts {
        memory: Some(32 << 30),
        ..Facts::default()
    };
    let (june, thread, saw) = june_on(facts, 32_768, Duration::ZERO).await;
    let refused = june.turn(&thread, "big", "Hello").await;
    assert_eq!(refused.status, 507, "{}", refused.body);
    assert_eq!(asked(&saw), [""; 0], "nothing was loaded or sent");
    let need = need_of(&june, "big").await;
    let wrong = need["wrong"].as_str().unwrap();
    assert!(
        wrong.contains("40 GB") && wrong.contains("32 GB"),
        "{wrong}"
    );
    assert!(refused.body.contains(wrong), "{}", refused.body);
    assert_eq!(need["offer"], "model");
    assert_eq!(model(&june).await["level"], "ready");
    let answered = june.turn(&thread, "a-model", "Hello").await;
    assert_eq!(answered.status, 200, "{}", answered.body);
    assert_eq!(asked(&saw).last().unwrap(), "/v1/chat/completions");
}

/// Ollama lists models that run on its own computers beside those that are
/// here, and June says of its route that nothing leaves this computer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_that_runs_elsewhere_is_not_offered_and_gets_no_word() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    let info = json(&get(june.port(), "/api/providers/ollama").await);
    let offered = info["models"].as_array().unwrap().iter();
    let offered: Vec<_> = offered.map(|model| &model["id"]).collect();
    assert_eq!(offered, ["a-model", "big"]);
    // One by its name; one that a person named, only by Ollama's own list.
    for model in ["far:cloud", "mine"] {
        let refused = june.turn(&thread, model, "My secret").await;
        assert_eq!(refused.status, 403, "{model}: {}", refused.body);
        let wrong = format!("{model} runs on Ollama's own computers");
        assert!(refused.body.contains(&wrong), "{}", refused.body);
        let need = need_of(&june, model).await;
        assert_eq!(need["level"], "stopped", "{model}");
        assert_eq!(need["offer"], "model", "{model}");
    }
    assert_eq!(asked(&saw), [""; 0], "nothing was loaded or sent");
    let answered = june.turn(&thread, "a-model", "Hello").await;
    assert_eq!(answered.status, 200, "{}", answered.body);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn short_of_memory_june_frees_her_model_after_the_answer() {
    let facts = Facts {
        pressure: Some(2),
        ..Facts::default()
    };
    let (june, thread, saw) = june_on(facts, 32_768, Duration::ZERO).await;
    let theirs = serde_json::json!({ "name": "theirs", "context_length": 4_096 });
    saw.lock().unwrap().loaded.push(theirs.clone());
    for _ in 0..2 {
        let answered = june.turn(&thread, "a-model", "Hello").await;
        assert_eq!(answered.status, 200, "{}", answered.body);
        // The answer does not wait for it.
        let freed = async {
            while saw.lock().unwrap().loaded != std::slice::from_ref(&theirs) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let freed = tokio::time::timeout(Duration::from_secs(5), freed).await;
        freed.expect("her model leaves the memory, and theirs stays");
        assert_eq!(asked(&saw).last().unwrap(), r#"free "a-model""#);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_list_of_providers_recommends_only_what_suits_the_computer() {
    for (memory, some) in [(2_u64 << 30, false), (32 << 30, true)] {
        let facts = Facts {
            memory: Some(memory),
            ..Facts::default()
        };
        let (june, _, _) = june_on(facts, 32_768, Duration::ZERO).await;
        let info = json(&get(june.port(), "/api/providers/ollama").await);
        let mut chat = super::console::console(&june);
        chat.choose().await.unwrap();
        assert_eq!(chat.model, "a-model", "the first, where June knows none");
        let suggested = info["suggested"].as_array().unwrap();
        assert_eq!(!suggested.is_empty(), some, "{info}");
        assert!(suggested.len() <= 3);
        assert!(info["best"].is_null(), "none of them is here");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_june_tested_answers_without_thinking_first() {
    let (june, thread, saw) = june(32_768, Duration::ZERO).await;
    for (model, effort) in [("gemma4:e4b", "none".into()), ("a-model", Value::Null)] {
        june.turn(&thread, model, "Hello").await;
        assert_eq!(saw.lock().unwrap().effort, effort, "{model}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_conversation_goes_on_and_says_what_it_leaves_out() {
    let (june, thread, saw) = june(8_192, Duration::ZERO).await;
    let long = "Tell me more of the sea. ".repeat(120);
    let mut left = Vec::new();
    for turn in 0..12 {
        let reply = june
            .turn(&thread, "a-model", &format!("{turn}: {long}"))
            .await;
        left.push(label(&reply.body)["shortened"].as_u64().unwrap());
    }
    let replies = asked(&saw);
    let replies = replies.iter().filter(|path| path.ends_with("completions"));
    assert_eq!(replies.count(), 12, "each message is answered");
    assert_eq!(left[0], 0, "the first fits");
    assert!(left.is_sorted(), "{left:?}");
    assert!(*left.last().unwrap() >= 6, "{left:?}");
}

/// The label at the head of an answer's stream.
pub(super) fn label(stream: &str) -> Value {
    let mut events = (stream.lines())
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok());
    let label = events.find(|event| event["type"] == "label");
    label.unwrap()["label"].clone()
}

async fn summed(saw: &Saw, count: usize) {
    let sums = || asked(saw).iter().filter(|path| *path == SUMMARY).count();
    let wait = async {
        while sums() < count {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let waited = tokio::time::timeout(Duration::from_secs(5), wait).await;
    waited.expect("June sums up the conversation");
}

/// A conversation that is about to grow past what the model reads, whose
/// summary is asked for.
async fn grown(held_sums: bool) -> (ProviderFixture, String, Saw) {
    let (june, thread, saw) = june(8_192, Duration::ZERO).await;
    saw.lock().unwrap().held_sums = held_sums;
    let long = "Tell me more of the sea. ".repeat(120);
    while !asked(&saw).iter().any(|path| path == SUMMARY) {
        let reply = june.turn(&thread, "a-model", &long).await;
        assert_eq!(label(&reply.body)["shortened"], 0, "asked for in time");
        // It is asked for only once the answer is out.
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    (june, thread, saw)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_goes_by_a_summary_of_what_no_longer_fits_and_says_so() {
    let (june, thread, saw) = grown(false).await;
    let file = june.vault.join("summaries").join(&thread);
    let long = "Tell me more of the sea. ".repeat(120);
    let mut reply = june.turn(&thread, "a-model", &long).await;
    while label(&reply.body)["shortened"] == 0 {
        reply = june.turn(&thread, "a-model", &long).await;
    }
    let told = label(&reply.body);
    assert_eq!(told["summed"], true, "{told}");
    let reads = told["reads"].to_string();
    assert!(
        reads.contains("my short summary of the oldest part"),
        "{reads}"
    );
    let first = saw.lock().unwrap().first.clone();
    assert!(
        first.contains("in short:\nEva comes on 14 March.\n"),
        "{first}"
    );
    assert!(file.exists());

    let erasure = format!("/api/threads/{thread}/erasure");
    let whole = serde_json::json!({ "conversations": [thread] }).to_string();
    let erased = wait_until("the task let go", Duration::from_secs(5), || async {
        let erased = post(june.port(), &erasure, &whole).await;
        (erased.status == 200).then_some(erased)
    });
    erased.await;
    assert!(!file.exists(), "it goes with the conversation");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_does_not_wait_for_a_summary() {
    let (june, thread, saw) = grown(true).await;
    let answered = june.turn(&thread, "a-model", "And now?");
    let answered = tokio::time::timeout(Duration::from_secs(5), answered).await;
    let answered = answered.expect("the summary gives way");
    assert!(answered.body.contains("Hi."), "{}", answered.body);
    // What was cut short is asked for again after that answer.
    summed(&saw, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_quits_while_a_model_loads() {
    let (june, thread, saw) = june(32_768, Duration::from_secs(2)).await;
    let loads = async {
        while asked(&saw).is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = june.turn(&thread, "a-model", "Hello") => panic!("the model loads slowly"),
        () = loads => {}
    }
    let quits = tokio::time::timeout(Duration::from_secs(5), june.server.close());
    quits.await.expect("June waits for a task that is gone");
}
