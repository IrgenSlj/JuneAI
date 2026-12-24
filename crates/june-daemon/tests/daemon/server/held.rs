//! How much a model on this computer holds: asked before the first request,
//! told to the person, and said when it is too little.

use std::sync::Mutex;

use super::provider::ProviderFixture;
use super::*;

/// A stand-in for Ollama that loads `a-model` when asked and then holds
/// `window` tokens; it notes each request, a chat with its system words. Its
/// lists take `slow`, as on a busy computer.
async fn ollama(window: u32, slow: Duration) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let asked: Arc<Mutex<Vec<String>>> = Arc::default();
    let noted = Arc::clone(&asked);
    tokio::spawn(async move {
        let mut loaded = Vec::new();
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut line = [0; 40];
            let read = socket.peek(&mut line).await.unwrap();
            let line = String::from_utf8_lossy(&line[..read]).into_owned();
            let path = line.split(' ').nth(1).unwrap_or_default().to_owned();
            if path != "/v1/models" {
                noted.lock().unwrap().push(path.clone());
            }
            if path == "/v1/models" || path == "/api/ps" {
                tokio::time::sleep(slow).await;
            }
            let (kind, body) = match &path[..] {
                "/v1/models" => (
                    "application/json",
                    r#"{"data":[{"id":"a-model"}]}"#.to_owned(),
                ),
                "/api/ps" => (
                    "application/json",
                    serde_json::json!({ "models": loaded }).to_string(),
                ),
                "/api/generate" => {
                    let model = read_http_request(&mut socket).await["model"].clone();
                    loaded = vec![serde_json::json!({ "name": model, "context_length": window })];
                    ("application/json", r#"{"done":true}"#.to_owned())
                }
                _ => {
                    read_http_request(&mut socket).await;
                    let said =
                        r#"{"choices":[{"delta":{"content":"Hi."},"finish_reason":"stop"}]}"#;
                    (
                        "text/event-stream",
                        format!("data: {said}\n\ndata: [DONE]\n\n"),
                    )
                }
            };
            let head = format!("Content-Type: {kind}\r\nConnection: close");
            let length = body.len();
            let answer =
                format!("HTTP/1.1 200 OK\r\n{head}\r\nContent-Length: {length}\r\n\r\n{body}");
            let _ = socket.write_all(answer.as_bytes()).await;
            let _ = socket.shutdown().await;
            let _ = tokio::io::copy(&mut socket, &mut tokio::io::sink()).await;
        }
    });
    (url, asked)
}

/// June with that model, and a conversation in which the person said "Hello".
async fn hello(window: u32, slow: Duration) -> (ProviderFixture, String, Arc<Mutex<Vec<String>>>) {
    let (url, asked) = ollama(window, slow).await;
    let mut presets = chats_at(&url);
    presets[0].tells_window = true;
    let june = ProviderFixture::with_presets(presets, Arc::new(Catalog::shipped())).await;
    june.open_vault().await;
    let thread = june.new_thread().await;
    june.turn(&thread, "a-model", "Hello").await;
    (june, thread, asked)
}

async fn model(june: &ProviderFixture) -> Value {
    let choice = r#"{"route":"ollama","model":"a-model"}"#;
    let needs = json(&post(june.port(), "/api/readiness", choice).await);
    let needs = needs.as_array().unwrap();
    let found = needs.iter().find(|need| need["id"] == "model").unwrap();
    found.clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_that_holds_too_little_is_said_and_gets_no_request() {
    let (june, _, asked) = hello(2_048, Duration::ZERO).await;
    let loaded = ["/api/ps", "/api/generate", "/api/ps"];
    assert_eq!(*asked.lock().unwrap(), loaded, "no request was cut short");
    let need = model(&june).await;
    let wrong = need["wrong"].as_str().unwrap();
    assert!(wrong.contains("a-model holds 2048 tokens"), "{wrong}");
    assert_eq!(need["offer"], "model");
    // The person may have changed it, so the next look lets June try again.
    assert_eq!(model(&june).await["level"], "ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_is_loaded_once_and_asked_again_for_each_message() {
    let (june, thread, asked) = hello(32_768, Duration::ZERO).await;
    june.turn(&thread, "a-model", "And again").await;
    let first = [
        "/api/ps",
        "/api/generate",
        "/api/ps",
        "/v1/chat/completions",
    ];
    let second = ["/api/ps", "/v1/chat/completions"];
    assert_eq!(*asked.lock().unwrap(), [&first[..], &second].concat());
    assert_eq!(model(&june).await["level"], "ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_busy_ollama_is_waited_for_and_not_called_absent() {
    let (june, _, asked) = hello(2_048, Duration::from_secs(1)).await;
    let loaded = ["/api/ps", "/api/generate", "/api/ps"];
    assert_eq!(*asked.lock().unwrap(), loaded, "no request was cut short");
    let need = model(&june).await;
    let wrong = need["wrong"].as_str().unwrap();
    assert!(wrong.contains("a-model holds 2048 tokens"), "{wrong}");
}
