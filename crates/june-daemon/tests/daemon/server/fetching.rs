//! A model fetched by the person's press: only one June offers, one at a
//! time, told as it goes, stopped, and named when it fails.

use std::time::Duration;

use june_daemon::catalog::Catalog;
use june_daemon::computer::Facts;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use super::provider::ProviderFixture;
use super::*;

const MODEL: &str = "gemma4:e4b";
const OTHER: &str = "qwen3:8b";

/// One request to fetch a model: what it asked, and the way to answer it. The
/// answer ends when the sender is gone.
struct Pull {
    asked: Value,
    news: UnboundedSender<String>,
}

/// A stand-in for Ollama that hands each fetch over to the test.
async fn ollama() -> (String, UnboundedReceiver<Pull>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (pulls, came) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let pulls = pulls.clone();
            tokio::spawn(async move {
                let mut line = [0; 14];
                socket.peek(&mut line).await.unwrap();
                assert_eq!(&line, b"POST /api/pull", "nothing else is asked");
                let asked = read_http_request(&mut socket).await;
                let (news, mut lines) = mpsc::unbounded_channel::<String>();
                pulls.send(Pull { asked, news }).unwrap();
                let head = "HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n";
                socket.write_all(head.as_bytes()).await.unwrap();
                while let Some(line) = lines.recv().await {
                    if socket.write_all(line.as_bytes()).await.is_err() {
                        break;
                    }
                }
            });
        }
    });
    (url, came)
}

async fn june() -> (ProviderFixture, UnboundedReceiver<Pull>) {
    let facts = Facts {
        memory: Some(32 << 30),
        ..Facts::default()
    };
    let (url, came) = ollama().await;
    let june = ProviderFixture::on(facts, chats_at(&url), Arc::new(Catalog::shipped())).await;
    june.open_vault().await;
    (june, came)
}

async fn press(june: &ProviderFixture, model: &str) -> (u16, Value) {
    let body = serde_json::json!({ "model": model }).to_string();
    let answer = post(june.port(), "/api/providers/ollama/fetch", &body).await;
    (answer.status, json(&answer))
}

async fn told(june: &ProviderFixture) -> Value {
    json(&get(june.port(), "/api/providers/ollama/fetch").await)
}

/// What June tells once `it` holds.
async fn once(june: &ProviderFixture, it: impl Fn(&Value) -> bool) -> Value {
    let look = async {
        loop {
            let now = told(june).await;
            if it(&now) {
                return now;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let found = tokio::time::timeout(Duration::from_secs(5), look).await;
    found.expect("June tells of it")
}

fn part(here: u64, size: u64) -> String {
    let news = serde_json::json!({ "digest": "a", "total": size, "completed": here });
    format!("{news}\n")
}

async fn receipts(june: &ProviderFixture) -> usize {
    let list = get(june.port(), "/api/receipts?limit=100").await;
    list.body.matches("model.fetch").count()
}

#[tokio::test]
async fn a_press_fetches_a_model_and_june_tells_how_far_it_is() {
    let (june, mut came) = june().await;
    assert_eq!(told(&june).await, Value::Null, "nothing by itself");
    let (status, begun) = press(&june, MODEL).await;
    assert_eq!((status, &begun["model"]), (200, &MODEL.into()));
    let size = begun["size"].as_u64().unwrap();
    assert!(
        size > 1_000_000_000,
        "the whole is known before Ollama tells"
    );

    let pull = came.recv().await.unwrap();
    assert_eq!(pull.asked, serde_json::json!({ "model": MODEL }));
    pull.news.send(part(1_000, 2_000)).unwrap();
    let now = once(&june, |now| now["here"] == 1_000).await;
    assert_eq!(now["size"], size);
    assert_eq!(
        (&now["there"], &now["failed"]),
        (&false.into(), &Value::Null)
    );

    // Pressed twice, it is one fetch; another has to wait.
    assert_eq!(press(&june, MODEL).await.0, 200);
    let (status, why) = press(&june, OTHER).await;
    assert_eq!(status, 409, "{why}");
    assert!(why.to_string().contains("still fetching gemma4:e4b"));
    assert!(came.try_recv().is_err());

    pull.news.send("{\"status\":\"success\"}\n".into()).unwrap();
    drop(pull);
    once(&june, |now| now["there"] == true).await;
    assert_eq!(receipts(&june).await, 1);
}

#[tokio::test]
async fn june_has_only_a_model_fetched_that_she_offers_here() {
    let (june, mut came) = june().await;
    for model in ["", "a-model", "gemma4:e4b/../x", "http://models.example/a"] {
        assert_eq!(press(&june, model).await.0, 404, "{model}");
    }
    let body = format!(r#"{{"model":"{MODEL}"}}"#);
    let elsewhere = post(june.port(), "/api/providers/anthropic/fetch", &body).await;
    assert_eq!(elsewhere.status, 404);
    assert_eq!(told(&june).await, Value::Null);
    assert!(came.try_recv().is_err());
    assert_eq!(receipts(&june).await, 0);
}

#[tokio::test]
async fn a_stop_ends_the_fetch_and_lets_the_line_to_ollama_go() {
    let (june, mut came) = june().await;
    press(&june, MODEL).await;
    let pull = came.recv().await.unwrap();
    let stopped = post(june.port(), "/api/providers/ollama/fetch/stop", "{}").await;
    assert_eq!((stopped.status, json(&stopped)), (200, Value::Null));
    // Ollama stops when nobody listens any more.
    let gone = async {
        while pull.news.send(part(1, 2)).is_ok() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let gone = tokio::time::timeout(Duration::from_secs(5), gone).await;
    gone.expect("June has hung up");
    assert_eq!(told(&june).await, Value::Null);
    assert_eq!(press(&june, OTHER).await.0, 200, "another can begin");
}

#[tokio::test]
async fn a_fetch_that_fails_says_why_and_can_be_tried_again() {
    let (june, mut came) = june().await;
    let ends = [
        (
            "{\"error\":\"no space left on device\"}\n",
            "the disk is full",
        ),
        (
            "{\"error\":\"no such host\"}\n",
            "no such host. Another try",
        ),
        (
            "{\"status\":\"pulling manifest\"}\n",
            "stopped before the end",
        ),
    ];
    for (line, words) in ends {
        assert_eq!(press(&june, MODEL).await.0, 200);
        let pull = came.recv().await.unwrap();
        pull.news.send(line.into()).unwrap();
        drop(pull);
        let now = once(&june, |now| !now["failed"].is_null()).await;
        assert!(now["failed"].as_str().unwrap().contains(words), "{now}");
        assert_eq!(now["there"], false);
    }
}
