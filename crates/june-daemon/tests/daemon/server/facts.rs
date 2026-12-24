//! What a message tells of the person: found after the answer, shown, and
//! kept or forgotten at their word. Only where June knows the date.

use std::path::Path;

use serde_json::json;

use super::catalog::{listening, receipts};
use super::own::says;
use super::provider::ProviderFixture;
use super::*;

const TELLS: &str = "My sister Eva is a vet | Their sister Eva is a vet. | family
I play chess | The person plays chess. | me
I can't eat shellfish | The person cannot eat shellfish. | me
I speak Dutch | The person speaks Dutch. | me";
const SAID: &str =
    "My sister Eva is a vet. I play chess. I can't eat shellfish. What do we both like?";

type Asked = tokio::task::JoinHandle<Vec<Value>>;

/// A June that has answered `message`, the news it shows then, and what it
/// asks in the talk, which has one more turn.
async fn told(message: &str) -> (ProviderFixture, String, Value, Asked) {
    let script = vec![says("Animals."), says("Nothing more.")];
    let (url, asked) = listening(script, TELLS, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let port = june.server.port;
    let vault = json!({ "path": june.vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &vault).await.status, 200);
    let made = post(port, "/api/threads", r#"{"title":"Hello"}"#).await;
    let thread = json(&made)["id"].as_str().unwrap().to_owned();
    say(port, &thread, message).await;
    let began = std::time::Instant::now();
    let news = loop {
        // Each request has a receipt, that for the facts too.
        let asked = receipts(port).await;
        let news = json(&get(port, "/api/news").await);
        if asked > 1 && news != json!([]) {
            break news;
        }
        let late = began.elapsed() > Duration::from_secs(10);
        assert!(!late, "June has not listened: {asked} receipts, {news}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    (june, thread, news, asked)
}

async fn say(port: u16, thread: &str, message: &str) {
    let path = format!("/api/threads/{thread}/turns");
    let body = json!({ "route": "ollama", "model": "m", "text": message }).to_string();
    assert_eq!(post(port, &path, &body).await.status, 200);
}

fn held(root: &Path, file: &str) -> String {
    std::fs::read_to_string(root.join("me").join(file)).unwrap_or_default()
}

async fn answer(port: u16, item: &Value, keep: bool) -> Value {
    let body = json!({ "heard": item["heard"], "line": item["line"], "keep": keep });
    json(&post(port, "/api/facts", &body.to_string()).await)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fact_is_shown_as_it_is_made_and_kept_or_forgotten_at_their_word() {
    let (june, thread, news, _) = told(SAID).await;
    let port = june.server.port;
    let [sister, chess] = &news.as_array().unwrap()[..] else {
        panic!("two facts: one is of the diet, one was never said: {news}");
    };
    assert_eq!(
        (&sister["heard"], &sister["waits"]),
        (&json!(thread), &json!(true))
    );
    assert_eq!(
        (&chess["fact"], &chess["waits"]),
        (&json!("The person plays chess."), &json!(false))
    );
    assert_eq!(held(&june.vault, "people.md"), "", "it waits for Keep");
    assert!(held(&june.vault, "interests.md").contains("“I play chess”"));

    assert_eq!(answer(port, sister, true).await, json!({ "done": true }));
    assert!(held(&june.vault, "people.md").contains("“My sister Eva is a vet”"));
    assert_eq!(answer(port, chess, false).await, json!({ "done": true }));
    assert!(!held(&june.vault, "interests.md").contains("chess"));
    assert_eq!(json(&get(port, "/api/news").await), json!([]));
    assert_eq!(answer(port, chess, true).await, json!({ "done": false }));
    let odd = post(
        port,
        "/api/facts",
        r#"{"heard":"../me","line":"x","keep":true}"#,
    )
    .await;
    assert_eq!(odd.status, 404, "{}", odd.body);
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_filed_fact_goes_with_the_next_message_until_the_person_switches_that_off() {
    for on in [true, false] {
        let (june, _, news, asked) = told(SAID).await;
        let port = june.server.port;
        if !on {
            let off = Some(r#"{"knowsPerson":false}"#);
            let off = super::http::call(port, "/api/settings", "PUT", Some(TOKEN), None, off).await;
            assert_eq!(json(&off)["knowsPerson"], false);
        }
        let made = post(port, "/api/threads", r#"{"title":"Later"}"#).await;
        let later = json(&made)["id"].as_str().unwrap().to_owned();
        say(port, &later, "I play chess. What shall I do on Sunday?").await;
        let asked = asked.await.unwrap();
        let system = |at: usize| {
            asked[at]["messages"][0]["content"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        assert!(!system(0).contains("chess"), "nothing was known then");
        assert_eq!(system(1).contains("- The person plays chess."), on);
        assert!(!system(1).contains("Eva"), "it waits for Keep");
        assert!(!system(1).contains("shellfish"), "it was never noted");
        assert_eq!(json(&get(port, "/api/news").await), news, "nothing new");
        june.server.close().await;
    }
}
