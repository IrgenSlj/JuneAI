//! What a message tells of the person: found after the answer, shown, and
//! kept or forgotten at their word. Only where June knows the date.

use std::path::Path;

use serde_json::json;
use tokio::sync::watch;

use super::catalog::{listening, receipts};
use super::own::{calls, says};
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

    let empty = json!({ "heard": thread, "line": sister["line"], "keep": true, "fact": " " });
    let empty = post(port, "/api/facts", &empty.to_string()).await;
    assert_eq!(empty.status, 400, "{}", empty.body);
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

/// What a tool saved the person has in the answer: June asks nothing more of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_looks_for_no_facts_in_what_she_has_just_saved() {
    let note = json!({ "title": "Eva", "text": "My sister Eva is a vet." });
    let script = vec![
        calls("save_note", note),
        says("Saved."),
        says("Nice."),
        says("Nothing more."),
    ];
    let (url, _asked) = listening(script, TELLS, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let port = june.server.port;
    let vault = json!({ "path": june.vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &vault).await.status, 200);
    let made = post(port, "/api/threads", r#"{"title":"Hello"}"#).await;
    let thread = json(&made)["id"].as_str().unwrap().to_owned();
    say(
        port,
        &thread,
        "My sister Eva is a vet, keep that in a note.",
    )
    .await;
    say(port, &thread, "I play chess.").await;
    let began = std::time::Instant::now();
    while !held(&june.vault, "interests.md").contains("chess") {
        assert!(began.elapsed() < Duration::from_secs(10), "no fact");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Two for the note, one for the second answer, two for its fact.
    assert_eq!(receipts(port).await, 5);
    june.server.close().await;
}

/// A model that answers "Hi." and begins to list what a message told: it
/// stops there for want of room or, unless it `ends`, says no more. The value
/// is how many of those lists have begun, and how many June hung up on.
async fn unfinished(ends: bool) -> (String, watch::Receiver<(usize, usize)>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (seen, saw) = watch::channel((0, 0));
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = super::provider::read_http_request(&mut socket).await;
            let system = request["messages"][0]["content"].as_str().unwrap_or("");
            let lists = system.starts_with("You read one message and list");
            let (said, why) = match lists {
                true => (
                    "I play chess | The person plays chess. | me\nI sp",
                    "length",
                ),
                false if system.starts_with("Which kind of fact") => ("light", "stop"),
                false => ("Hi.", "stop"),
            };
            let said = json!({"choices": [{"delta": {"content": said}}]});
            let end = json!({"choices": [{"delta": {}, "finish_reason": why}]});
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close";
            let begun = format!("{head}\r\n\r\ndata: {said}\n\n");
            socket.write_all(begun.as_bytes()).await.unwrap();
            if lists {
                seen.send_modify(|seen| seen.0 += 1);
            }
            if lists && !ends {
                while socket.read(&mut [0; 64]).await.is_ok_and(|read| read > 0) {}
                seen.send_modify(|seen| seen.1 += 1);
                continue;
            }
            let end = format!("data: {end}\n\ndata: [DONE]\n\n");
            socket.write_all(end.as_bytes()).await.unwrap();
        }
    });
    (url, saw)
}

/// June with that model, once it has answered what tells of the person.
async fn heard(url: String) -> (ProviderFixture, String) {
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    june.open_vault().await;
    let thread = june.new_thread().await;
    let answer = june
        .turn(&thread, "m", "I play chess and speak Dutch.")
        .await;
    assert_eq!(answer.status, 200, "{}", answer.body);
    (june, thread)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_list_of_facts_that_was_cut_off_is_not_used() {
    let (url, saw) = unfinished(true).await;
    let (june, thread) = heard(url).await;
    // It takes its turn once June has listened to the message before.
    june.turn(&thread, "m", "And what else?").await;
    assert!(saw.borrow().0 > 0, "June asked what the message told");
    assert_eq!(json(&get(june.port(), "/api/news").await), json!([]));
    assert_eq!(held(&june.vault, "interests.md"), "");
}

/// A list may take seconds. Once June has closed, another June may hold the
/// vault, so nothing of this one writes there any more.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_listens_no_more_once_she_has_closed() {
    let (url, mut saw) = unfinished(false).await;
    let (june, _) = heard(url).await;
    saw.wait_for(|(begun, _)| *begun > 0).await.unwrap();
    let limit = Duration::from_secs(10);
    let closed = tokio::time::timeout(limit, june.server.close()).await;
    closed.expect("closing does not wait for the list");
    let ended = tokio::time::timeout(Duration::from_secs(2), saw.wait_for(|(_, gone)| *gone > 0));
    assert!(ended.await.is_ok(), "the request goes on");
}

/// June closed while the model still listed what "I play chess and speak
/// Dutch." told, with the file that keeps the message.
async fn cut_off() -> (ProviderFixture, String, std::path::PathBuf) {
    let (url, mut saw) = unfinished(false).await;
    let (june, thread) = heard(url).await;
    saw.wait_for(|(begun, _)| *begun > 0).await.unwrap();
    // Nothing answers there, so this June cannot listen to it either.
    let june = june.restarted("http://127.0.0.1:9/v1", Arc::new(Catalog::shipped()));
    let june = june.await;
    let file = june.vault.join("unheard").join(&thread);
    assert!(file.exists(), "it waits until a model answers");
    (june, thread, file)
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let began = std::time::Instant::now();
    while !holds() {
        assert!(began.elapsed() < Duration::from_secs(10), "{what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_hears_at_her_next_start_what_her_closing_cut_off() {
    let (june, thread, file) = cut_off().await;
    let (url, _asked) = listening(vec![says("Not asked.")], TELLS, || {}).await;
    let june = june.restarted(&url, Arc::new(Catalog::shipped())).await;
    let interests = || held(&june.vault, "interests.md");
    until("no fact", || interests().contains("“I play chess”")).await;
    until("it is still kept", || !file.exists()).await;
    let news = json(&get(june.port(), "/api/news").await);
    assert_eq!(news[0]["heard"], json!(thread), "it is shown: {news}");
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_june_has_not_heard_goes_with_its_conversation_or_the_switch() {
    let (june, thread, file) = cut_off().await;
    let erasure = format!("/api/threads/{thread}/erasure");
    let whole = json!({ "conversations": [thread] }).to_string();
    let erased = post(june.port(), &erasure, &whole).await;
    assert_eq!(erased.status, 200, "{}", erased.body);
    assert!(!file.exists());

    let (june, _, file) = cut_off().await;
    know(june.port(), false).await;
    let (url, saw) = unfinished(false).await;
    let _june = june.restarted(&url, Arc::new(Catalog::shipped())).await;
    until("it is still kept", || !file.exists()).await;
    assert_eq!(saw.borrow().0, 0, "June asked what the message told");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_message_does_not_wait_for_what_june_had_not_heard() {
    let (june, _, file) = cut_off().await;
    let (url, mut saw) = unfinished(false).await;
    let june = june.restarted(&url, Arc::new(Catalog::shipped())).await;
    saw.wait_for(|(begun, _)| *begun > 0).await.unwrap();
    let thread = june.new_thread().await;
    let answered = june.turn(&thread, "m", "What is a fork?");
    let answered = tokio::time::timeout(Duration::from_secs(5), answered).await;
    let answered = answered.expect("June gives way");
    assert!(answered.body.contains("Hi."), "{}", answered.body);
    assert!(file.exists(), "it is not lost");
    // June goes on with it once the answer is out.
    saw.wait_for(|(begun, _)| *begun > 1).await.unwrap();
    june.server.close().await;
}

/// What June asks in the news of `port`: its hello, or a question.
async fn asked(port: u16) -> Option<Value> {
    let news = json(&get(port, "/api/news").await);
    let asks = |item: &&Value| item["hello"] == true || item["question"].is_string();
    news.as_array().unwrap().iter().find(asks).cloned()
}

async fn know(port: u16, on: bool) {
    let body = json!({ "knowsPerson": on }).to_string();
    let put = super::http::call(port, "/api/settings", "PUT", Some(TOKEN), None, Some(&body));
    assert_eq!(put.await.status, 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_vault_gets_one_hello_which_the_switch_hides_and_an_answer_ends() {
    let (url, _asked) = listening(vec![], "NONE", || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let port = june.server.port;
    let vault = june.vault.parent().unwrap().join("a-new-one");
    let open = json!({ "path": vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &open).await.status, 200);
    assert_eq!(asked(port).await.unwrap()["hello"], true);
    know(port, false).await;
    assert_eq!(asked(port).await, None);
    know(port, true).await;
    assert!(asked(port).await.is_some(), "it is the same one still");
    let done = json(&post(port, "/api/asked/done", "{}").await);
    assert_eq!(done, json!({ "done": true }));
    for path in [&june.vault, &vault] {
        let open = json!({ "path": path }).to_string();
        assert_eq!(post(port, "/api/vault/open", &open).await.status, 200);
    }
    assert_eq!(asked(port).await, None, "never a second");
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_asks_about_what_they_just_said_and_no_more_once_they_go_on() {
    let script = vec![says("Nice."), says("Go on.")];
    let (url, _asked) = listening(script, TELLS, || {}).await;
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let port = june.server.port;
    // Not a new one: a hello would be the day's question.
    std::fs::create_dir_all(june.vault.join("me")).unwrap();
    std::fs::write(june.vault.join("me/about.md"), "# About you\n").unwrap();
    let open = json!({ "path": june.vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &open).await.status, 200);
    let made = post(port, "/api/threads", r#"{"title":"Chess"}"#).await;
    let thread = json(&made)["id"].as_str().unwrap().to_owned();
    say(port, &thread, "I play chess. Which opening is easy?").await;
    let began = std::time::Instant::now();
    let question = loop {
        if let Some(asks) = asked(port).await.filter(|asks| asks["hello"] != true) {
            break asks;
        }
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "June asks nothing"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(
        question["question"],
        "You said “I play chess”. When do you do that most?"
    );
    assert_eq!(question["begin"], "I play chess mostly ");
    say(port, &thread, "Which opening is hard?").await;
    assert_eq!(asked(port).await, None, "they went on without");
    let held = std::fs::read_to_string(june.vault.join("asked.json")).unwrap();
    assert!(!held.contains("chess"), "{held}");
    june.server.close().await;
}
