//! The door for another program on this computer: `june mcp` against a June
//! that runs, as that program starts it.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use june_daemon::endpoint::Place;
use june_protocol::Endpoint;
use serde_json::json;

use super::provider::ProviderFixture;
use super::*;

/// A June that clients find, with her own tools.
async fn june() -> (ProviderFixture, PathBuf, Place) {
    let url = "http://127.0.0.1:9/v1".to_owned();
    let june = ProviderFixture::with_catalog(url, Arc::new(Catalog::shipped())).await;
    let config = june._root.path.join("config");
    let port = june.server.port;
    let open = json!({ "path": june.vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &open).await.status, 200);
    let place = Place::take(&config).unwrap();
    let endpoint = Endpoint {
        version: june_protocol::VERSION,
        port,
        token: TOKEN.to_owned(),
        built: None,
    };
    place.publish(&endpoint).unwrap();
    (june, config, place)
}

async fn door(june: &ProviderFixture, open: bool) {
    let set = json!({ "visitors": open }).to_string();
    let (path, token) = ("/api/settings", Some(TOKEN));
    let set = call(june.server.port, path, "PUT", token, None, Some(&set)).await;
    assert_eq!(set.status, 200, "{}", set.body);
    assert_eq!(json(&set)["visitors"], open);
}

fn mcp(config: &std::path::Path) -> Child {
    Command::new(env!("CARGO_BIN_EXE_june"))
        .arg("mcp")
        .arg("--config-dir")
        .arg(config)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// A program that greeted June and speaks with her.
struct Guest {
    program: Child,
    say: ChildStdin,
    hear: BufReader<ChildStdout>,
}

impl Guest {
    fn enter(config: &std::path::Path) -> Self {
        let mut program = mcp(config);
        let say = program.stdin.take().unwrap();
        let hear = BufReader::new(program.stdout.take().unwrap());
        let mut guest = Self { program, say, hear };
        let hello = json!({ "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": { "name": "Big model", "version": "1" } });
        let hello = guest.ask("initialize", hello);
        assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");
        guest
    }

    fn ask(&mut self, method: &str, params: Value) -> Value {
        let ask = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        writeln!(self.say, "{ask}").unwrap();
        let mut told = String::new();
        self.hear.read_line(&mut told).unwrap();
        serde_json::from_str(&told).unwrap_or_else(|_| panic!("no answer: {told:?}"))
    }

    /// What the tool `name` tells, and whether it failed.
    fn call(&mut self, name: &str, arguments: Value) -> (String, bool) {
        let told = self.ask(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        let result = &told["result"];
        let text = result["content"][0]["text"].as_str();
        let text = text.unwrap_or_else(|| panic!("{told}"));
        (text.to_owned(), result["isError"] == true)
    }
}

fn notes(june: &ProviderFixture) -> usize {
    std::fs::read_dir(june.vault.join("notes")).map_or(0, Iterator::count)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_answers_while_the_door_is_closed() {
    let (june, config, _place) = june().await;
    let port = june.server.port;
    let id = "th_01JCQ8Z5V00000000000000000";
    let call = json!({ "name": "find_notes", "arguments": { "said": "x" } }).to_string();
    for _ in 0..2 {
        assert_eq!(get(port, "/api/visits/tools").await.status, 403);
        for (path, body) in [("visit", "{}"), ("visit/call", &call[..])] {
            let told = post(port, &format!("/api/threads/{id}/{path}"), body).await;
            assert_eq!(told.status, 403, "{path}: {}", told.body);
        }
        let mut program = mcp(&config);
        let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
        let _ = writeln!(program.stdin.as_mut().unwrap(), "{ping}");
        let told = program.wait_with_output().unwrap();
        assert!(!told.status.success() && told.stdout.is_empty());
        let why = String::from_utf8(told.stderr).unwrap();
        assert!(why.contains("closed"), "{why}");
        // Opened and closed again, it is as before.
        door(&june, true).await;
        assert_eq!(get(port, "/api/visits/tools").await.status, 200);
        door(&june, false).await;
    }
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_visitor_does_what_june_may_and_the_person_sees_it() {
    let (june, config, _place) = june().await;
    let port = june.server.port;
    door(&june, true).await;
    let mut guest = Guest::enter(&config);

    let tools = guest.ask("tools/list", json!({}));
    let tools = tools["result"]["tools"].as_array().unwrap().clone();
    let named = |name: &str| tools.iter().find(|tool| tool["name"] == name);
    for tool in &tools {
        let needs = tool["inputSchema"]["required"].as_array();
        let says = needs.is_some_and(|needs| needs.contains(&json!("said")));
        assert_eq!(says, tool["name"] != "undo", "{tool}");
    }
    assert_eq!(
        named("find_notes").unwrap()["annotations"]["readOnlyHint"],
        true
    );
    assert_eq!(
        named("save_note").unwrap()["annotations"]["readOnlyHint"],
        false
    );

    // How June answers is the person's to say, whatever a program claims.
    assert!(named("set_answers").is_none());

    let note = |said: &str| json!({ "title": "Fern", "text": "The fern stands by the window.", "said": said });
    // Asked where it is, a model must not save.
    let (why, failed) = guest.call("save_note", note("Where is the fern?"));
    assert!(failed && notes(&june) == 0, "{why}");
    let (told, failed) = guest.call("save_note", json!({ "title": "Fern" }));
    assert!(failed && told.contains("`said`"), "{told}");
    let (told, failed) = guest.call(
        "save_note",
        note("Make a note: the fern stands by the window."),
    );
    assert!(!failed && notes(&june) == 1, "{told}");
    let look = json!({ "words": "fern", "said": "Where is the fern?" });
    let (told, failed) = guest.call("find_notes", look.clone());
    assert!(!failed && told.contains("by the window"), "{told}");

    let signs = json(&get(port, "/api/news").await);
    let sign = json!({ "visitor": "Big model" });
    assert!(signs.as_array().unwrap().contains(&sign), "{signs}");
    let threads = json(&get(port, "/api/threads").await);
    let threads = threads
        .as_array()
        .or(threads["threads"].as_array())
        .unwrap();
    assert!(
        threads
            .iter()
            .any(|thread| thread["title"] == "Visit from Big model")
    );
    let receipts = json(&get(port, "/api/receipts").await);
    let sent = receipts
        .as_array()
        .unwrap()
        .iter()
        .filter(|receipt| receipt["kind"] == "send" && receipt["meta"]["route"] == "visitor");
    assert_eq!(
        sent.count(),
        3,
        "one for each call that a tool answered: {receipts}"
    );
    let wish = json!({ "length": "short", "said": "Answer shorter from now on." });
    assert!(guest.call("set_answers", wish).1);

    let (told, failed) = guest.call("undo", json!({}));
    assert!(!failed && notes(&june) == 0, "{told}");
    let (told, _) = guest.call("find_notes", look);
    assert!(!told.contains("by the window"), "{told}");
    assert!(
        guest.call("undo", json!({})).1,
        "nothing is left to take back"
    );

    drop(guest.say);
    assert!(guest.program.wait().unwrap().success());
    let gone = async || {
        let signs = json(&get(port, "/api/news").await);
        (!signs.as_array().unwrap().contains(&sign)).then_some(())
    };
    wait_until(
        "the sign goes with the visitor",
        Duration::from_secs(5),
        gone,
    )
    .await;
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn closing_the_door_sends_the_visitor_away() {
    let (june, config, _place) = june().await;
    door(&june, true).await;
    let mut guest = Guest::enter(&config);
    door(&june, false).await;
    let left = || std::future::ready(guest.program.try_wait().unwrap());
    let left = wait_until("the program ends", Duration::from_secs(5), left).await;
    assert!(!left.success());
    june.server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_visitor_gets_no_conversation_of_the_persons() {
    let (june, _config, _place) = june().await;
    let port = june.server.port;
    door(&june, true).await;
    let made = json(&post(port, "/api/threads", r#"{"title":"Mine"}"#).await);
    let id = made["id"].as_str().unwrap();
    let told = post(port, &format!("/api/threads/{id}/visit"), r#"{"who":"x"}"#).await;
    assert_eq!(told.status, 409, "{}", told.body);
    let find = json!({ "name": "find_notes", "arguments": { "words": "x", "said": "x" } });
    let told = post(
        port,
        &format!("/api/threads/{id}/visit/call"),
        &find.to_string(),
    )
    .await;
    assert_eq!(told.status, 409, "nobody is in: {}", told.body);
    june.server.close().await;
}
