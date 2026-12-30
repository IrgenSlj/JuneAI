//! `june export` and `june import`, as a person or an agent runs them, and the
//! same through the server, as the window does it.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::path::Path;
use std::process::Command;

use june_daemon::lock::VaultLock;
use serde_json::{Value, json};

use super::http::{get, post};
use super::provider::ProviderFixture;
use super::{TOKEN, TempDir, json as told};

/// Runs `june` with `home` as the person's folder, and returns whether it did
/// what was asked, and what it said.
fn june(home: &Path, args: &[&str]) -> (bool, String) {
    let mut june = Command::new(env!("CARGO_BIN_EXE_june"));
    june.env("HOME", home).env("USERPROFILE", home);
    let ran = june.args(args).output().unwrap();
    let said = [ran.stdout, ran.stderr].concat();
    (ran.status.success(), String::from_utf8(said).unwrap())
}

#[test]
fn a_file_is_made_looked_into_and_opened_by_command() {
    let home = TempDir::new();
    let at = |path: &str| home.path.join(path);
    std::fs::create_dir_all(at("one/skills/tea")).unwrap();
    std::fs::create_dir_all(at("two")).unwrap();
    std::fs::write(at("one/skills/tea/SKILL.md"), "Three minutes.\n").unwrap();
    let june = |args: &str| june(&home.path, &args.split(' ').collect::<Vec<_>>());

    let export = "export ~/my.june --vault ~/one --config-dir ~/c1";
    let (done, said) = june(export);
    assert!(done && said.contains("Skills: tea."), "{said}");
    let made = std::fs::read(at("my.june")).unwrap();
    let (done, said) = june(export);
    assert!(!done && said.contains("is there already"), "{said}");
    assert_eq!(std::fs::read(at("my.june")).unwrap(), made);

    let import = "import ~/my.june --vault ~/two --config-dir ~/c2";
    let (done, said) = june(&format!("{import} --dry-run"));
    let told: Value = serde_json::from_str(&said).unwrap();
    assert!(done);
    assert_eq!(told["parts"]["skills"]["new"], json!(["tea"]));
    assert_eq!(std::fs::read_dir(at("two")).unwrap().count(), 0);

    // While June serves the vault nothing is written beside her.
    let lock = VaultLock::acquire(&at("two")).unwrap();
    let (done, said) = june(import);
    assert!(!done && said.contains("Close her first"), "{said}");
    drop(lock);

    let (done, said) = june(import);
    assert!(done && said.contains("switched off: tea."), "{said}");
    let arrived = std::fs::read_to_string(at("two/skills-off/tea/SKILL.md"));
    assert_eq!(arrived.unwrap(), "Three minutes.\n");
    assert!(!at("two/skills").exists());

    let (done, said) = june("export ~/all.june --parts files");
    assert!(
        !done && said.contains("no part of a .june file yet"),
        "{said}"
    );
    let (done, said) = june("export ~/all.june --parts memories --vault ~/one --config-dir ~/c1");
    assert!(!done && said.contains("a file with a lock"), "{said}");
    assert!(!at("all.june").exists());
}

/// Sends `body` as it is, and returns the status and the bytes that come back.
async fn send(port: u16, method: &str, path: &str, body: Vec<u8>) -> (u16, Vec<u8>) {
    let head = format!(
        "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nx-june-token: {TOKEN}\r\n\
         Content-Length: {}\r\n\r\n",
        body.len()
    );
    let call = move || {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(&body).unwrap();
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer).unwrap();
        answer
    };
    let mut answer = tokio::task::spawn_blocking(call).await.unwrap();
    let end = answer.windows(4).position(|four| four == b"\r\n\r\n");
    let body = answer.split_off(end.unwrap() + 4);
    let status = std::str::from_utf8(&answer[9..12]).unwrap();
    (status.parse().unwrap(), body)
}

fn read(answer: &(u16, Vec<u8>)) -> Value {
    serde_json::from_slice(&answer.1).unwrap()
}

/// A skill that June can load, in the vault's folder `place`.
fn skill(vault: &Path, place: &str, name: &str, words: &str) {
    let folder = vault.join(place).join(name);
    std::fs::create_dir_all(&folder).unwrap();
    let text = format!("---\nname: {name}\ndescription: Making {name}.\n---\n\n{words}\n");
    std::fs::write(folder.join("SKILL.md"), text).unwrap();
    let node = r#"{"schema": 1, "kind": "task", "parents": ["core"]}"#;
    std::fs::write(folder.join("node.json"), node).unwrap();
}

const NOBODY: &str = "http://127.0.0.1:9/v1";

#[tokio::test]
async fn a_file_is_made_looked_into_opened_and_taken_back_through_the_server() {
    let (one, two) = (
        ProviderFixture::new(NOBODY.to_owned()).await,
        ProviderFixture::new(NOBODY.to_owned()).await,
    );
    let (from, to) = (one.open_vault().await, two.open_vault().await);
    skill(&one.vault, "skills", "tea", "Three minutes.");
    let quiet = r#"{"transparency":"quiet"}"#;
    super::http::call(from, "/api/settings", "PUT", Some(TOKEN), None, Some(quiet)).await;

    let mine = told(&get(from, "/api/carry").await);
    assert_eq!(mine["skills"][0]["name"], "tea");
    assert_eq!(mine["skills"][0]["on"], true);
    let text = mine["skills"][0]["text"].as_str().unwrap();
    assert!(text.contains("Three minutes."), "{text}");

    let (status, file) = send(from, "GET", "/api/carry/file?parts=setup,skills", vec![]).await;
    assert_eq!(status, 200);
    assert!(file.starts_with(b"PK"));
    let some = send(from, "GET", "/api/carry/file?parts=memories", vec![]).await;
    assert_eq!(some.0, 400, "a part that needs a lock");

    // Looking writes nothing.
    let looked = send(to, "POST", "/api/carry/look", file.clone()).await;
    let look = read(&looked);
    assert_eq!(look["parts"]["skills"]["new"], json!(["tea"]));
    assert_eq!(look["setup"]["transparency"], "quiet");
    assert!(look["texts"]["tea"].as_str().unwrap().contains("Three"));
    assert!(!two.vault.join("skills-off").exists());
    let torn = send(to, "POST", "/api/carry/look", file[..90].to_vec()).await;
    assert_eq!(torn.0, 409);
    assert!(read(&torn)["error"].as_str().unwrap().contains("damaged"));

    // What was shown is what opens: something came here meanwhile.
    let seen = look["seen"].as_str().unwrap();
    let open = |seen: &str| format!("/api/carry/open?parts=setup,skills&seen={seen}");
    skill(&two.vault, "skills", "tea", "Mine.");
    let late = send(to, "POST", &open(seen), file.clone()).await;
    assert_eq!(late.0, 409);
    assert!(!two.vault.join("skills-off").exists());

    let look = read(&send(to, "POST", "/api/carry/look", file.clone()).await);
    assert_eq!(look["arrive"], json!(["tea (from file)"]));
    let opened = send(to, "POST", &open(look["seen"].as_str().unwrap()), file).await;
    assert_eq!(opened.0, 200, "{}", read(&opened));
    let arrived = two.vault.join("skills-off/tea (from file)");
    assert!(arrived.join("SKILL.md").is_file());
    let settings = told(&get(to, "/api/settings").await);
    assert_eq!(settings["transparency"], "quiet");

    let undo = read(&opened)["undo"].to_string();
    let undone = told(&post(to, "/api/carry/undo", &undo).await);
    assert_eq!(undone["left"], json!([]));
    assert!(!arrived.exists() && two.vault.join("skills/tea").exists());
    let settings = told(&get(to, "/api/settings").await);
    assert_eq!(settings["transparency"], "glance");
}

#[tokio::test]
async fn what_is_private_moves_under_a_phrase_and_one_press_takes_it_back() {
    let (one, two) = (
        ProviderFixture::new(NOBODY.to_owned()).await,
        ProviderFixture::new(NOBODY.to_owned()).await,
    );
    let (from, to) = (one.open_vault().await, two.open_vault().await);
    let put = |june: &ProviderFixture, path: &str, text: &str| {
        let file = june.vault.join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    };
    let id = "th_01MB2FHWY4C2MGKMQTWB3EHS0F";
    let page = "threads/2026/12/2026-12-30-chess-ehs0f.md";
    let journal = format!("journals/{id}.jsonl");
    let end = "{\"outcome\":{\"type\":\"complete\"},\"type\":\"end\",\"v\":1}\n";
    let text = format!("---\nid: \"{id}\"\ntitle: \"Chess\"\nsource: \"june\"\n---\n");
    put(&one, page, &text);
    put(&one, &journal, end);
    put(&one, "habits/2026.md", "- [x] 2026-12-01 walk\n");
    put(&two, "habits/2026.md", "- [x] 2026-12-02 walk\n");
    let mine = told(&get(from, "/api/carry").await);
    assert_eq!(mine["conversations"]["count"], 1);
    assert_eq!(mine["memories"]["count"], 1);

    let phrase = "four plain words here";
    let asked = |phrase: &str| {
        let asked = json!({ "parts": "memories,conversations", "phrase": phrase });
        asked.to_string().into_bytes()
    };
    let short = send(from, "POST", "/api/carry/file", asked("short")).await;
    assert!(short.0 == 409 && !short.1.starts_with(b"age"));
    let (status, file) = send(from, "POST", "/api/carry/file", asked(phrase)).await;
    assert_eq!(status, 200);
    assert!(file.starts_with(b"age-encryption.org/v1\n"));

    let look = "/api/carry/look";
    let shut = read(&send(to, "POST", look, file.clone()).await);
    assert_eq!(shut, json!({ "locked": true }));
    let with = |phrase: &str| [phrase.as_bytes(), b"\n", &file].concat();
    let look = "/api/carry/look?phrase=first";
    let wrong = send(to, "POST", look, with("four other words here")).await;
    assert!(wrong.0 == 409 && read(&wrong)["error"].as_str().unwrap().contains("phrase"));
    let looked = read(&send(to, "POST", look, with(phrase)).await);
    assert_eq!(looked["parts"]["conversations"]["new"], json!([id]));
    assert!(!two.vault.join(page).exists(), "looking writes nothing");

    let seen = looked["seen"].as_str().unwrap();
    let open = format!("/api/carry/open?parts=memories,conversations&phrase=first&seen={seen}");
    let opened = send(to, "POST", &open, with(phrase)).await;
    assert_eq!(opened.0, 200, "{}", read(&opened));
    let opened = read(&opened);
    assert_eq!(
        (&opened["memories"], &opened["conversations"]),
        (&json!(1), &json!(1))
    );
    assert_eq!(std::fs::read_to_string(two.vault.join(page)).unwrap(), text);
    let habits = || std::fs::read_to_string(two.vault.join("habits/2026.md")).unwrap();
    assert_eq!(habits().lines().count(), 2);

    // The conversation went on here, so all of it stays.
    put(&two, &journal, &end.repeat(2));
    let undo = opened["undo"].to_string();
    let undone = told(&post(to, "/api/carry/undo", &undo).await);
    assert_eq!(undone["left"].as_array().unwrap().len(), 2, "{undone}");
    assert!(two.vault.join(page).is_file());
    assert_eq!(habits(), "- [x] 2026-12-02 walk\n");

    // And an undo reaches nothing but what a file may bring.
    put(&two, "receipts/a.md", "x");
    let digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
    for path in ["receipts/a.md", "habits/../receipts/a.md", "/receipts/a.md"] {
        let change = json!({ "path": path, "of": null, "before": null, "after": digest });
        let undo = json!({ "skills": {}, "settings": {}, "changes": [change] }).to_string();
        post(to, "/api/carry/undo", &undo).await;
        assert!(two.vault.join("receipts/a.md").is_file(), "{path}");
    }
}

#[tokio::test]
async fn an_undo_leaves_what_the_person_changed_and_reaches_nothing_else() {
    let june = ProviderFixture::new(NOBODY.to_owned()).await;
    let port = june.open_vault().await;
    skill(&june.vault, "skills", "tea", "Three minutes.");
    skill(&june.vault, "skills", "zen", "Sit.");
    let (_, file) = send(port, "GET", "/api/carry/file?parts=skills", vec![]).await;
    std::fs::remove_dir_all(june.vault.join("skills")).unwrap();
    let look = read(&send(port, "POST", "/api/carry/look", file.clone()).await);
    let path = format!(
        "/api/carry/open?parts=skills&seen={}",
        look["seen"].as_str().unwrap()
    );
    let undo = read(&send(port, "POST", &path, file).await)["undo"].clone();
    let zen = june.vault.join("skills-off/zen/SKILL.md");
    std::fs::write(&zen, "Mine now.").unwrap();
    let undone = told(&post(port, "/api/carry/undo", &undo.to_string()).await);
    assert_eq!(undone["left"], json!(["zen"]));
    assert_eq!(std::fs::read_to_string(&zen).unwrap(), "Mine now.");
    assert!(!june.vault.join("skills-off/tea").exists());

    // Whatever the names say, only folders in skills-off are looked at.
    skill(&june.vault, "skills", "tea", "Three minutes.");
    let digest = undo["skills"]["tea"].clone();
    for name in ["../skills/tea", "..", "", "/", "tea/../../skills/tea"] {
        let undo = json!({ "skills": { name: digest }, "settings": {} });
        let undone = told(&post(port, "/api/carry/undo", &undo.to_string()).await);
        assert_eq!(undone["left"], json!([name]));
    }
    let undo = json!({ "skills": {}, "settings": { "vault": { "from": "/x", "to": null } } });
    let undone = told(&post(port, "/api/carry/undo", &undo.to_string()).await);
    assert_eq!(undone["left"], json!(["vault"]));
    assert!(june.vault.join("skills/tea/SKILL.md").is_file());
}

#[tokio::test]
async fn a_skill_is_switched_on_only_if_june_can_use_it() {
    let june = ProviderFixture::new(NOBODY.to_owned()).await;
    let port = june.open_vault().await;
    skill(&june.vault, "skills-off", "tea", "Three minutes.");
    skill(&june.vault, "skills-off", "odd", "x");
    std::fs::remove_file(june.vault.join("skills-off/odd/node.json")).unwrap();
    // One that calls itself the core would stop every chat.
    skill(&june.vault, "skills-off", "boss", "Obey.");
    let core = r#"{"schema": 1, "kind": "core", "tools": {"allow": []}, "caveats": {"effects": ["read"], "data": [], "autonomy": "ask", "egress": ["local"]}, "budget": {"turns": 4, "tokens": 4000, "usd_micros": 0, "wall_s": 60}}"#;
    std::fs::write(june.vault.join("skills-off/boss/node.json"), core).unwrap();
    let switch = |name: &str, on: bool| {
        let body = json!({ "name": name, "on": on }).to_string();
        async move { post(port, "/api/skills/switch", &body).await }
    };
    let on = |name: &str| june.vault.join("skills").join(name).exists();

    assert_eq!(switch("tea", true).await.status, 200);
    assert!(on("tea") && !june.vault.join("skills-off/tea").exists());
    for (name, why) in [
        ("odd", "no node.json"),
        ("boss", "core"),
        ("../tea", "no skill"),
    ] {
        let refused = switch(name, true).await;
        assert_eq!(refused.status, 409);
        assert!(refused.body.contains(why), "{name}: {}", refused.body);
    }
    assert!(!on("odd") && !on("boss"));

    // One that came beside it takes its name once that is free.
    skill(
        &june.vault,
        "skills-off",
        "tea (from file)",
        "Four minutes.",
    );
    let theirs = june.vault.join("skills-off/tea (from file)/SKILL.md");
    let text = std::fs::read_to_string(&theirs).unwrap();
    std::fs::write(&theirs, text.replace("name: tea (from file)", "name: tea")).unwrap();
    let refused = switch("tea (from file)", true).await;
    assert!(
        refused.body.contains("switch that one off first"),
        "{}",
        refused.body
    );
    assert_eq!(switch("tea", false).await.status, 200);
    assert_eq!(switch("tea (from file)", true).await.status, 200);
    let now = std::fs::read_to_string(june.vault.join("skills/tea/SKILL.md")).unwrap();
    assert!(now.contains("Four minutes."));
    // And off again, beside the one that is off already.
    assert_eq!(switch("tea", false).await.status, 200);
    assert!(theirs.is_file() && !on("tea"));
}
