//! What June says it needs: over HTTP, and in the terminal by `june doctor`.

use super::endpoint::june;
use super::provider::ProviderFixture;
use super::*;

/// A runtime on this computer that lists `models` and can run none of them.
async fn lists(models: &[&str]) -> String {
    let models: Vec<_> = models
        .iter()
        .map(|id| serde_json::json!({ "id": id }))
        .collect();
    let list = serde_json::json!({ "data": models }).to_string();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut asked = [0; 4096];
            let _ = tokio::io::AsyncReadExt::read(&mut socket, &mut asked).await;
            let (status, body) = match asked.starts_with(b"GET") {
                true => ("200 OK", &list[..]),
                false => ("500 Internal Server Error", r#"{"error":{"message":"no"}}"#),
            };
            let head = "Content-Type: application/json\r\nConnection: close";
            let length = body.len();
            let answer =
                format!("HTTP/1.1 {status}\r\n{head}\r\nContent-Length: {length}\r\n\r\n{body}");
            let _ = tokio::io::AsyncWriteExt::write_all(&mut socket, answer.as_bytes()).await;
            // The rest of a long request, or closing would cut the answer off.
            let _ = tokio::io::AsyncWriteExt::shutdown(&mut socket).await;
            let _ = tokio::io::copy(&mut socket, &mut tokio::io::sink()).await;
        }
    });
    url
}

/// Port 9 answers nobody.
const NOBODY: &str = "http://127.0.0.1:9/v1";

async fn needs(port: u16, asked: &str) -> Vec<Value> {
    let answer = post(port, "/api/readiness", asked).await;
    assert_eq!(answer.status, 200, "{}", answer.body);
    json(&answer).as_array().unwrap().clone()
}

/// The need called `id`: its level, then what is wrong and the repair.
fn need(needs: &[Value], id: &str) -> (String, String) {
    let need = needs.iter().find(|need| need["id"] == id).unwrap();
    let text = |key: &str| need[key].as_str().unwrap_or_default().to_owned();
    (
        text("level"),
        format!("{} {}", text("wrong"), text("repair")),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn why_a_model_failed_is_told_in_the_words_of_its_server() {
    let june = ProviderFixture::new(lists(&["m"]).await).await;
    june.open_vault().await;
    let (send, mut said) = super::console::lines(&["Hello"]).await;
    drop(send);
    let (_stop, mut stops) = tokio::sync::mpsc::channel(1);
    let mut out = Vec::new();
    let chat = super::console::console(&june);
    chat.talk(&mut said, &mut stops, &mut out).await.unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("What went wrong: "), "{out}");
    assert!(out.contains("no\n· ended: model_failed"), "{out}");
}

const CHOSEN: &str = r#"{"route":"ollama","model":"a-model"}"#;

#[tokio::test]
async fn june_has_what_it_needs_or_names_what_is_missing_and_the_repair() {
    let june = ProviderFixture::new(lists(&["a-model"]).await).await;
    let found = needs(june.port(), "{}").await;
    let (level, words) = need(&found, "vault");
    assert_eq!((found.len(), &level[..]), (1, "stopped"), "{words}");

    let port = june.open_vault().await;
    let found = needs(port, CHOSEN).await;
    for id in ["vault", "skills", "model"] {
        assert_eq!(need(&found, id), ("ready".to_owned(), " ".to_owned()));
    }
    let date = if cfg!(unix) { "ready" } else { "limited" };
    assert_eq!(need(&found, "date").0, date);
    // No model asked for yet: one on this computer will do.
    assert_eq!(need(&needs(port, "{}").await, "model").0, "ready");

    let gone = needs(port, r#"{"route":"ollama","model":"b-model"}"#).await;
    let (level, words) = need(&gone, "model");
    assert_eq!(level, "stopped");
    assert!(words.contains("b-model") && words.contains("choose another"));
    let offer = |needs: &[Value]| {
        let model = needs.iter().find(|need| need["id"] == "model").unwrap();
        model["offer"].clone()
    };
    assert_eq!(offer(&gone), "model", "the window can repair it");
    let keyless = needs(port, r#"{"route":"anthropic","model":"any"}"#).await;
    let (level, words) = need(&keyless, "model");
    assert_eq!(level, "stopped");
    assert!(words.contains("no key for Anthropic"), "{words}");
    assert_eq!(offer(&keyless), "key");

    // A skill that June cannot read stops only itself, also in a vault whose
    // core she never wrote.
    let skill = |name: &str, file: &str, text: &[u8]| {
        let folder = june.vault.join("skills").join(name);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(file), text).unwrap();
    };
    skill("broken", "SKILL.md", b"---\nname: broken\n---\n");
    skill("odd", "SKILL.md", b"\xFF\xFE");
    let (level, words) = need(&needs(port, CHOSEN).await, "skills");
    assert_eq!(level, "limited");
    for part in ["`broken`", "`odd`", "I can still answer"] {
        assert!(words.contains(part), "{words}");
    }
    let asked = r#"{"route":"ollama","model":"m","text":"hi","target":"chat"}"#;
    let label = post(port, "/api/label", asked).await;
    assert_eq!(label.status, 200, "{}", label.body);

    // Without a core that holds, June answers nothing.
    skill("core", "SKILL.md", b"---\nname: core\n---\n");
    let (level, words) = need(&needs(port, CHOSEN).await, "skills");
    assert_eq!(level, "stopped");
    assert!(words.contains("`core`"), "{words}");
    let left = std::fs::read_dir(&june.vault).unwrap();
    let left: Vec<_> = left.map(|entry| entry.unwrap().file_name()).collect();
    assert!(
        !left
            .iter()
            .any(|name| name.to_string_lossy().contains(".june-")),
        "looking leaves no file: {left:?}"
    );
}

#[tokio::test]
async fn a_runtime_that_is_off_and_no_model_at_all_are_told_apart() {
    let june = ProviderFixture::new(NOBODY.to_owned()).await;
    let port = june.open_vault().await;
    let (level, words) = need(&needs(port, CHOSEN).await, "model");
    assert_eq!(level, "stopped");
    assert!(words.starts_with("I cannot answer: Ollama"), "{words}");
    assert!(words.contains("open Ollama"), "{words}");
    let (level, words) = need(&needs(port, "{}").await, "model");
    assert_eq!(level, "stopped");
    assert!(words.contains("I have no model"), "{words}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_folder_that_cannot_be_written_stops_june() {
    use std::os::unix::fs::PermissionsExt;
    let june = ProviderFixture::new(lists(&["a-model"]).await).await;
    let port = june.open_vault().await;
    let mode = |mode| std::fs::set_permissions(&june.vault, PermissionsExt::from_mode(mode));
    mode(0o500).unwrap();
    let found = needs(port, CHOSEN).await;
    mode(0o700).unwrap();
    let (level, words) = need(&found, "vault");
    assert_eq!((found.len(), &level[..]), (1, "stopped"));
    assert!(words.contains("cannot write"), "{words}");
}

/// `june doctor` asks the June that runs, or looks by itself when none does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_doctor_says_the_same_with_and_without_a_june_that_runs() {
    let root = TempDir::new();
    let model = lists(&["a-model"]).await;
    let run = async |args: &[&str]| {
        let mut june = june(&root.path, args);
        june.env("OLLAMA_HOST", model.trim_end_matches("/v1"));
        let told = tokio::task::spawn_blocking(move || june.output().unwrap());
        let told = told.await.unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (
            told.status.success(),
            text(&told.stdout),
            text(&told.stderr),
        )
    };
    let doctor = &["doctor", "--config-dir"];
    let (well, said, _) = run(doctor).await;
    assert!(!well && said.contains("no folder"), "{said}");

    let vault = root.path.join("vault");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(root.path.join("config")).unwrap();
    let config = serde_json::json!({
        "vault": vault,
        "lastChoice": { "route": "ollama", "model": "a-model" },
    });
    std::fs::write(root.path.join("config/config.json"), config.to_string()).unwrap();
    let (well, alone, why) = run(doctor).await;
    assert!(well, "{alone}{why}");
    assert!(alone.contains("June can answer"), "{alone}");

    let mut serving = june(&root.path, &june_protocol::Endpoint::SERVE);
    serving.env("OLLAMA_HOST", model.trim_end_matches("/v1"));
    let _serving = endpoint::run(&mut serving);
    endpoint::published(&root.path.join("config")).await;
    let (well, beside, why) = run(doctor).await;
    assert!(well, "{beside}{why}");
    assert_eq!(alone, beside);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_that_cannot_run_is_said_and_another_is_offered() {
    let june = ProviderFixture::new(lists(&["a-model"]).await).await;
    june.open_vault().await;
    let model = async || {
        let asked = r#"{"route":"ollama","model":"a-model"}"#;
        let needs = json(&post(june.port(), "/api/readiness", asked).await);
        let needs = needs.as_array().unwrap().clone();
        needs
            .into_iter()
            .find(|need| need["id"] == "model")
            .unwrap()
    };
    assert_eq!(model().await["level"], "ready");
    let thread = june.new_thread().await;
    june.turn(&thread, "a-model", "Hello").await;
    let need = model().await;
    assert_eq!(
        (&need["level"], &need["offer"]),
        (&"stopped".into(), &"model".into())
    );
    let wrong = need["wrong"].as_str().unwrap();
    assert!(
        wrong.contains("a-model") && wrong.contains("could not run"),
        "{wrong}"
    );
    // It may have been repaired, so the next look lets June try again.
    assert_eq!(model().await["level"], "ready");
}

/// June's files are for the person's own account: what it makes is closed to
/// others from the start, and what is open is closed at one press alone.
#[cfg(unix)]
#[tokio::test]
async fn june_makes_private_folders_and_closes_an_open_one_only_when_asked() {
    use std::os::unix::fs::PermissionsExt;
    let mode = |path: &std::path::Path| {
        let told = std::fs::metadata(path).unwrap_or_else(|why| panic!("{path:?}: {why}"));
        told.permissions().mode() & 0o777
    };
    let set = |path: &std::path::Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    // Every folder above this one lets other accounts pass.
    let name = format!("june-private-{}", std::process::id());
    let top = std::path::Path::new("/tmp").join(name);
    let (vault, config) = (top.join("made/June"), top.join("config"));
    std::fs::create_dir_all(&top).unwrap();
    set(&top, 0o755);
    let june = start(ServerOptions {
        token: TOKEN.to_string(),
        static_dir: None,
        config_dir: config.clone(),
        home: top.clone(),
        version: "test".to_string(),
        port: 0,
        ollama_url: Some(lists(&["a-model"]).await),
        secrets: Arc::new(MemorySecrets::new()),
        http: HttpClient::new(),
        presets: None,
        catalog: Default::default(),
        clock: Arc::new(june_daemon::clock::System),
        computer: Arc::new(june_daemon::computer::Facts::default()),
    })
    .await
    .unwrap();
    let port = june.port;
    let asked = serde_json::json!({ "path": vault }).to_string();
    assert_eq!(post(port, "/api/vault/open", &asked).await.status, 200);
    let made = post(port, "/api/threads", r#"{"title":"Mine"}"#).await;
    assert_eq!(made.status, 201, "{}", made.body);

    for folder in [&vault, &config, &vault.join(".june")] {
        assert_eq!(mode(folder), 0o700, "{folder:?}");
    }
    assert_eq!(mode(&config.join("config.json")), 0o600);
    let mut files = Vec::new();
    let mut folders = vec![vault.clone()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            match path.is_dir() {
                true => folders.push(path),
                false => files.push(path),
            }
        }
    }
    assert!(!files.is_empty());
    for file in &files {
        assert_eq!(mode(file), 0o600, "{file:?}");
    }
    let (level, _) = need(&needs(port, CHOSEN).await, "private");
    assert_eq!(level, "ready");

    // A vault that was there before: named, and left as it is until asked.
    set(&vault, 0o755);
    set(&top.join("made"), 0o755);
    let found = needs(port, CHOSEN).await;
    let (level, words) = need(&found, "private");
    assert_eq!(level, "limited", "{words}");
    assert!(words.contains(vault.to_str().unwrap()), "{words}");
    let told = found.iter().find(|need| need["id"] == "private").unwrap();
    assert_eq!(told["offer"], "close");
    assert_eq!(mode(&vault), 0o755);
    assert_eq!(post(port, "/api/vault/close", "{}").await.status, 200);
    assert_eq!(mode(&vault), 0o700);
    assert_eq!(need(&needs(port, CHOSEN).await, "private").0, "ready");
    june.close().await;
    std::fs::remove_dir_all(top).unwrap();
}
