//! Ollama opened by the person's press: once, never otherwise, and waited for
//! until it answers.

use std::path::Path;

use june_daemon::opening::Opener;
use june_daemon::providers::presets;

use super::provider::ProviderFixture;
use super::*;

/// June with an Ollama at `port` that `script` starts, in the folder of its
/// opener. The folder goes with the fixture.
async fn june(port: u16, script: &str) -> (ProviderFixture, TempDir) {
    let root = TempDir::new();
    let mut presets = presets(Some(&format!("http://127.0.0.1:{port}/v1")));
    presets[0].openers = vec![
        opener(&root.path.join("missing"), "touch wrong"),
        opener(&root.path, script),
    ];
    let june = ProviderFixture::with_presets(presets, Default::default()).await;
    june.open_vault().await;
    (june, root)
}

fn opener(needs: &Path, script: &str) -> Opener {
    let script = format!("cd '{}' && {script}", needs.display());
    Opener {
        needs: needs.to_owned(),
        program: "/bin/sh".into(),
        args: vec!["-c".to_owned(), script],
    }
}

fn free_port() -> u16 {
    let free = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    free.local_addr().unwrap().port()
}

async fn offer(june: &ProviderFixture) -> Value {
    let asked = r#"{"route":"ollama","model":"a-model"}"#;
    let needs = json(&post(june.port(), "/api/readiness", asked).await);
    let needs = needs.as_array().unwrap().clone();
    let model = needs.iter().find(|need| need["id"] == "model");
    model.unwrap()["offer"].clone()
}

async fn press(june: &ProviderFixture) -> (u16, String) {
    let answer = post(june.port(), "/api/providers/ollama/open", "{}").await;
    (answer.status, answer.body)
}

fn starts(root: &TempDir) -> usize {
    let starts = std::fs::read_to_string(root.path.join("starts"));
    starts.unwrap_or_default().lines().count()
}

#[tokio::test]
async fn only_a_press_opens_ollama_and_two_presses_open_one() {
    let port = free_port();
    let (june, root) = june(port, "echo x >> starts && exec sleep 5").await;
    // Looking offers it, and starts nothing.
    assert_eq!(offer(&june).await, "open");
    let turn = post(june.port(), "/api/providers", "{}").await;
    assert_eq!((turn.status, starts(&root)), (404, 0));

    let listening = async {
        while starts(&root) == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        TcpListener::bind(("127.0.0.1", port)).await.unwrap()
    };
    let (first, second, _listens) = tokio::join!(press(&june), press(&june), listening);
    assert_eq!((first.0, second.0), (200, 200), "{first:?} {second:?}");
    assert_eq!(starts(&root), 1);
    assert_eq!(press(&june).await.0, 200, "it runs already");
    assert_eq!(starts(&root), 1);
}

#[tokio::test]
async fn a_program_that_stops_at_once_or_is_missing_is_said() {
    let (june, root) = june(free_port(), "exit 3").await;
    let (status, why) = press(&june).await;
    assert_eq!(status, 502);
    assert!(why.contains("I could not open Ollama"), "{why}");

    std::fs::remove_dir_all(&root.path).unwrap();
    assert_eq!(offer(&june).await, "model", "nothing here can open it");
    let (status, why) = press(&june).await;
    assert_eq!(status, 502);
    assert!(why.contains("I cannot find Ollama"), "{why}");
    let other = post(june.port(), "/api/providers/anthropic/open", "{}").await;
    assert_eq!(other.status, 404);
}
