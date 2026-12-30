//! What a routine ends with waits for the person: June speaks first only
//! outside quiet hours and within the day's allowance, says all that has
//! gathered at once, and loses none of it.

use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use june_core::{IdKind, format_id};
use june_daemon::catalog::When;
use june_harness::schedule::{ActiveHours, Attention, Schedule};
use june_harness::task::{Outcome, Record};
use serde_json::json;

use super::brief;
use super::catalog::{catalog, ended};
use super::events::Stream;
use super::routines::{FIRST_MS, Home, Wall, routine, utc};
use super::*;

const HOUR_MS: i64 = 3_600_000;

/// From 07:30 each hour, open for ten minutes.
fn hourly() -> Schedule {
    Schedule::every(FIRST_MS, HOUR_MS, 600_000, 0, None).unwrap()
}

/// The conversation of the slot `hour` hours after the first.
pub(super) fn slot(hour: i64) -> String {
    let slot = hourly().due("brief", FIRST_MS + hour * HOUR_MS, 0).unwrap();
    slot.conversation().to_owned()
}

/// A brief on `agenda` each hour. June may speak twice a day, from 08:00 to
/// 22:00.
pub(super) fn briefs(agenda: Value) -> Arc<Catalog> {
    let agenda = Arc::new(Mutex::new(agenda));
    let mut catalog = catalog(agenda, Arc::new(AtomicUsize::new(0)));
    let brief = routine("brief", "morning-brief", When::Schedule(hourly()));
    catalog.routine(brief).unwrap();
    let attention = Attention {
        daily: 2,
        quiet: ActiveHours::new(22 * 60, 8 * 60),
    };
    catalog.attention(attention, utc());
    Arc::new(catalog)
}

pub(super) async fn upstream(replies: usize) -> String {
    let reply = || ScriptedTurn {
        chunks: vec!["09:00 Stand-up [e1]. 15:00 Design review [e2]. Rain after 14:00.".into()],
        complete: true,
    };
    let turns = (0..replies).map(|_| reply()).collect();
    fake_provider_scripted(turns).await.0
}

/// The news, oldest first: each conversation and whether June has told it.
async fn news(port: u16) -> Vec<(String, bool)> {
    items(&json(&get(port, "/api/news").await))
}

fn items(listed: &Value) -> Vec<(String, bool)> {
    let item = |item: &Value| {
        assert_eq!(item["title"], "Morning brief");
        let id = item["id"].as_str().unwrap().to_owned();
        (id, item["told"].as_bool().unwrap())
    };
    listed.as_array().unwrap().iter().map(item).rev().collect()
}

/// Runs the brief `hour` hours after the first and lets the loop look at
/// what it ended with.
async fn run(wall: &mut Wall, hour: i64) {
    wall.wake_at(FIRST_MS + hour * HOUR_MS).await;
    wall.slept().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn june_speaks_outside_quiet_hours_within_the_allowance_and_all_at_once() {
    let url = upstream(4).await;
    let home = Home::new("outbox");
    let catalog = briefs(brief::events());
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    assert_eq!(news(server.port).await, []);

    // 07:30 is quiet; at 08:00 June may speak.
    run(&mut wall, 0).await;
    assert_eq!(news(server.port).await, [(slot(0), false)]);
    wall.wake_at(FIRST_MS + HOUR_MS / 2 - 1).await;
    assert_eq!(news(server.port).await, [(slot(0), false)]);
    wall.wake_at(FIRST_MS + HOUR_MS / 2).await;
    assert_eq!(news(server.port).await, [(slot(0), true)]);

    // The second telling of the day comes at once, the third waits.
    run(&mut wall, 1).await;
    assert_eq!(news(server.port).await[1], (slot(1), true));
    run(&mut wall, 2).await;
    run(&mut wall, 3).await;
    let held = [
        (slot(0), true),
        (slot(1), true),
        (slot(2), false),
        (slot(3), false),
    ];
    assert_eq!(news(server.port).await, held);

    // A restart gives no new allowance.
    server.close().await;
    let server = home.start(&url, catalog, &wall).await;
    wall.slept().await;
    assert_eq!(news(server.port).await, held);

    // The next morning, one telling covers both, and one is left.
    let morning = FIRST_MS + 24 * HOUR_MS + HOUR_MS / 2;
    wall.wake_at(morning - 1).await;
    assert_eq!(news(server.port).await, held);
    wall.wake_at(morning).await;
    assert!(news(server.port).await.iter().all(|(_, told)| *told));
    let spent = std::fs::read_to_string(home.vault.join("told.json")).unwrap();
    let spent: Value = serde_json::from_str(&spent).unwrap();
    assert_eq!(spent["count"], 1);
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn news_goes_once_it_is_seen_or_its_conversation_erased() {
    let url = upstream(2).await;
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, briefs(brief::events()), &wall).await;
    let port = server.port;
    wall.slept().await;
    run(&mut wall, 0).await;
    run(&mut wall, 1).await;
    assert_eq!(news(port).await.len(), 2);

    for _ in 0..2 {
        let seen = post(port, &format!("/api/threads/{}/seen", slot(0)), "{}").await;
        assert_eq!(seen.status, 200);
    }
    assert_eq!(news(port).await, [(slot(1), true)]);
    // One that goes between the listing and the reading is left out.
    #[cfg(unix)]
    {
        let gone = home.vault.join("news").join(slot(0));
        std::os::unix::fs::symlink("nowhere", &gone).unwrap();
        assert_eq!(news(port).await, [(slot(1), true)]);
        std::fs::remove_file(gone).unwrap();
    }

    let body = json!({ "conversations": [slot(1)] }).to_string();
    let erased = post(port, &format!("/api/threads/{}/erasure", slot(1)), &body).await;
    assert_eq!(erased.status, 200, "{}", erased.body);
    assert_eq!(news(port).await, []);
    let left = std::fs::read_dir(home.vault.join("news")).unwrap().count();
    assert_eq!(left, 0);
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_silent_routine_and_the_persons_own_task_are_no_news() {
    let url = upstream(1).await;
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, briefs(json!([])), &wall).await;
    wall.slept().await;
    wall.wake_at(FIRST_MS).await;
    let silent = ended(&home.vault, &slot(0)).await;
    assert_eq!(silent.last(), Some(&Record::End(Outcome::Silent)));

    let own = format_id(IdKind::Thread, FIRST_MS, 1);
    let body = json!({ "route": "ollama", "model": "m", "target": "chat", "request": "Hello" });
    let path = format!("/api/threads/{own}/tasks");
    let started = post(server.port, &path, &body.to_string()).await;
    assert_eq!(started.status, 202, "{}", started.body);
    ended(&home.vault, &own).await;
    // Closing waits for both tasks to have written all they write.
    server.close().await;
    assert!(!home.vault.join("news").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_open_stream_says_what_june_has_told_and_no_sooner() {
    let url = upstream(2).await;
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS - 10_000);
    let server = home.start(&url, briefs(brief::events()), &wall).await;
    let port = server.port;
    wall.slept().await;
    let mut told = Stream::get(port, "/api/news/events", None).await;
    assert_eq!(told.status, 200);
    assert_eq!(told.next().await, json!([]));

    // Ready at 07:30, told at 08:00.
    run(&mut wall, 0).await;
    post(port, &format!("/api/threads/{}/seen", slot(9)), "{}").await;
    assert!(told.quiet().await);
    wall.wake_at(FIRST_MS + HOUR_MS / 2).await;
    assert_eq!(items(&told.next().await), [(slot(0), true)]);
    run(&mut wall, 1).await;
    let both = [(slot(0), true), (slot(1), true)];
    assert_eq!(items(&told.next().await), both);
    post(port, &format!("/api/threads/{}/seen", slot(0)), "{}").await;
    assert_eq!(items(&told.next().await), both[1..]);

    // It follows the vault that is open, and an erasure in it.
    let vaults = [home.vault.with_file_name("other"), home.vault.clone()];
    // Not a new one, in which June would say hello.
    std::fs::create_dir_all(vaults[0].join("me")).unwrap();
    std::fs::write(vaults[0].join("me/about.md"), "# About you\n").unwrap();
    for (vault, left) in vaults.iter().zip([&both[2..], &both[1..]]) {
        let opened = post(
            port,
            "/api/vault/open",
            &json!({ "path": vault }).to_string(),
        )
        .await;
        assert_eq!(opened.status, 200, "{}", opened.body);
        assert_eq!(items(&told.next().await), left);
    }
    let body = json!({ "conversations": [slot(1)] }).to_string();
    let erased = post(port, &format!("/api/threads/{}/erasure", slot(1)), &body).await;
    assert_eq!(erased.status, 200, "{}", erased.body);
    assert_eq!(told.next().await, json!([]));
    server.close().await;
    assert!(told.ends().await);
}
