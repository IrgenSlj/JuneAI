//! A reminder reaches the person at its time through the whole daemon: once,
//! through a restart, late if the computer slept, and until they tick it.
//! Only Unix: June does not know the local time elsewhere yet.

use june_daemon::clock::{TimeZone, format_iso};
use serde_json::json;

use super::events::Stream;
use super::routines::{Home, Wall};
use super::*;

const MINUTE_MS: i64 = 60_000;
/// 2026-12-24 at 08:59 where this computer is, or an hour beside it.
const NOW_MS: i64 = 1_798_102_740_000;

/// The time `minutes` after [`NOW_MS`] as a person here writes it.
fn at(minutes: i64) -> String {
    let zone = TimeZone::load_local().unwrap();
    let local = zone.clock(NOW_MS + minutes * MINUTE_MS).unwrap().local_ms;
    format_iso(local)[..16].replace('T', " ")
}

fn titles(news: &Value) -> Vec<&str> {
    let news = news.as_array().unwrap().iter();
    news.map(|item| item["title"].as_str().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reminder_is_told_at_its_time_once_through_a_restart_and_late_after_a_sleep() {
    let home = Home::new("ask");
    let catalog = Arc::new(Catalog::shipped());
    let folder = home.vault.join("reminders");
    std::fs::create_dir(&folder).unwrap();
    let (tea, call) = (at(1), at(600));
    let file = folder.join("2026.md");
    std::fs::write(&file, format!("- [ ] {tea} tea\n- [ ] {call} call\n")).unwrap();

    let mut wall = Wall::at(NOW_MS);
    let server = home
        .start("http://127.0.0.1:1", Arc::clone(&catalog), &wall)
        .await;
    // The loop sleeps no longer than to the next one.
    assert_eq!(wall.slept().await, 60_000);
    let news = || async { json(&get(server.port, "/api/news").await) };
    assert_eq!(news().await, json!([]));
    let mut stream = Stream::get(server.port, "/api/news/events", None).await;
    assert_eq!(stream.next().await, json!([]));

    wall.wake_at(NOW_MS + MINUTE_MS).await;
    let told = stream.next().await;
    assert_eq!(titles(&told), [format!("{} tea", &tea[11..])]);
    assert_eq!(told, news().await);
    server.close().await;

    // The next June looks again hours after both.
    let mut wall = Wall::at(NOW_MS + 700 * MINUTE_MS);
    let server = home.start("http://127.0.0.1:1", catalog, &wall).await;
    wall.slept().await;
    let told = json(&get(server.port, "/api/news").await);
    let titles = titles(&told);
    assert_eq!(titles.len(), 2, "{titles:?}");
    assert!(titles[0].starts_with("Late, for ") && titles[0].ends_with(": call"));
    assert_eq!(titles[1], format!("{} tea", &tea[11..]), "told on time");

    let done = json!({ "reminder": told[0]["reminder"] });
    let answer = post(server.port, "/api/reminders/done", &done.to_string()).await;
    assert_eq!(json(&answer), json!({ "done": true }));
    let left = json(&get(server.port, "/api/news").await);
    assert_eq!(left.as_array().unwrap().len(), 1);
    let text = std::fs::read_to_string(&file).unwrap();
    assert_eq!(text, format!("- [ ] {tea} tea\n- [x] {call} call\n"));
    server.close().await;
}
