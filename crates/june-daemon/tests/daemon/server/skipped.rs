//! A routine that found no calm moment while its time was open says so in
//! one line, with the reason, until the person runs it or leaves it.

use june_daemon::computer::Facts;
use june_harness::task::{Outcome, Record};
use serde_json::json;

use super::brief;
use super::catalog::ended;
use super::news::{briefs, slot, upstream};
use super::routines::{FIRST_MS, Home, Told, Wall};
use super::*;

const MINUTE_MS: i64 = 60_000;

/// `minute` minutes after the slot that opens `hour` hours after the first,
/// at 07:30; each is open for ten.
fn at(hour: i64, minute: i64) -> i64 {
    FIRST_MS + (hour * 60 + minute) * MINUTE_MS
}

async fn news(port: u16) -> Value {
    json(&get(port, "/api/news").await)
}

fn skipped(hour: i64, why: &str) -> Value {
    json!([{ "skipped": slot(hour), "title": "Morning brief", "why": why, "told": true }])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_routine_that_found_no_calm_moment_says_so_and_runs_when_asked() {
    let home = Home::new("outbox");
    let mut wall = Wall::at(at(1, -1));
    let told = Arc::new(Told::default());
    let hot = Facts {
        heat: Some(2),
        ..Facts::default()
    };
    told.set(hot);
    let computer = Arc::clone(&told) as Arc<_>;
    let server = home
        .start_on(&upstream(1).await, briefs(brief::events()), &wall, computer)
        .await;
    let port = server.port;
    wall.slept().await;
    wall.wake_at(at(1, 1)).await;
    wall.wake_at(at(1, 9)).await;
    assert_eq!(news(port).await, json!([]), "its time is still open");
    wall.wake_at(at(1, 11)).await;
    let line = skipped(1, "the computer was too hot");
    assert_eq!(news(port).await, line);
    wall.wake_at(at(1, 12)).await;
    assert_eq!(news(port).await, line, "it says so once");
    assert_eq!(home.journal(&slot(1)), None, "it claims nothing");

    // The person asked, so the heat does not hold it back.
    let run = format!("/api/threads/{}/run", slot(1));
    let answer = post(port, &run, "{}").await;
    assert_eq!(answer.status, 202, "{}", answer.body);
    let records = ended(&home.vault, &slot(1)).await;
    assert_eq!(records.last(), Some(&Record::End(Outcome::Complete)));
    wall.slept().await;
    let left = news(port).await;
    assert_eq!(left[0]["id"], slot(1), "what it ended with is news: {left}");
    assert_eq!(left.as_array().unwrap().len(), 1);
    let answer = post(port, &run, "{}").await;
    assert_eq!(answer.status, 404, "it runs once: {}", answer.body);
    server.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_the_last_skipped_time_of_a_routine_shows_until_it_starts_or_is_left() {
    let home = Home::new("outbox");
    let mut wall = Wall::at(at(1, -1));
    let told = Arc::new(Told::default());
    let low = Facts {
        battery: Some(20),
        ..Facts::default()
    };
    told.set(low);
    let computer = Arc::clone(&told) as Arc<_>;
    let nowhere = "http://127.0.0.1:9/v1";
    let server = home
        .start_on(nowhere, briefs(json!([])), &wall, computer)
        .await;
    let port = server.port;
    wall.slept().await;
    wall.wake_at(at(1, 1)).await;
    // The next slot is open already when June looks again.
    wall.wake_at(at(2, 1)).await;
    assert_eq!(news(port).await, skipped(1, "the battery was low"));
    wall.wake_at(at(2, 11)).await;
    assert_eq!(news(port).await[0]["skipped"], slot(2));
    assert_eq!(news(port).await.as_array().unwrap().len(), 1);

    told.set(Facts::default());
    wall.wake_at(at(3, 1)).await;
    ended(&home.vault, &slot(3)).await;
    assert_eq!(news(port).await, json!([]), "it has started since");
    wall.slept().await;

    told.set(low);
    wall.wake_at(at(4, 1)).await;
    wall.wake_at(at(4, 11)).await;
    assert_eq!(news(port).await[0]["skipped"], slot(4));
    post(port, &format!("/api/threads/{}/seen", slot(4)), "{}").await;
    assert_eq!(news(port).await, json!([]), "the person left it");
    server.close().await;
}
