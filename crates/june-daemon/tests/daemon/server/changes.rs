//! A change of a source wakes the routine that waits for it, on a clock the
//! test moves: at most one task for each change and each slot, and no
//! change lost to closed hours, a sleep, a refusal or a restart.

use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use june_daemon::catalog::When;
use june_harness::schedule::{ActiveHours, Schedule, Slot};
use june_harness::task::{Outcome, Record};
use serde_json::json;

use super::catalog::{catalog, ended, receipts};
use super::routines::{FIRST_MS, Home, Wall, routine};
use super::*;

const HOUR_MS: i64 = 3_600_000;

/// A slot each hour that stays open until the next: a change starts its
/// task at once, though never two in one hour.
fn hourly(hours: Option<ActiveHours>) -> Schedule {
    Schedule::every(FIRST_MS, HOUR_MS, 3_600_000, 0, hours).unwrap()
}

/// The brief on an empty agenda, waiting for the calendar to change, and a
/// twin that waits for mail, a source nobody authorised.
fn waiting(schedule: Schedule, calls: &Arc<AtomicUsize>) -> Arc<Catalog> {
    let mut catalog = catalog(Arc::new(Mutex::new(json!([]))), Arc::clone(calls));
    catalog.source("calendar").unwrap();
    for (id, source) in [("brief", "calendar"), ("twin", "mail")] {
        let when = When::Schedule(schedule.clone());
        let mut waits = routine(id, "morning-brief", when);
        waits.on = Some(source.into());
        catalog.routine(waits).unwrap();
    }
    Arc::new(catalog)
}

/// The conversation the calendar's change at `at_ms` starts.
fn woken(at_ms: i64) -> String {
    let slot = Slot::changed("brief", "calendar", at_ms).unwrap();
    slot.conversation().to_owned()
}

fn journals(home: &Home) -> usize {
    std::fs::read_dir(home.vault.join("journals")).map_or(0, Iterator::count)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_starts_one_task_at_once_and_none_again_after_a_restart() {
    let (url, _upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = waiting(hourly(None), &calls);
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS + 1_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    assert_eq!(journals(&home), 0, "an open slot without a change");

    catalog.changed("mail", FIRST_MS + 1_500);
    // The change ends the loop's sleep; the test does not move the clock.
    let change = FIRST_MS + 2_000;
    catalog.changed("calendar", change);
    wall.slept().await;
    let first = ended(&home.vault, &woken(change)).await;
    assert_eq!(first.last(), Some(&Record::End(Outcome::Silent)));
    for minute in 1..=61 {
        wall.wake_at(FIRST_MS + minute * 60_000).await;
    }
    assert_eq!(journals(&home), 1, "one change, one task");
    assert_eq!(receipts(server.port).await, 0, "no model request");
    server.close().await;

    // The source tells its last change again when June starts.
    catalog.changed("calendar", change);
    let server = home.start(&url, catalog, &wall).await;
    wall.slept().await;
    wall.wake_at(FIRST_MS + 3 * HOUR_MS).await;
    server.close().await;
    assert_eq!(home.journal(&woken(change)), Some(first));
    assert_eq!((journals(&home), calls.load(Ordering::SeqCst)), (1, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn changes_in_a_used_slot_share_the_next_one() {
    let (url, _upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let catalog = waiting(hourly(None), &calls);
    let home = Home::new("outbox");
    let mut wall = Wall::at(FIRST_MS + 1_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    for change in 1..=5 {
        catalog.changed("calendar", FIRST_MS + change);
        wall.slept().await;
    }
    ended(&home.vault, &woken(FIRST_MS + 1)).await;
    assert_eq!(journals(&home), 1, "one task in this hour");

    wall.wake_at(FIRST_MS + HOUR_MS).await;
    ended(&home.vault, &woken(FIRST_MS + 5)).await;
    // A look that finds nothing new leaves the slot for the next change.
    wall.wake_at(FIRST_MS + 2 * HOUR_MS).await;
    assert_eq!(journals(&home), 2);
    let change = FIRST_MS + 2 * HOUR_MS + 1;
    catalog.changed("calendar", change);
    wall.slept().await;
    ended(&home.vault, &woken(change)).await;
    server.close().await;
    assert_eq!((journals(&home), calls.load(Ordering::SeqCst)), (3, 3));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_waits_for_open_hours_and_for_a_start_that_is_allowed() {
    let (url, _upstream) = fake_provider_scripted(Vec::new()).await;
    let calls = Arc::new(AtomicUsize::new(0));
    // Open from 08:00; the first slot is at 07:30.
    let hours = ActiveHours::new(8 * 60, 22 * 60);
    let catalog = waiting(hourly(hours), &calls);
    // The fixture core asks the person, so no routine may start the brief.
    let home = Home::new("ask");
    let mut wall = Wall::at(FIRST_MS + 1_000);
    let server = home.start(&url, Arc::clone(&catalog), &wall).await;
    wall.slept().await;
    let change = FIRST_MS + 2_000;
    catalog.changed("calendar", change);
    wall.slept().await;
    // The Mac sleeps through a whole day; the change does not age.
    let open = FIRST_MS + 24 * HOUR_MS + HOUR_MS / 2;
    wall.wake_at(open - 1).await;
    home.raise("outbox");
    wall.wake_at(open - 1).await;
    assert_eq!(journals(&home), 0, "closed");
    home.raise("ask");
    wall.wake_at(open).await;
    assert_eq!(journals(&home), 0, "refused");

    // A refusal does not use the slot: the next look in it starts the task.
    home.raise("outbox");
    wall.wake_at(open + 60_000).await;
    ended(&home.vault, &woken(change)).await;
    server.close().await;
    assert_eq!((journals(&home), calls.load(Ordering::SeqCst)), (1, 1));
}
