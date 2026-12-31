//! The computer's own calendar in the day of the window's bar: only once the
//! person says so, and gone when they say no longer.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use june_daemon::calendar::{Appointment, Appointments};
use june_daemon::catalog::Catalog;
use june_daemon::clock::{self, Clock};
use june_daemon::computer::{Computer, Facts};
use serde_json::{Value, json};

use super::provider::ProviderFixture;
use super::{answers::put, get, json, wait_until};

/// A computer whose calendar holds one long appointment, or is closed to June.
struct Kept(Arc<AtomicUsize>, bool);

impl Computer for Kept {
    fn look(&self) -> Facts {
        Facts::default()
    }

    fn appointments(&self) -> Appointments {
        self.0.fetch_add(1, Ordering::Relaxed);
        if self.1 {
            return Err("not allowed".to_owned());
        }
        let now = clock::System.now_ms() / 60_000;
        Ok(vec![Appointment {
            from: now - 3 * 24 * 60,
            to: now + 3 * 24 * 60,
            all_day: true,
            text: "fair".to_owned(),
        }])
    }
}

async fn june(asked: &Arc<AtomicUsize>, closed: bool) -> ProviderFixture {
    let computer = Kept(Arc::clone(asked), closed);
    ProviderFixture::on(computer, Vec::new(), Arc::new(Catalog::shipped())).await
}

/// The day once the calendar has been read; the first look only begins it.
async fn read(port: u16) -> Value {
    wait_until(
        "the calendar is not read",
        Duration::from_secs(5),
        || async {
            let day = json(&get(port, "/api/today").await);
            assert!(day["coming"].is_boolean(), "{day}");
            (day["coming"] == false).then_some(day)
        },
    )
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_calendar_is_read_only_while_the_person_wants_it() {
    if clock::local_ms().is_none() {
        return; // On Windows June does not know the day yet.
    }
    let asked = Arc::default();
    let june = june(&asked, false).await;
    let port = june.open_vault().await;
    let day = || async { json(&get(port, "/api/today").await) };
    assert_eq!(day().await["ahead"], json!([]));
    assert_eq!(asked.load(Ordering::Relaxed), 0, "it asked by itself");

    assert_eq!(put(port, r#"{"calendar":true}"#).await, 200);
    let told = read(port).await;
    assert_eq!(told["ahead"][0]["text"], "fair");
    assert_eq!(told["ahead"][0]["name"], "Today");
    assert_eq!(told["calendar"], json!(null));
    day().await;
    assert_eq!(
        asked.load(Ordering::Relaxed),
        1,
        "one reading serves a while"
    );

    assert_eq!(put(port, r#"{"calendar":false}"#).await, 200);
    assert_eq!(day().await["ahead"], json!([]));
    assert_eq!(put(port, r#"{"calendar":true}"#).await, 200);
    assert_eq!(read(port).await["ahead"][0]["text"], "fair");
    assert_eq!(asked.load(Ordering::Relaxed), 2, "nothing was kept");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_calendar_closed_to_june_says_so_beside_the_reminders() {
    if clock::local_ms().is_none() {
        return; // On Windows June does not know the day yet.
    }
    let june = june(&Arc::default(), true).await;
    let port = june.open_vault().await;
    assert_eq!(put(port, r#"{"calendar":true}"#).await, 200);
    let told = read(port).await;
    assert_eq!(told["calendar"], "not allowed");
    assert_eq!(told["ahead"], json!([]));
}
