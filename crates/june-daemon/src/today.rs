//! What the window's bar tells at a glance: the day's reminders, what the
//! person did, who works for them now and next, and the changes that wait for
//! their word. All of it is read from the vault and from this daemon; nothing
//! leaves the computer.

use std::io;
use std::path::Path;
use std::time::SystemTime;

use june_harness::task::{held, resume};
use june_runtime::Follow;
use serde_json::{Value, json};

use crate::calendar::Appointments;
use crate::catalog::{Catalog, Routine};
use crate::own::day;
use crate::{clock, vault};

const DAY_MS: i64 = 86_400_000;
const MINUTE_MS: i64 = 60_000;
/// In a journal that ever held a change.
const PARKED: &[u8] = b"\"parked\"";

/// Each routine of the catalog and when it comes next.
pub(crate) fn routines(catalog: &Catalog, now_ms: i64) -> Vec<Value> {
    let minute = |ms: i64| clock::local_at(ms).map(|local| local.div_euclid(MINUTE_MS));
    // Without the local time none is told.
    let Some(now) = minute(now_ms) else {
        return Vec::new();
    };
    let one = |routine: &Routine| {
        let next = routine.next(now_ms).and_then(minute);
        day::routine(&routine.title, next, now)
    };
    catalog.routines().map(one).collect()
}

/// The day in the vault at `root` at `now_ms`, with those who work: `agents`.
pub(crate) async fn read(root: &Path, now_ms: i64, agents: Vec<Value>) -> io::Result<Value> {
    let from = root.to_owned();
    // Without the local time June keeps no days.
    let local = clock::local_at(now_ms);
    let read = tokio::task::spawn_blocking(move || {
        let waiting = waiting(&from)?;
        let Some(local) = local else {
            return Ok((Vec::new(), Vec::new(), waiting));
        };
        let ahead = day::ahead(&from, local.div_euclid(MINUTE_MS))?;
        let done = day::done(&from, local.div_euclid(DAY_MS))?;
        io::Result::Ok((ahead, done, waiting))
    });
    let (ahead, done, waiting) = read.await.map_err(io::Error::other)??;
    let mut waits = Vec::new();
    for (id, count) in waiting {
        // One whose conversation was removed or is being erased is gone.
        if let Some(thread) = vault::find_thread(root, &id).await {
            waits.push(json!({ "thread": id, "title": thread.title, "count": count }));
        }
    }
    Ok(json!({ "ahead": ahead, "done": done, "agents": agents, "waiting": waits }))
}

/// Puts the appointments of the computer's own calendar among what is `ahead`
/// in `day`, or says why there are none, and whether newer ones are `coming`.
pub(crate) fn add(day: &mut Value, (read, coming): (Option<Appointments>, bool), now_ms: i64) {
    let Some(local) = clock::local_at(now_ms) else {
        return;
    };
    day["coming"] = coming.into();
    match read {
        Some(Ok(read)) => day::put_between(&mut day["ahead"], &read, local.div_euclid(MINUTE_MS)),
        Some(Err(why)) => day["calendar"] = why.into(),
        None => {}
    }
}

/// Each conversation with changes that wait for the person, the one touched
/// last first, and how many wait in it.
fn waiting(root: &Path) -> io::Result<Vec<(String, usize)>> {
    let folder = match std::fs::read_dir(root.join("journals")) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        folder => folder?,
    };
    let mut waiting = Vec::new();
    for file in folder {
        let path = file?.path();
        let id = path.file_stem().and_then(|name| name.to_str());
        let Some(id) = id.filter(|_| path.extension().is_some_and(|kind| kind == "jsonl")) else {
            continue;
        };
        // Most never held one, and need not be understood.
        let bytes = std::fs::read(&path)?;
        if !bytes.windows(PARKED.len()).any(|part| part == PARKED) {
            continue;
        }
        // One that cannot be read says so where it is opened.
        let Ok(mut records) = Follow::open(&path).and_then(|mut journal| journal.read()) else {
            continue;
        };
        // The task that waits last has left its end open.
        records.extend(resume(&records));
        let count = held(&records).len();
        if count > 0 {
            let touched = path
                .metadata()?
                .modified()
                .unwrap_or(SystemTime::UNIX_EPOCH);
            waiting.push((touched, id.to_owned(), count));
        }
    }
    waiting.sort_by(|a, b| b.cmp(a));
    let each = waiting.into_iter().map(|(_, id, count)| (id, count));
    Ok(each.collect())
}
