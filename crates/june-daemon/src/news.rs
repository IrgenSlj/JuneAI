//! What June's routines ended with, until the person has seen it, the
//! reminders it has told, until the person has ticked them, and the stream
//! that says so to a client once June may speak. Each
//! conversation has one small file at `news/{conversation}` that says
//! whether June has told the person; seeing it, or erasing the
//! conversation, removes the file. A routine that found no calm moment has
//! such a file too, with the reason, under the conversation it would have
//! begun. `told.json` counts the day's tellings
//! and is written before June speaks, so no crash or restart gives a
//! second allowance.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use june_core::is_thread_id;
use june_harness::schedule::Spent;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, Receiver, Sender};
use tokio::sync::watch;

use crate::config;
use crate::disk;
use crate::own::{asks, me, reminders};
use crate::vault::{self, VaultState};
use crate::visits::Visits;
use crate::web;

pub(crate) const DIR: &str = "news";
const SPENT: &str = "told.json";
const HELD: &str = "held";
const TOLD: &str = "told";

/// Held across each change of the files, and while they are read.
static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Holds what conversation `id` ended with until June may tell it.
pub(crate) async fn hold(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().await;
    disk::write_file(root, &format!("{DIR}/{id}"), HELD).await
}

/// Holds that the routine `title`, named `routine`, was not started in
/// conversation `id`, and `why`. It stands for its earlier ones.
pub(crate) async fn skip(
    root: &Path,
    id: &str,
    routine: &str,
    title: &str,
    why: &str,
) -> io::Result<()> {
    started(root, routine).await?;
    let _guard = LOCK.lock().await;
    let skipped = json!({ "skipped": routine, "title": title, "why": why, "told": false });
    disk::write_file(root, &format!("{DIR}/{id}"), &skipped.to_string()).await
}

/// `routine` has started, so that it was skipped before is no news.
/// Returns whether it was any.
pub(crate) async fn started(root: &Path, routine: &str) -> io::Result<bool> {
    let _guard = LOCK.lock().await;
    let mut any = false;
    for (id, item) in read(root).await? {
        if matches!(item, Item::Skipped(skipped) if skipped["skipped"] == routine) {
            tokio::fs::remove_file(root.join(DIR).join(id)).await?;
            any = true;
        }
    }
    Ok(any)
}

/// The routine that was skipped in conversation `id`.
pub(crate) async fn skipped(root: &Path, id: &str) -> io::Result<Option<String>> {
    let news = settled(root).await?;
    Ok(match news.get(id) {
        Some(Item::Skipped(skipped)) => skipped["skipped"].as_str().map(str::to_owned),
        _ => None,
    })
}

/// The skipped routine of conversation `id` runs after all. What it has
/// ended with already stays.
pub(crate) async fn ran(root: &Path, id: &str) -> io::Result<()> {
    if skipped(root, id).await?.is_some() {
        seen(root, id).await?;
    }
    Ok(())
}

/// The person has seen conversation `id`.
pub(crate) async fn seen(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().await;
    match tokio::fs::remove_file(root.join(DIR).join(id)).await {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Each reminder that June has told and the person has not ticked, then each
/// fact June heard and they have not answered, then what June asks, if it
/// `knows` them, then each routine that was skipped, then the summary of each
/// conversation they have not seen, newest first, and whether June has told
/// of it.
pub(crate) async fn list(root: &Path, knows: bool) -> io::Result<Vec<Value>> {
    let news = settled(root).await?;
    let (mut threads, mut skipped) = (Vec::new(), Vec::new());
    for (id, item) in &news {
        if let Item::Skipped(item) = item {
            let mut item = item.clone();
            item["skipped"] = id.as_str().into();
            skipped.insert(0, item);
            continue;
        }
        // One whose thread was removed by hand has nothing to show.
        threads.extend(vault::find_thread(root, id).await);
    }
    let summaries = vault::list(&threads, usize::MAX, None, None, None);
    let item = |summary| {
        let mut item = vault::summary_json(summary);
        item["told"] = news[&summary.id].is_told().into();
        item
    };
    let root = root.to_owned();
    let told = tokio::task::spawn_blocking(move || {
        let mut told = reminders::told(&root)?;
        // Shown beside the talk they were said in, so no telling is spent.
        told.extend(me::shown(&root)?);
        if knows {
            match asks::open(&root) {
                Ok(open) => told.extend(open),
                Err(error) => crate::note!("june: June asks nothing: {error}"),
            }
        }
        io::Result::Ok(told)
    });
    let mut listed = told.await.map_err(io::Error::other)??;
    listed.extend(skipped);
    listed.extend(summaries.iter().map(item));
    Ok(listed)
}

/// Streams the news June has told in the vault served now, and who visits: the
/// whole list as one event, again each time it differs once `changed` says that it may.
pub(crate) fn stream(
    vault: Arc<VaultState>,
    config_dir: PathBuf,
    visits: Arc<Visits>,
    changed: watch::Receiver<()>,
) -> Receiver<Bytes> {
    let (sender, receiver) = mpsc::channel(1);
    tokio::spawn(send(vault, config_dir, visits, changed, sender));
    receiver
}

async fn send(
    vault: Arc<VaultState>,
    config_dir: PathBuf,
    visits: Arc<Visits>,
    mut changed: watch::Receiver<()>,
    sender: Sender<Bytes>,
) {
    let mut sent = None;
    // Without a vault, or once the daemon ends, there is nothing to follow.
    while let Some(root) = vault.get() {
        let mut told = match list(&root, config::knows(&config_dir).await).await {
            Ok(news) => news,
            Err(error) => return crate::note!("june: following the news stopped: {error}"),
        };
        told.retain(|item| item["told"] == true);
        told.extend(visits.signs());
        let told = Some(Value::from(told));
        if sent != told {
            let data = told.as_ref().map(Value::to_string).unwrap_or_default();
            if sender
                .send(format!("data: {data}\n\n").into())
                .await
                .is_err()
            {
                return;
            }
            sent = told;
        }
        loop {
            tokio::select! {
                () = sender.closed() => return,
                more = changed.changed() => match more {
                    Ok(()) => break,
                    Err(_) => return,
                },
                () = tokio::time::sleep(web::HEARTBEAT) => {
                    if sender.send(web::BEAT).await.is_err() {
                        return;
                    }
                }
            }
        }
    }
}

/// What a file in the folder says.
enum Item {
    /// A routine ended here, and whether June has told it.
    Ended(bool),
    /// A routine was skipped: `skipped` names it, with `title`, `why` and
    /// `told`.
    Skipped(Value),
}

impl Item {
    fn is_told(&self) -> bool {
        match self {
            Self::Ended(told) => *told,
            Self::Skipped(skipped) => skipped["told"] == true,
        }
    }
}

/// What [`read`] gives between two changes: Windows opens no file that is
/// being replaced or removed.
async fn settled(root: &Path) -> io::Result<BTreeMap<String, Item>> {
    let _guard = LOCK.lock().await;
    read(root).await
}

/// Each conversation the person has not seen, for a caller that holds the
/// [`LOCK`]. One erased meanwhile is left out.
async fn read(root: &Path) -> io::Result<BTreeMap<String, Item>> {
    let mut news = BTreeMap::new();
    let mut files = match tokio::fs::read_dir(root.join(DIR)).await {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(news),
        files => files?,
    };
    while let Some(file) = files.next_entry().await? {
        let name = file.file_name();
        if let Some(id) = name.to_str().filter(|name| is_thread_id(name)) {
            let said = match tokio::fs::read(file.path()).await {
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                said => said?,
            };
            let item = match serde_json::from_slice::<Value>(&said) {
                Ok(skipped) if skipped["skipped"].is_string() => Item::Skipped(skipped),
                _ => Item::Ended(said == TOLD.as_bytes()),
            };
            news.insert(id.to_owned(), item);
        }
    }
    Ok(news)
}

/// Tells all that is held in one telling, if `spend` allows one after those
/// counted so far. Returns whether June has spoken.
pub(crate) async fn tell(
    root: &Path,
    spend: impl FnOnce(Option<Spent>) -> Option<Spent>,
) -> io::Result<bool> {
    let _guard = LOCK.lock().await;
    let mut held = read(root).await?;
    held.retain(|_, item| !item.is_told());
    if held.is_empty() {
        return Ok(false);
    }
    let Some(spent) = spend(spent(root).await?) else {
        return Ok(false);
    };
    let count = json!({ "version": 1, "day": spent.day, "count": spent.count });
    disk::write_file(root, SPENT, &count.to_string()).await?;
    for (id, item) in held {
        let told = match item {
            Item::Ended(_) => TOLD.to_owned(),
            Item::Skipped(mut skipped) => {
                skipped["told"] = true.into();
                skipped.to_string()
            }
        };
        disk::write_file(root, &format!("{DIR}/{id}"), &told).await?;
    }
    Ok(true)
}

/// The tellings counted so far. A count that cannot be read holds June's
/// tongue until it is repaired or removed.
async fn spent(root: &Path) -> io::Result<Option<Spent>> {
    let Some(bytes) = disk::read_bytes(root, SPENT).await? else {
        return Ok(None);
    };
    let spent = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .filter(|count| count["version"] == 1)
        .and_then(|count| {
            Some(Spent {
                day: count["day"].as_i64()?,
                count: u32::try_from(count["count"].as_u64()?).ok()?,
            })
        });
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, format!("{SPENT} is damaged"));
    spent.map(Some).ok_or_else(invalid)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test]
    async fn the_news_is_read_between_two_changes_and_never_within_one() {
        let root = std::env::temp_dir().join("june-no-vault-is-here");
        let short = Duration::from_millis(50);
        let change = LOCK.lock().await;
        let listed = tokio::time::timeout(short, list(&root, false)).await;
        assert!(listed.is_err(), "it read while a file may be replaced");
        let known = tokio::time::timeout(short, skipped(&root, "thr_a")).await;
        assert!(known.is_err(), "it read while a file may be removed");
        drop(change);
        assert!(list(&root, false).await.unwrap().is_empty());
        assert!(skipped(&root, "thr_a").await.unwrap().is_none());
    }
}
