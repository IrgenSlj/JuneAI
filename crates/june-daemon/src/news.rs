//! What June's routines ended with, until the person has seen it. Each
//! conversation has one small file at `news/{conversation}` that says
//! whether June has told the person; seeing it, or erasing the
//! conversation, removes the file. `told.json` counts the day's tellings
//! and is written before June speaks, so no crash or restart gives a
//! second allowance.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use june_core::is_thread_id;
use june_harness::schedule::Spent;
use serde_json::{Value, json};

use crate::vault;

pub(crate) const DIR: &str = "news";
const SPENT: &str = "told.json";
const HELD: &str = "held";
const TOLD: &str = "told";

/// Held across each read and change of the files.
static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Holds what conversation `id` ended with until June may tell it.
pub(crate) async fn hold(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().await;
    vault::write_file(root, &format!("{DIR}/{id}"), HELD).await
}

/// The person has seen conversation `id`.
pub(crate) async fn seen(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().await;
    match tokio::fs::remove_file(root.join(DIR).join(id)).await {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Each conversation the person has not seen, and whether June has told it.
pub(crate) async fn read(root: &Path) -> io::Result<BTreeMap<String, bool>> {
    let mut news = BTreeMap::new();
    let mut files = match tokio::fs::read_dir(root.join(DIR)).await {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(news),
        files => files?,
    };
    while let Some(file) = files.next_entry().await? {
        let name = file.file_name();
        if let Some(id) = name.to_str().filter(|name| is_thread_id(name)) {
            let told = tokio::fs::read(file.path()).await? == TOLD.as_bytes();
            news.insert(id.to_owned(), told);
        }
    }
    Ok(news)
}

/// Tells all that is held in one telling, if `spend` allows one after those
/// counted so far.
pub(crate) async fn tell(
    root: &Path,
    spend: impl FnOnce(Option<Spent>) -> Option<Spent>,
) -> io::Result<()> {
    let _guard = LOCK.lock().await;
    let mut held = read(root).await?;
    held.retain(|_, told| !*told);
    if held.is_empty() {
        return Ok(());
    }
    let Some(spent) = spend(spent(root).await?) else {
        return Ok(());
    };
    let count = json!({ "version": 1, "day": spent.day, "count": spent.count });
    vault::write_file(root, SPENT, &count.to_string()).await?;
    for id in held.keys() {
        vault::write_file(root, &format!("{DIR}/{id}"), TOLD).await?;
    }
    Ok(())
}

/// The tellings counted so far. A count that cannot be read holds June's
/// tongue until it is repaired or removed.
async fn spent(root: &Path) -> io::Result<Option<Spent>> {
    let Some(bytes) = vault::read_bytes(root, SPENT).await? else {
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
