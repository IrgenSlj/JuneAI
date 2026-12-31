//! The messages June has answered and not listened to yet, in `unheard/`, a
//! file for each conversation. One is there while June listens to it, so what
//! her closing or a crash cuts off waits for her next start. It goes with the
//! conversation.

use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use june_core::is_thread_id;
use serde_json::{Value, json};

use crate::{disk, rights, vault};

pub(crate) const DIR: &str = "unheard";

/// Held across each change in `unheard/`.
static LOCK: Mutex<()> = Mutex::new(());

/// What the person wrote, on which day, and the model that answered them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unheard {
    pub message: String,
    pub day: i64,
    pub route: String,
    pub model: String,
}

impl Unheard {
    fn of(held: &Value) -> Option<Self> {
        let text = |name: &str| held[name].as_str().map(str::to_owned);
        Some(Self {
            message: text("message")?,
            day: held["day"].as_i64()?,
            route: text("route")?,
            model: text("model")?,
        })
    }

    fn json(&self) -> Value {
        json!({
            "message": self.message,
            "day": self.day,
            "route": self.route,
            "model": self.model,
        })
    }
}

/// The conversations with such messages.
pub(crate) fn ids(root: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(root.join(DIR)).into_iter().flatten();
    let names = entries.filter_map(|entry| entry.ok()?.file_name().into_string().ok());
    let mut ids: Vec<_> = names.filter(|id| is_thread_id(id)).collect();
    ids.sort();
    ids
}

/// Those of conversation `id`, oldest first.
pub(crate) fn read(root: &Path, id: &str) -> Vec<Unheard> {
    let bytes = std::fs::read(root.join(DIR).join(id)).unwrap_or_default();
    let held: Vec<Value> = serde_json::from_slice(&bytes).unwrap_or_default();
    held.iter().filter_map(Unheard::of).collect()
}

/// Keeps `one` of conversation `id`, unless that was erased meanwhile.
pub(crate) fn add(root: &Path, id: &str, one: &Unheard) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // An erasure takes the journal first, then this.
    if !vault::journal_path(root, id).exists() {
        return Ok(());
    }
    let mut held = read(root, id);
    held.push(one.clone());
    write(root, id, &held)
}

/// `one` of conversation `id` is heard, or is to be heard no more.
pub(crate) fn done(root: &Path, id: &str, one: &Unheard) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut held = read(root, id);
    let Some(at) = held.iter().position(|it| it == one) else {
        return Ok(());
    };
    held.remove(at);
    match held.is_empty() {
        true => remove(root, id),
        false => write(root, id, &held),
    }
}

pub(crate) fn erase(root: &Path, id: &str) -> io::Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    remove(root, id)
}

fn write(root: &Path, id: &str, held: &[Unheard]) -> io::Result<()> {
    let folder = root.join(DIR);
    rights::make_folder(&folder)?;
    let held: Vec<Value> = held.iter().map(Unheard::json).collect();
    disk::replace(&folder.join(id), Value::from(held).to_string().as_bytes())
}

fn remove(root: &Path, id: &str) -> io::Result<()> {
    let folder = root.join(DIR);
    match std::fs::remove_file(folder.join(id)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        gone => {
            gone?;
            disk::sync_dir_now(&folder);
        }
    }
    Ok(())
}
