//! The other programs that are in: each holds a stream open for as long as it
//! visits, the person's window shows a sign for it, and its calls run only
//! while both that and the person's switch are on.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use june_agent::ToolResult;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use crate::web::{self, HttpError};
use crate::{config, own, vault};

/// The tool that takes back what the visitor's last call saved. A person
/// presses a button for that.
pub(crate) const UNDO: &str = "undo";

const CLOSED: &str = "June's door for other programs is closed. The person opens it in June's settings, under “Other programs”.";
/// The most letters of a visitor's name.
const NAME: usize = 40;

#[derive(Default)]
pub(crate) struct Visits(Mutex<BTreeMap<String, Visitor>>);

struct Visitor {
    who: String,
    /// What takes back each thing it saved, the last one last.
    undo: Vec<Value>,
}

/// One program's visit, which ends when this is dropped.
pub(crate) struct Visit {
    visits: Arc<Visits>,
    id: String,
    news: watch::Sender<()>,
}

impl Drop for Visit {
    fn drop(&mut self) {
        self.visits.held().remove(&self.id);
        self.news.send_replace(());
    }
}

/// Refuses while the person has not opened the door.
pub(crate) async fn may_enter(config_dir: &Path) -> Result<(), HttpError> {
    match config::visitors(config_dir).await {
        true => Ok(()),
        false => Err(HttpError::new(403, CLOSED)),
    }
}

impl Visits {
    fn held(&self) -> MutexGuard<'_, BTreeMap<String, Visitor>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Lets the program `who` in, with the new conversation `id` for what it
    /// does. The person's own conversations are not a visitor's.
    pub(crate) async fn enter(
        self: &Arc<Self>,
        root: &Path,
        id: &str,
        who: &str,
        news: &watch::Sender<()>,
    ) -> Result<Visit, HttpError> {
        let taken = || HttpError::new(409, "a visit begins a conversation of its own");
        if vault::find_thread_file(root, id).await.is_some()
            || vault::journal_path(root, id).exists()
        {
            return Err(taken());
        }
        let visitor = Visitor {
            who: named(who),
            undo: Vec::new(),
        };
        let mut held = self.held();
        if held.contains_key(id) {
            return Err(taken());
        }
        held.insert(id.to_owned(), visitor);
        drop(held);
        news.send_replace(());
        Ok(Visit {
            visits: Arc::clone(self),
            id: id.to_owned(),
            news: news.clone(),
        })
    }

    /// Who visits in conversation `id`.
    pub(crate) fn who(&self, id: &str) -> Result<String, HttpError> {
        let who = self.held().get(id).map(|visitor| visitor.who.clone());
        who.ok_or_else(|| HttpError::new(409, "nobody visits in this conversation"))
    }

    /// A sign for each program that is in, for the person's window.
    pub(crate) fn signs(&self) -> Vec<Value> {
        let held = self.held();
        let sign = |visitor: &Visitor| json!({ "visitor": visitor.who });
        held.values().map(sign).collect()
    }

    /// Keeps what takes back the call that told these `details`.
    pub(crate) fn may_undo(&self, id: &str, details: Option<&Value>) {
        let undo = details.map(|details| &details["undo"]);
        let undo = undo.filter(|undo| undo.is_object());
        if let (Some(undo), Some(visitor)) = (undo, self.held().get_mut(id)) {
            visitor.undo.push(undo.clone());
        }
    }

    pub(crate) fn take_undo(&self, id: &str) -> Option<Value> {
        self.held().get_mut(id)?.undo.pop()
    }
}

/// Takes back what `undo` tells, as the person's button does.
pub(crate) fn undo(root: &Path, undo: Option<Value>) -> ToolResult {
    let failed = |why: &str| ToolResult {
        is_error: true,
        ..ToolResult::ok(why)
    };
    let Some(undo) = undo else {
        return failed("There is nothing of this visit left to take back.");
    };
    match own::take_back(root, &undo) {
        Ok(true) => ToolResult::ok("Taken back: it is as it was before that call."),
        Ok(false) => failed("Nothing changed: it is gone, or someone changed it since."),
        Err(error) => failed(&format!("It could not be taken back: {error}")),
    }
}

/// What the person reads for `who`: one short line.
fn named(who: &str) -> String {
    let who = who.split_whitespace().collect::<Vec<_>>().join(" ");
    let who: String = who.chars().filter(|c| !c.is_control()).take(NAME).collect();
    match who.is_empty() {
        true => "Another program".to_owned(),
        false => who,
    }
}

/// Holds `visit` until its program lets go of the stream or the person closes
/// the door, which ends the stream.
pub(crate) fn stream(visit: Visit, config_dir: PathBuf) -> mpsc::Receiver<Bytes> {
    let (sender, receiver) = mpsc::channel(1);
    let mut changed = visit.news.subscribe();
    tokio::spawn(async move {
        let _visit = visit;
        let mut next = Bytes::from_static(b"data: {}\n\n");
        while config::visitors(&config_dir).await && sender.send(next).await.is_ok() {
            next = web::BEAT;
            tokio::select! {
                () = sender.closed() => return,
                more = changed.changed() => if more.is_err() { return },
                () = tokio::time::sleep(web::HEARTBEAT) => {}
            }
        }
    });
    receiver
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_visitor_is_named_in_one_short_line() {
        assert_eq!(named("  Big\n model\u{7} "), "Big model");
        assert_eq!(named(" \n"), "Another program");
        assert_eq!(named(&"é".repeat(99)).chars().count(), NAME);
    }
}
