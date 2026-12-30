//! The receipts of the open conversation, read from the daemon while they
//! show.

use june_protocol::Endpoint;
use june_screen::receipts::Record;
use serde_json::{Value, json};

use super::{Drawer, Talk, Told};
use crate::link::http::{self, CallError};

/// What the receipts drawer holds.
#[derive(Debug, Default)]
pub struct Receipts {
    /// What the last reading gave, or why it gave nothing.
    pub read: Option<Result<Record, String>>,
    reading: bool,
    /// More has happened since the reading began.
    stale: bool,
}

impl Talk {
    /// The receipts, while they show in place of the conversation.
    pub fn receipts(&self) -> Option<&Receipts> {
        match &self.drawer {
            Some(Drawer::Receipts(receipts)) => Some(receipts),
            Some(Drawer::Cover(cover)) => Some(&cover.receipts),
            _ => None,
        }
    }

    pub fn open_receipts(&mut self) {
        self.drawer = Some(Drawer::Receipts(Receipts::default()));
        self.read_again();
    }

    /// Reads the open drawer's receipts once more, one reading at a time.
    pub(super) fn read_again(&mut self) {
        let (Some(receipts), Some(thread)) = (open(&mut self.drawer), &self.thread) else {
            return;
        };
        receipts.stale = receipts.reading;
        if receipts.reading {
            return;
        }
        receipts.reading = true;
        let (failed, thread) = (thread.clone(), thread.clone());
        let failed = move |why| Told::Receipts(failed, Err(why));
        self.line.run(failed, move |at, tell| {
            let record = fetch(at, &thread)?;
            tell(Told::Receipts(thread, Ok(record)));
            Ok(())
        });
    }

    pub(super) fn read(&mut self, thread: &str, read: Result<Record, String>) {
        let ours = self.thread.as_deref() == Some(thread);
        if ours && let Some(receipts) = open(&mut self.drawer) {
            receipts.read = Some(read);
            receipts.reading = false;
            if receipts.stale {
                self.read_again();
            }
        }
    }
}

/// The receipts that show, in their own drawer or behind the cover.
fn open(drawer: &mut Option<Drawer>) -> Option<&mut Receipts> {
    match drawer {
        Some(Drawer::Receipts(receipts)) => Some(receipts),
        Some(Drawer::Cover(cover)) => Some(&mut cover.receipts),
        _ => None,
    }
}

fn fetch(at: &Endpoint, thread: &str) -> Result<Record, CallError> {
    let (mut receipts, mut after) = (Vec::new(), 0);
    loop {
        let path = format!("/api/receipts?thread={thread}&after={after}");
        let Value::Array(page) = http::call(at, &path, None)? else {
            break;
        };
        let last = page.last().and_then(|receipt| receipt["seq"].as_u64());
        receipts.extend(page);
        match last {
            Some(last) if last > after => after = last,
            _ => break,
        }
    }
    let verified = http::call(at, "/api/receipts/verify", Some(&json!({})))?;
    Ok(Record::read(&receipts, &verified))
}
