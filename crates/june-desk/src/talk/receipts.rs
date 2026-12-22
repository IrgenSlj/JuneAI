//! The receipts of the open conversation, read from the daemon while they
//! show.

use june_protocol::Endpoint;
use june_screen::receipts::Record;
use serde_json::{Value, json};

use super::{Talk, Told};
use crate::link::http::{self, CallError};

/// What the receipts drawer holds.
#[derive(Debug, Default)]
pub struct Drawer {
    /// What the last reading gave, or why it gave nothing.
    pub read: Option<Result<Record, String>>,
    reading: bool,
    /// More has happened since the reading began.
    stale: bool,
}

impl Talk {
    /// The receipts, while they show in place of the conversation.
    pub fn receipts(&self) -> Option<&Drawer> {
        self.drawer.as_ref()
    }

    pub fn open_receipts(&mut self) {
        self.drawer = Some(Drawer::default());
        self.read_again();
    }

    pub fn close_receipts(&mut self) {
        self.drawer = None;
    }

    /// Reads the open drawer's receipts once more, one reading at a time.
    pub(super) fn read_again(&mut self) {
        let (Some(drawer), Some(thread)) = (&mut self.drawer, &self.thread) else {
            return;
        };
        drawer.stale = drawer.reading;
        if drawer.reading {
            return;
        }
        drawer.reading = true;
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
        if let Some(drawer) = self.drawer.as_mut().filter(|_| ours) {
            drawer.read = Some(read);
            drawer.reading = false;
            if drawer.stale {
                self.read_again();
            }
        }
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
