//! Where a task's records become durable.

use std::io;

use june_harness::task::Record;

/// Makes records durable, one group per call: write them, then sync once.
/// After an error the group may or may not be found on reopening, and the
/// caller stops; a failed sync is never retried.
pub trait Journal {
    fn commit(&mut self, records: &[Record]) -> io::Result<()>;
}

/// A borrowed journal, so an owner keeps it across tasks.
impl<J: Journal + ?Sized> Journal for &mut J {
    fn commit(&mut self, records: &[Record]) -> io::Result<()> {
        (**self).commit(records)
    }
}

/// What a failed commit leaves for the next reader.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    /// The write failed: none of the group reached the journal.
    Lost,
    /// The sync failed after the write: the group reads back on reopening.
    Kept,
}

/// Picks the groups whose commit fails.
type Trigger = fn(&[Record]) -> bool;

/// A journal in memory for tests and replays, with an optional fault.
#[derive(Default)]
pub struct Memory {
    records: Vec<Record>,
    commits: usize,
    fault: Option<(Fault, Trigger)>,
}

impl Memory {
    pub fn new() -> Self {
        Self::default()
    }

    /// A journal whose commit fails with `fault` for every group `when`
    /// matches.
    pub fn failing(fault: Fault, when: Trigger) -> Self {
        Self {
            fault: Some((fault, when)),
            ..Self::default()
        }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// Successful commits; each stands for one sync.
    pub fn commits(&self) -> usize {
        self.commits
    }
}

impl Journal for Memory {
    fn commit(&mut self, records: &[Record]) -> io::Result<()> {
        if let Some((fault, when)) = self.fault
            && when(records)
        {
            if let Fault::Kept = fault {
                self.records.extend_from_slice(records);
            }
            return Err(io::Error::other("injected journal fault"));
        }
        self.records.extend_from_slice(records);
        self.commits += 1;
        Ok(())
    }
}
