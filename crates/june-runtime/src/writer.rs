//! The host side of an approved preview: the program that owns the target
//! applies the change, once.

use june_harness::task::{Approval, Commit};

/// The owner of what one tool's previews change.
///
/// `request` names one approved preview for good, also after a restart. A
/// writer that keeps it beside the change it made can tell later what became
/// of it, and must apply it only once.
pub trait Writer: Send + Sync {
    /// Applies the preview, only while its target is as it was previewed:
    /// the same revision, and the same session where the host has one.
    fn commit(&self, request: &str, approval: &Approval) -> Commit;

    /// What became of `request`, whose answer June never recorded. A writer
    /// that keeps no requests cannot tell.
    fn find(&self, _request: &str) -> Found {
        Found::Unknown
    }
}

/// What a writer knows of an earlier request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Found {
    /// It answered this.
    Answered(Commit),
    /// It never saw the request, so nothing was applied.
    Never,
    /// The change may have been applied.
    Unknown,
}
