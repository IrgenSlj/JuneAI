//! An agent profile: one way of working with June. It names the procedures
//! it runs, one style sentence, the sources it asks for and stricter
//! limits. Compilation meets it with the procedure and the host, so a
//! profile can take authority away and never add it.

use std::collections::BTreeSet;

use crate::node::spec::{Budget, Caveats};

/// Typed data for now: a file format waits until an editor needs one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Profile {
    /// Recorded in each task's scope, so history never crosses profiles.
    pub id: String,
    /// The procedures this profile runs; any other target is refused.
    pub targets: BTreeSet<String>,
    /// One sentence the model reads after the procedure's rules. It
    /// changes the prompt, never what the run may do.
    pub style: Option<String>,
    /// The sources asked for, such as one calendar; none asks for every
    /// source the host authorised.
    pub sources: Option<BTreeSet<String>>,
    /// Allowed tool names; none keeps the procedure's.
    pub tools: Option<BTreeSet<String>>,
    pub caveats: Caveats,
    pub budget: Budget,
}
