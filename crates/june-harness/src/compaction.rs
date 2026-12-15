//! Foreground history compaction at closed run boundaries.
//!
//! The caller reserves room for instructions, the task checkpoint and model
//! output before passing the history budget. It owns accounting and dispatch
//! for the one summary request.

use std::collections::BTreeSet;

use june_agent::Entry;

/// Origin assigned at ingestion by the host.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Origin {
    User,
    Host,
    External,
    Model,
}

/// Reference to an immutable, independently deletable source.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Evidence {
    pub id: String,
    pub origin: Origin,
}

/// A journal entry and the context cost and source references of its projection.
pub struct History<'a> {
    pub entry: &'a Entry,
    pub tokens: u32,
    pub evidence: &'a [Evidence],
}

/// Derived context. Only the harness sets its source references.
#[derive(Debug, Eq, PartialEq)]
pub struct Summary {
    text: String,
    tokens: u32,
    evidence: BTreeSet<Evidence>,
}

impl Summary {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn evidence(&self) -> &BTreeSet<Evidence> {
        &self.evidence
    }

    /// Once a source is deleted or no longer admissible, discard the projection.
    pub fn usable_with(&self, available: &BTreeSet<Evidence>) -> bool {
        self.evidence.is_subset(available)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompactError {
    InvalidBudget,
    NoClosedPrefixFits,
    StaleEvidence,
    InvalidSummary,
}

/// A ready-to-summarise prefix and the verbatim suffix that remains.
pub struct Compaction<'a> {
    pub prefix: &'a [History<'a>],
    pub recent: &'a [History<'a>],
    pub previous: Option<&'a Summary>,
    summary_limit: u32,
    evidence: BTreeSet<Evidence>,
}

impl Compaction<'_> {
    pub fn summary_limit(&self) -> u32 {
        self.summary_limit
    }

    /// Accepts derived text measured with the active profile's token estimator.
    /// References are carried by the plan, independent of the model's wording.
    pub fn finish(self, text: String, tokens: u32) -> Result<Summary, CompactError> {
        if text.trim().is_empty() || tokens == 0 || tokens > self.summary_limit {
            return Err(CompactError::InvalidSummary);
        }
        Ok(Summary {
            text,
            tokens,
            evidence: self.evidence,
        })
    }
}

/// Picks the smallest closed prefix that leaves room for the new summary.
/// With a previous summary, supply the verbatim history after its cut.
/// Check the same sources again before reuse.
pub fn plan<'a>(
    history: &'a [History<'a>],
    previous: Option<&'a Summary>,
    available_evidence: &BTreeSet<Evidence>,
    history_limit: u32,
    summary_limit: u32,
) -> Result<Option<Compaction<'a>>, CompactError> {
    if summary_limit == 0 || summary_limit >= history_limit {
        return Err(CompactError::InvalidBudget);
    }
    if previous.is_some_and(|summary| !summary.usable_with(available_evidence))
        || history
            .iter()
            .flat_map(|entry| entry.evidence)
            .any(|source| !available_evidence.contains(source))
    {
        return Err(CompactError::StaleEvidence);
    }
    let tokens: u64 = history.iter().map(|entry| u64::from(entry.tokens)).sum();
    let previous_tokens = previous.map_or(0, |summary| u64::from(summary.tokens));
    if tokens.saturating_add(previous_tokens) <= u64::from(history_limit) {
        return Ok(None);
    }
    let retain_limit = u64::from(history_limit - summary_limit);
    let mut remaining = tokens;
    for (index, entry) in history.iter().enumerate() {
        remaining -= u64::from(entry.tokens);
        if remaining <= retain_limit && matches!(entry.entry, Entry::End(_)) {
            if (tokens - remaining).saturating_add(previous_tokens) > retain_limit {
                return Err(CompactError::NoClosedPrefixFits);
            }
            let (prefix, recent) = history.split_at(index + 1);
            let mut evidence = previous.map_or_else(BTreeSet::new, |s| s.evidence.clone());
            evidence.extend(prefix.iter().flat_map(|entry| entry.evidence).cloned());
            return Ok(Some(Compaction {
                prefix,
                recent,
                previous,
                summary_limit,
                evidence,
            }));
        }
    }
    Err(CompactError::NoClosedPrefixFits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use june_agent::{Origin as InputOrigin, Outcome};

    #[test]
    fn keeps_an_open_run_and_carries_external_sources_through_repeated_compaction() {
        let source = Evidence {
            id: "event-1".into(),
            origin: Origin::External,
        };
        let sources = BTreeSet::from([source.clone()]);
        let user = Entry::User {
            text: "Brief".into(),
            origin: InputOrigin::Prompt,
        };
        let end = Entry::End(Outcome::Answered);
        let history = [
            History {
                entry: &user,
                tokens: 11,
                evidence: std::slice::from_ref(&source),
            },
            History {
                entry: &end,
                tokens: 0,
                evidence: &[],
            },
            History {
                entry: &user,
                tokens: 5,
                evidence: &[],
            },
        ];
        let compact = plan(&history, None, &sources, 15, 4).unwrap().unwrap();
        assert_eq!(compact.prefix.len(), 2);
        assert_eq!(compact.recent.len(), 1);
        let first = compact.finish("Earlier external event".into(), 4).unwrap();
        let next = [
            History {
                entry: &user,
                tokens: 5,
                evidence: &[],
            },
            History {
                entry: &end,
                tokens: 0,
                evidence: &[],
            },
            History {
                entry: &user,
                tokens: 4,
                evidence: &[],
            },
        ];
        let second = plan(&next, Some(&first), &sources, 12, 2)
            .unwrap()
            .unwrap()
            .finish("Later generated context".into(), 2)
            .unwrap();
        assert_eq!(second.evidence(), &sources);
        assert!(!second.usable_with(&BTreeSet::new()));
    }

    #[test]
    fn never_cuts_a_live_run_or_requests_a_summary_when_history_fits() {
        let dispatch = Entry::Dispatched {
            call_ids: vec!["call".into()],
        };
        let history = [History {
            entry: &dispatch,
            tokens: 20,
            evidence: &[],
        }];
        assert!(
            plan(&history, None, &BTreeSet::new(), 20, 4)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            plan(&history, None, &BTreeSet::new(), 19, 4),
            Err(CompactError::NoClosedPrefixFits)
        ));
    }
}
