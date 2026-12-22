//! What came of the person's word on a held change.

/// The words for the `outcome` a decision answers with, the same in every
/// client.
pub fn decided(outcome: &str) -> String {
    let words = match outcome {
        "complete" => "applied",
        "checks" => "applied, but a check did not pass",
        "declined" => "declined: nothing was changed",
        "stale" => "nothing was applied: it changed since June looked, so ask again",
        "commit_refused" => "refused: nothing was applied",
        "unsettled" => "June cannot tell whether this was applied: look before you ask again",
        other => return format!("ended: {other}"),
    };
    words.to_owned()
}
