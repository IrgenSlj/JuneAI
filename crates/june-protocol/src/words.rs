//! What came of a task, of the person's word on a held change and of a
//! failure of the computer, in words that are the same in every client.

/// What a client sends for the person once a search they allowed is done: June
/// then reads what it found.
pub const FROM_THE_WEB: &str = "Answer from what you found on the web.";

/// What a client sends for the person once they let one of their own tools ask an
/// address: June then makes the call again that waited for it.
pub const ASK_THERE: &str = "Yes, ask there, and answer the question.";

/// The words for the `outcome` a decision answers with.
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

/// How a task ended, in words, from the engine's outcome code.
pub fn ended(code: &str) -> String {
    let words = match code {
        "budget" => "Stopped: this task's limit is used up",
        "unmetered" => "Stopped: the model did not say how much it used",
        "oversized" => {
            "Stopped: this message and what June read for it are too long for this model"
        }
        "interrupted" => "Stopped before the end",
        "cut" => "The reply is cut: it reached the model's length limit",
        "model_failed" => "The model failed",
        "empty_answer" => "The model gave an empty answer twice. Ask in other words",
        "model_refused" => "The model refused",
        "tool_failed" => "A tool the task needs failed",
        "checks" => "A check did not pass",
        "missing" | "not_array" | "invalid" => "A result did not have the form the task needs",
        "empty_prompt" => "There was nothing to ask the model",
        "stale" => "Nothing was applied: it changed since June looked",
        "commit_refused" => "Refused: nothing was applied",
        "unsettled" => "June cannot tell whether this was applied: look before you ask again",
        _ => return format!("Ended: {code}"),
    };
    words.to_owned()
}

/// `told` without the numbers that the system gives its errors, as in "No such
/// file or directory (os error 2)": they tell a person nothing. A log keeps
/// them.
pub fn plainly(told: &str) -> String {
    const NUMBER: &str = " (os error ";
    let mut parts = told.split(NUMBER);
    let mut plain = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let digits = part.trim_start_matches('-');
        let rest = digits.trim_start_matches(|c: char| c.is_ascii_digit());
        match rest.strip_prefix(')') {
            Some(rest) if rest.len() + 1 < digits.len() => plain.push_str(rest),
            _ => plain.extend([NUMBER, part]),
        }
    }
    plain
}
