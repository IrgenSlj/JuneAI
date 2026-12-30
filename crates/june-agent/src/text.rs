//! The texts June writes into results of its own.

use serde_json::Value;

use crate::schema::{Problem, clean, escape_controls};

/// Not run: the reply was cut at the output limit.
pub const NOT_RUN_CUT: &str =
    "not run: your reply was cut off at the output limit; issue this call again";
/// Not run: the user stopped the run before the call started.
pub const NOT_RUN_ABORT: &str = "not run: the user stopped the run before this call started";
/// Aborted: the user stopped the run while the call was running.
pub const ABORTED: &str =
    "aborted: the user stopped the run while this call was running; it may have partly happened";
/// Interrupted: the call was dispatched and June stopped.
pub const INTERRUPTED: &str = "interrupted: June stopped while this call was running; its outcome is unknown and it was not run again";
/// Not run: June stopped before the call started.
pub const NOT_RUN_RESUME: &str = "not run: June stopped before this call started";
/// Stands in for a result body cleared to fit the context.
pub const CLEARED: &str =
    "cleared: June removed this result to save room; call the tool again if you need it";
/// Heads the first message a request keeps of a conversation past the limit.
pub const LEFT_OUT: &str = "(June: this conversation is longer than you can read, so its \
    earlier messages are not shown. If you need one, ask.)\n\n";
/// Heads that message instead where a summary stands for what is left out.
pub const SHORT: &str = "(June: this conversation is longer than you can read. Its earlier \
    messages are not shown; this is what was said in them, in short:\n";
/// Ends such a summary.
pub const SHORT_ENDS: &str = "\nIf you need more of them, ask.)\n\n";
/// Asks the model to summarise the replies and results above.
pub const SUMMARISE: &str = "June needs room in the context. Summarise the tool calls and \
    results above that no earlier summary covers, for your own later use: what you did, what \
    you found, and every exact value you still need, such as ids, numbers, names and paths. \
    Plain text; call no tools.";
/// Heads a summary in later requests.
pub const SUMMARY: &str = "June's summary of earlier tool calls; their full results stay in \
    the record, so call a tool again if you need one:\n";

const RECEIVED_MAX: usize = 1024;
const PROBLEMS_SHOWN: usize = 8;
const NAME_MAX: usize = 200;

fn cut_bytes(text: &str) -> String {
    if text.len() <= RECEIVED_MAX {
        return text.to_owned();
    }
    let mut end = RECEIVED_MAX;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Rejected: there is no tool with this name.
pub fn unknown_tool(name: &str, offered: &[&str]) -> String {
    let name = clean(name, NAME_MAX);
    let head = format!("There is no tool named \"{name}\". The tool did not run.");
    if offered.is_empty() {
        return format!("{head} No tools are offered.");
    }
    let list: Vec<String> = offered.iter().map(|n| format!("\"{n}\"")).collect();
    format!("{head} Tools offered: {}.", list.join(", "))
}

/// Rejected: the arguments are not valid JSON. `raw` is what the model sent.
pub fn malformed_arguments(name: &str, raw: &str) -> String {
    let name = clean(name, NAME_MAX);
    let head = match serde_json::from_str::<Value>(raw) {
        Err(error) => format!(
            "Arguments for tool \"{name}\" are not valid JSON: {error}. The tool did not run."
        ),
        Ok(_) => format!("Arguments for tool \"{name}\" are incomplete. The tool did not run."),
    };
    format!("{head}\nReceived: {}", cut_bytes(&escape_controls(raw)))
}

/// Rejected: the arguments do not fit the tool's schema.
///
/// The `Received:` line is the parsed arguments re-serialized as compact JSON,
/// with keys sorted and numbers normalized; it is not the model's raw text.
pub fn invalid_arguments(name: &str, problems: &[Problem], arguments: &Value) -> String {
    let name = clean(name, NAME_MAX);
    let mut text = format!("Invalid arguments for tool \"{name}\". The tool did not run.");
    for problem in problems.iter().take(PROBLEMS_SHOWN) {
        let path = if problem.path.is_empty() {
            "(root)".to_owned()
        } else {
            clean(&problem.path, NAME_MAX)
        };
        text.push_str(&format!("\n- {path}: {}", problem.message));
    }
    if problems.len() > PROBLEMS_SHOWN {
        text.push_str(&format!("\n- and {} more", problems.len() - PROBLEMS_SHOWN));
    }
    text.push_str(&format!(
        "\nReceived: {}",
        cut_bytes(&arguments.to_string())
    ));
    text
}
