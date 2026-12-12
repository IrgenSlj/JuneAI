//! The texts June writes into results of its own.

/// Rejected: the arguments are not valid JSON.
pub const MALFORMED: &str =
    "error: the arguments are not valid JSON; call the tool again with a JSON object";
/// Rejected: the arguments are valid JSON but not an object.
pub const NOT_AN_OBJECT: &str =
    "error: the arguments must be a JSON object; call the tool again with one";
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

/// Rejected: there is no tool with this name.
pub fn unknown_tool(name: &str) -> String {
    format!("error: there is no tool named `{name}`")
}
