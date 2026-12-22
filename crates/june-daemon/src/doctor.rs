//! `june doctor`: what June needs and whether it has it, in the terminal. It
//! reads the daemon's one list, [`crate::readiness`], and judges nothing.

use june_protocol::Endpoint;
use serde_json::{Value, json};

use crate::console::answer;
use crate::net::HttpClient;

/// The needs as the daemon at `at` tells them.
pub async fn ask(at: &Endpoint) -> Result<Vec<Value>, String> {
    let url = format!("http://127.0.0.1:{}/api/readiness", at.port);
    let headers = [("x-june-token", at.token.clone())];
    let body = json!({}).to_string().into_bytes();
    let http = HttpClient::new();
    let told = answer(http.post_json(&url, body, &headers, None).await?).await?;
    match told {
        Value::Array(needs) => Ok(needs),
        _ => Err("June answered with something else than a list".to_owned()),
    }
}

/// The needs in lines, and whether June can answer.
pub fn report(needs: &[Value]) -> (String, bool) {
    let mut lines = String::new();
    let mut well = true;
    let mut limited = false;
    for need in needs {
        let text = |key: &str| need[key].as_str().unwrap_or_default();
        let level = text("level");
        well &= level != "stopped";
        limited |= level == "limited";
        let line = format!(
            "{level:<8} {:<7} {} {}",
            text("id"),
            text("wrong"),
            text("repair")
        );
        lines.push_str(line.trim_end());
        lines.push('\n');
    }
    lines.push_str(match (well, limited) {
        (true, false) => "June can answer.",
        (true, true) => "June can answer, but not do everything it offers.",
        (false, _) => "June cannot answer yet.",
    });
    (lines, well)
}
