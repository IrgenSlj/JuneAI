//! Deciding a waiting change from the prompt.

use serde_json::json;

use super::{Console, answer};

/// The decision a line gives, as the change's number and whether it is
/// approved, or how to write one. `None` for a message to June.
pub(super) fn word(line: &str) -> Option<Result<(u64, bool), String>> {
    let mut words = line.split_whitespace();
    let command = words.next()?;
    let approved = match command {
        "/approve" => true,
        "/decline" => false,
        _ => return None,
    };
    let number = words.next().and_then(|word| word.parse().ok());
    let number = number.filter(|_| words.next().is_none());
    Some(match number {
        Some(outbox) => Ok((outbox, approved)),
        None => Err(format!("name the change: {command} 3")),
    })
}

impl Console {
    /// Sends the person's word on the change `outbox`, and says what came of
    /// it, and what goes to June next, if anything does.
    pub(super) async fn decide(&self, outbox: u64, approved: bool) -> (String, Option<String>) {
        let path = format!("/api/threads/{}/outbox/{outbox}", self.thread);
        let decided = async {
            answer(
                self.post_when_free(&path, json!({ "approved": approved }))
                    .await?,
            )
            .await
        };
        match decided.await {
            Ok(answer) => (
                june_protocol::decided(answer["outcome"].as_str().unwrap_or_default()),
                answer["next"].as_str().map(str::to_owned),
            ),
            Err(error) => (error, None),
        }
    }
}
