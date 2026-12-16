//! Verify the append-only receipt chain against bytes already on disk.
//!
//! The behaviour matches `createReceiptLog().verify()` in the retired
//! TypeScript reference (tag `workspace-final`, `packages/core/src/receipts.ts`)
//! and the shared fixtures in `tests/fixtures/receipts/`. One JSON object per line in
//! `receipts/YYYY-MM.jsonl`; each line carries the previous line's hash, so
//! editing, removing or reordering a line breaks the chain. The core only
//! reads bytes; the daemon owns the filesystem.
//!
//! A line binds its payload without holding it. Format 1 lines carry
//! `payloadHash`, an unsalted SHA-256, which anyone holding a guess at the
//! content can confirm. Lines written now carry `payloadMac`, an
//! HMAC-SHA-256 keyed by a salt kept apart from the log: with the salt the
//! payload can be checked, and once the salt is deleted nothing ties the
//! line to it. The hash covers whichever field a line has, so both formats
//! verify in one chain.

use crate::canonical::{canonical_json, hex, hmac_sha256, number_to_string, sha256_hex};
use serde::Serialize;
use serde_json::{Map, Value};

/// The `prev` value of the first receipt in a chain.
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// The result of walking a chain, shaped like the TypeScript `VerifyResult`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyResult {
    pub ok: bool,
    pub count: u64,
    /// The first line that fails, when `ok` is false.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broken_at: Option<BrokenAt>,
}

/// What to record, before the clock, sequence and previous hash are known.
#[derive(Clone, Debug, PartialEq)]
pub struct ReceiptDraft {
    pub kind: String,
    pub actor: String,
    pub targets: Vec<String>,
    /// Bound under a salt, then discarded; never written.
    pub payload: Value,
    /// Shape only: model, host, byte counts. Never message text.
    pub meta: Option<Map<String, Value>>,
}

/// One line of `receipts/YYYY-MM.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Receipt {
    pub seq: u64,
    pub at: String,
    pub kind: String,
    pub actor: String,
    pub targets: Vec<String>,
    pub payload_mac: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    pub prev: String,
    pub hash: String,
}

impl Receipt {
    /// The JSON line to append, including its newline.
    pub fn line(&self) -> String {
        let mut line = serde_json::to_string(self).expect("receipts serialize");
        line.push('\n');
        line
    }
}

/// Build the next receipt in a chain, binding its payload under `salt`.
/// The hash covers every other field, including the previous hash, so a
/// rewrite breaks verification.
pub fn make_receipt(
    draft: &ReceiptDraft,
    salt: &[u8; 32],
    seq: u64,
    at: &str,
    prev: &str,
) -> Receipt {
    let payload_mac = payload_mac(salt, &draft.payload);

    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Body<'a> {
        seq: u64,
        at: &'a str,
        kind: &'a str,
        actor: &'a str,
        targets: &'a [String],
        payload_mac: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        meta: Option<&'a Map<String, Value>>,
        prev: &'a str,
    }

    let body = Body {
        seq,
        at,
        kind: &draft.kind,
        actor: &draft.actor,
        targets: &draft.targets,
        payload_mac: &payload_mac,
        meta: draft.meta.as_ref(),
        prev,
    };
    let value = serde_json::to_value(&body).expect("receipt bodies serialize");
    let hash = sha256_hex(&canonical_json(&value));

    Receipt {
        seq,
        at: at.to_owned(),
        kind: draft.kind.clone(),
        actor: draft.actor.clone(),
        targets: draft.targets.clone(),
        payload_mac,
        meta: draft.meta.clone(),
        prev: prev.to_owned(),
        hash,
    }
}

/// The payload's binding under `salt`, as lowercase hex.
pub fn payload_mac(salt: &[u8; 32], payload: &Value) -> String {
    hex(&hmac_sha256(salt, canonical_json(payload).as_bytes()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BrokenAt {
    pub file: String,
    pub line: usize,
    pub reason: String,
}

/// Walk every line of every monthly receipt file in path order and check the
/// sequence, the backward link and the content hash. `files` may hold anything
/// under the vault; only `receipts/YYYY-MM.jsonl` paths are read.
pub fn verify_receipts<'a, I>(files: I) -> VerifyResult
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut receipts: Vec<(&str, &str)> = files
        .into_iter()
        .filter(|(path, _)| is_receipt_file(path))
        .collect();
    receipts.sort_by_key(|(left, _)| *left);

    let mut prev = GENESIS_HASH.to_owned();
    let mut seq: u64 = 0;

    for (file, contents) in receipts {
        for (index, line) in contents
            .split('\n')
            .filter(|line| !line.is_empty())
            .enumerate()
        {
            let line_number = index + 1;
            let value: Value = match serde_json::from_str(line) {
                Ok(value) => value,
                Err(_) => return broken(seq, file, line_number, "not JSON"),
            };
            // Destructuring a non-object in the reference yields no fields, so
            // a bare number or string fails the sequence check rather than the
            // parse check.
            let mut receipt = match value {
                Value::Object(map) => map,
                _ => Map::new(),
            };

            let expected_seq = seq.saturating_add(1);
            if !matches!(receipt.get("seq"), Some(Value::Number(found)) if found.as_f64() == Some(expected_seq as f64))
            {
                let reason = format!(
                    "expected seq {expected_seq}, found {}",
                    js_display(receipt.get("seq"))
                );
                return broken(seq, file, line_number, reason);
            }

            if !matches!(receipt.get("prev"), Some(Value::String(found)) if found == &prev) {
                return broken(seq, file, line_number, "does not link to the previous line");
            }

            let found_hash = receipt
                .get("hash")
                .and_then(Value::as_str)
                .map(str::to_owned);
            receipt.remove("hash");
            let expected_hash = sha256_hex(&canonical_json(&Value::Object(receipt)));
            if found_hash.as_deref() != Some(expected_hash.as_str()) {
                return broken(seq, file, line_number, "content does not match its hash");
            }

            prev = expected_hash;
            seq = expected_seq;
        }
    }

    VerifyResult {
        ok: true,
        count: seq,
        broken_at: None,
    }
}

/// Only monthly receipt logs participate, matching the reference filter.
pub fn is_receipt_file(path: &str) -> bool {
    let Some(name) = path.strip_prefix("receipts/") else {
        return false;
    };
    let Some(stem) = name.strip_suffix(".jsonl") else {
        return false;
    };
    let bytes = stem.as_bytes();
    bytes.len() == 7
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && bytes[5..].iter().all(u8::is_ascii_digit)
}

fn broken(count: u64, file: &str, line: usize, reason: impl Into<String>) -> VerifyResult {
    VerifyResult {
        ok: false,
        count,
        broken_at: Some(BrokenAt {
            file: file.to_owned(),
            line,
            reason: reason.into(),
        }),
    }
}

/// Render a found field the way a JavaScript template literal would, for
/// messages that must match the reference.
fn js_display(value: Option<&Value>) -> String {
    match value {
        None => "undefined".to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(number_to_string)
            .unwrap_or_else(|| number.to_string()),
        Some(Value::Bool(true)) => "true".to_owned(),
        Some(Value::Bool(false)) => "false".to_owned(),
        Some(Value::Null) => "null".to_owned(),
        Some(other) => canonical_json(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broken_line(result: VerifyResult) -> (String, usize, String) {
        let broken = result.broken_at.expect("a broken receipt");
        (broken.file, broken.line, broken.reason)
    }

    #[test]
    fn an_empty_chain_is_valid() {
        assert_eq!(
            verify_receipts(std::iter::empty()),
            VerifyResult {
                ok: true,
                count: 0,
                broken_at: None
            }
        );
    }

    #[test]
    fn ignores_files_that_are_not_monthly_receipts() {
        let files = [
            ("receipts/notes.txt", "anything"),
            ("receipts/2026-1.jsonl", "anything"),
            ("threads/2026/11/a.md", "anything"),
        ];
        assert_eq!(verify_receipts(files).count, 0);
    }

    #[test]
    fn reports_not_json_at_the_right_line() {
        let files = [("receipts/2026-11.jsonl", "not json\n")];
        assert_eq!(
            broken_line(verify_receipts(files)),
            ("receipts/2026-11.jsonl".into(), 1, "not JSON".into())
        );
    }

    #[test]
    fn reports_a_sequence_gap() {
        let files = [("receipts/2026-11.jsonl", "{\"seq\":2}\n")];
        assert_eq!(
            broken_line(verify_receipts(files)).2,
            "expected seq 1, found 2"
        );
    }

    #[test]
    fn reports_a_broken_link() {
        let line = "{\"seq\":1,\"prev\":\"deadbeef\",\"hash\":\"00\"}\n";
        let files = [("receipts/2026-11.jsonl", line)];
        assert_eq!(
            broken_line(verify_receipts(files)).2,
            "does not link to the previous line"
        );
    }

    #[test]
    fn reports_a_hash_mismatch() {
        let line = format!("{{\"seq\":1,\"prev\":\"{GENESIS_HASH}\",\"hash\":\"00\"}}\n");
        let files = [("receipts/2026-11.jsonl", line.as_str())];
        assert_eq!(
            broken_line(verify_receipts(files)).2,
            "content does not match its hash"
        );
    }

    #[test]
    fn writes_a_line_that_verifies_and_links() {
        let draft = ReceiptDraft {
            kind: "send".into(),
            actor: "june".into(),
            targets: vec!["th_1".into(), "th_1#m1".into()],
            payload: serde_json::json!({"model": "llama3", "messages": [{"role": "user", "content": "hi"}]}),
            meta: Some(
                [
                    ("route".to_owned(), Value::String("ollama".into())),
                    ("leavesDevice".to_owned(), Value::Bool(false)),
                    ("chars".to_owned(), Value::from(2)),
                ]
                .into_iter()
                .collect(),
            ),
        };
        let salt = [7; 32];
        let first = make_receipt(&draft, &salt, 1, "2026-11-02T10:00:00.000Z", GENESIS_HASH);
        let second = make_receipt(&draft, &salt, 2, "2026-11-02T10:01:00.000Z", &first.hash);
        let contents = format!("{}{}", first.line(), second.line());
        let files = [("receipts/2026-11.jsonl", contents.as_str())];
        assert_eq!(verify_receipts(files).count, 2);
        assert_eq!(first.payload_mac, payload_mac(&salt, &draft.payload));
        assert_ne!(first.payload_mac, payload_mac(&[8; 32], &draft.payload));
        assert!(!contents.contains(&sha256_hex(&canonical_json(&draft.payload))));
        assert!(!contents.contains("payloadHash"));
        assert!(!first.line().contains("\"hi\""));
        assert!(first.line().contains("\"leavesDevice\":false"));

        let without_meta = ReceiptDraft {
            meta: None,
            ..draft
        };
        let at = "2026-11-02T10:00:00.000Z";
        let line = make_receipt(&without_meta, &salt, 1, at, GENESIS_HASH).line();
        assert!(!line.contains("\"meta\""));
    }
}
