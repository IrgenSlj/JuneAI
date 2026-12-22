//! The receipts drawer's words: where each request went, how many left the
//! computer, how long ago, and whether the record holds together.

use june_screen::receipts::{Record, age};
use serde_json::{Value, json};

const MINUTE: i64 = 60_000;
const HOUR: i64 = 60 * MINUTE;

fn sent(seq: u64, host: &str, leaves: Option<bool>, bytes: u64) -> Value {
    let mut receipt = json!({
        "seq": seq, "at": "2026-12-22T13:05:11.123Z", "kind": "send",
        "meta": {"host": host, "model": "m1", "bytes": bytes},
    });
    if let Some(leaves) = leaves {
        receipt["meta"]["leavesDevice"] = json!(leaves);
    }
    receipt
}

fn here(seq: u64) -> Value {
    sent(seq, "127.0.0.1:11434", Some(false), 812)
}

fn read(receipts: &[Value]) -> Record {
    Record::read(receipts, &json!({"ok": true, "count": 128}))
}

fn sum(receipts: &[Value]) -> String {
    read(receipts).sum
}

#[test]
fn the_sum_says_what_left_the_computer_and_where_it_went() {
    let away = |seq, host| sent(seq, host, Some(true), 5_321);
    assert_eq!(sum(&[]), "June has sent no request for this conversation");
    assert_eq!(sum(&[here(1)]), "The one request stayed on this computer");
    let all = sum(&[here(1), here(2)]);
    assert_eq!(all, "All 2 requests stayed on this computer");
    let one = sum(&[away(1, "api.one")]);
    assert_eq!(one, "The one request left this computer, to api.one");
    let some = sum(&[here(1), away(2, "api.one"), away(3, "api.one"), here(4)]);
    assert_eq!(some, "2 of 4 requests left this computer, to api.one");
    let hosts = ["api.one", "api.two", "api.one", "api.three"];
    let many: Vec<Value> = (1..).zip(hosts).map(|(n, host)| away(n, host)).collect();
    assert_eq!(
        sum(&many),
        "All 4 requests left this computer, to api.one, api.two and api.three"
    );
}

#[test]
fn a_request_that_does_not_say_where_it_ran_counts_as_gone() {
    let record = read(&[sent(1, "api.old", None, 42)]);
    assert_eq!(record.sum, "The one request left this computer, to api.old");
    assert!(record.lines[0].away);
}

#[test]
fn the_newest_request_comes_first_with_its_place_model_and_size() {
    let record = read(&[here(1), sent(2, "api.one", Some(true), 5_321)]);
    let lines: Vec<_> = record
        .lines
        .iter()
        .map(|line| (&line.to[..], line.away, &line.size[..], line.at))
        .collect();
    let at = 1_797_944_711_123;
    assert_eq!(
        lines,
        [
            ("api.one · m1", true, "5.3 kB", at),
            ("this computer · m1", false, "812 bytes", at),
        ]
    );
    let size = |bytes| read(&[sent(1, "h", None, bytes)]).lines[0].size.clone();
    assert_eq!([size(1), size(999)], ["1 byte", "999 bytes"]);
    assert_eq!([size(999_949), size(999_950)], ["999.9 kB", "1.0 MB"]);
}

#[test]
fn a_request_held_back_is_shown_and_did_not_leave() {
    let aborted = json!({
        "seq": 3, "at": "2026-12-22T13:05:12.000Z", "kind": "send-aborted",
        "meta": {"host": "api.one", "model": "m1", "preflightReceipt": 2},
    });
    let record = read(&[here(1), sent(2, "api.one", Some(true), 9), aborted]);
    assert_eq!(
        record.sum,
        "The one request stayed on this computer; 1 more was never sent"
    );
    assert_eq!(record.lines.len(), 2);
    assert_eq!(record.lines[0].to, "never sent · m1");
    assert!(!record.lines[0].away);
}

#[test]
fn a_receipt_for_something_else_is_no_request() {
    let other = json!({
        "seq": 1, "at": "2026-12-22T13:05:11.123Z", "kind": "memory-write",
        "meta": {"tokens": 1234},
    });
    let record = read(&[other]);
    assert_eq!(record.sum, "June has sent no request for this conversation");
    assert!(record.lines.is_empty());
}

#[test]
fn the_proof_says_no_more_than_the_chain_shows() {
    let whole = read(&[]).proof;
    assert!(whole.holds);
    assert_eq!(
        whole.words,
        "June's whole record holds together: 128 receipts, each tied to the one before"
    );
    let first = Record::read(&[], &json!({"ok": true, "count": 1})).proof;
    assert_eq!(first.words, "June's whole record holds together: 1 receipt");
    let broken = json!({"ok": false, "count": 6, "brokenAt": {
        "file": "receipts/2026-12.jsonl", "line": 7, "reason": "content does not match its hash",
    }});
    let proof = Record::read(&[], &broken).proof;
    assert!(!proof.holds);
    assert_eq!(
        proof.words,
        "June's record was changed or damaged at line 7 of receipts/2026-12.jsonl: \
         content does not match its hash"
    );
    // An answer that does not say is not taken for a yes.
    assert!(!Record::read(&[], &json!({})).proof.holds);
}

#[test]
fn an_age_is_short_and_knows_when_it_changes() {
    let at = 1_797_944_711_123;
    let after = |ms| {
        let (words, left) = age(at, at + ms);
        (words, left.as_millis() as i64)
    };
    let says = |words: &str, left| (words.to_owned(), left);
    assert_eq!(after(0), says("just now", MINUTE));
    assert_eq!(after(MINUTE - 1), says("just now", 1));
    assert_eq!(after(MINUTE), says("1 min ago", MINUTE));
    assert_eq!(after(HOUR - 1), says("59 min ago", 1));
    assert_eq!(after(HOUR + MINUTE), says("1 h ago", HOUR - MINUTE));
    assert_eq!(after(24 * HOUR), says("1 day ago", 24 * HOUR));
    assert_eq!(after(49 * HOUR), says("2 days ago", 23 * HOUR));
    // The clock was set back since.
    assert_eq!(after(-5 * MINUTE), says("just now", 6 * MINUTE));
}
