use june_core::{
    BrokenAt, ReceiptDraft, VerifyResult, canonical_json, make_receipt, verify_receipts,
};
use serde_json::Value;

const NOVEMBER: &str = include_str!("../../../../tests/fixtures/receipts/valid/2026-11.jsonl");
const DECEMBER: &str = include_str!("../../../../tests/fixtures/receipts/valid/2026-12.jsonl");
const EDITED_NOVEMBER: &str =
    include_str!("../../../../tests/fixtures/receipts/invalid/2026-11.jsonl");
const EDITED_DECEMBER: &str =
    include_str!("../../../../tests/fixtures/receipts/invalid/2026-12.jsonl");

#[test]
fn canonical_json_matches_the_javascript_reference() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/canonical-json.json"
    ))
    .expect("valid canonical-json fixture");
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let input: Value =
            serde_json::from_str(case["json"].as_str().expect("input JSON")).expect("parse input");
        let expected = case["canonical"].as_str().expect("expected canonical text");
        assert_eq!(canonical_json(&input), expected, "{name}");
    }
}

#[test]
fn verifies_the_shared_receipt_chain() {
    let files = [
        ("receipts/2026-11.jsonl", NOVEMBER),
        ("receipts/2026-12.jsonl", DECEMBER),
    ];
    assert_eq!(
        verify_receipts(files),
        VerifyResult {
            ok: true,
            count: 4,
            broken_at: None,
        }
    );
}

#[test]
fn a_salted_line_continues_a_format_1_chain() {
    let last: Value = serde_json::from_str(DECEMBER.lines().last().unwrap()).unwrap();
    let draft = ReceiptDraft {
        kind: "send".into(),
        actor: "june".into(),
        targets: vec!["th_01JD3K9V2Q8XN4M6P0R7S5T1WB".into()],
        payload: serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
        meta: None,
    };
    let at = "2026-12-16T09:00:00.000Z";
    let line = make_receipt(&draft, &[1; 32], 5, at, last["hash"].as_str().unwrap()).line();
    let december = format!("{DECEMBER}{line}");
    let files = [
        ("receipts/2026-11.jsonl", NOVEMBER),
        ("receipts/2026-12.jsonl", december.as_str()),
    ];
    assert_eq!(verify_receipts(files).count, 5);
    assert!(DECEMBER.contains("payloadHash") && line.contains("payloadMac"));
}

#[test]
fn reads_months_in_path_order_regardless_of_input_order() {
    let files = [
        ("receipts/2026-12.jsonl", DECEMBER),
        ("receipts/2026-11.jsonl", NOVEMBER),
    ];
    assert_eq!(verify_receipts(files).count, 4);
}

#[test]
fn reports_the_first_edited_record() {
    let files = [
        ("receipts/2026-11.jsonl", EDITED_NOVEMBER),
        ("receipts/2026-12.jsonl", EDITED_DECEMBER),
    ];
    assert_eq!(
        verify_receipts(files),
        VerifyResult {
            ok: false,
            count: 3,
            broken_at: Some(BrokenAt {
                file: "receipts/2026-12.jsonl".into(),
                line: 1,
                reason: "content does not match its hash".into(),
            }),
        }
    );
}
