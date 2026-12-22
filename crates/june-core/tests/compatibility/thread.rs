use june_core::{ThreadFormatError, parse_thread};
use serde_json::Value;

#[test]
fn reads_the_existing_vault_format() {
    let markdown = include_str!("../../../../tests/fixtures/legacy-thread.md");
    let expected: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/legacy-thread.json"
    ))
    .expect("valid contract fixture");
    let thread = parse_thread(markdown).expect("existing thread should open");
    assert_eq!(serde_json::to_value(thread).unwrap(), expected);
}

#[test]
fn rejects_malformed_threads_with_their_line_number() {
    assert_eq!(
        parse_thread("---\nid: invalid\n---"),
        Err(ThreadFormatError::InvalidFrontmatter { line: 2 })
    );
    assert_eq!(
        parse_thread("---\nid: \"x\"\ntitle: \"t\"\nsource: \"june\"\n---\n<!-- june:turn {} -->"),
        Err(ThreadFormatError::InvalidTurn { line: 6 })
    );
}
