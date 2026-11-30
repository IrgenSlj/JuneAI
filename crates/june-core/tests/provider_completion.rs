use june_core::{ProviderProtocol, ReplyError, ReplyStream};
use serde_json::Value;

#[test]
fn provider_completion_contract() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../tests/fixtures/provider-completion.json"
    ))
    .expect("valid contract fixture");

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let protocol = match case["protocol"].as_str() {
            Some("openai") => ProviderProtocol::OpenAiCompatible,
            Some("anthropic") => ProviderProtocol::Anthropic,
            value => panic!("unknown protocol in fixture: {value:?}"),
        };
        let mut reply = ReplyStream::new(protocol);
        let mut visible = String::new();
        for data in case["data"].as_array().expect("event list") {
            let encoded;
            let data = match data.as_str() {
                Some(raw) => raw,
                None => {
                    encoded = data.to_string();
                    &encoded
                }
            };
            if let Some(text) = reply.push_data(data).expect("valid event") {
                visible.push_str(text);
            }
            if reply.is_stopped() {
                break;
            }
        }
        let expected = case["text"].as_str().expect("expected text");
        assert_eq!(visible, expected, "{name}");
        let result = reply.finish();
        if case["complete"].as_bool().expect("completion expectation") {
            assert_eq!(result.expect(name).text(), expected, "{name}");
        } else {
            assert_eq!(result, Err(ReplyError::Incomplete), "{name}");
        }
    }
}

#[test]
fn provider_error_prevents_completion_even_if_a_stop_follows() {
    let mut reply = ReplyStream::new(ProviderProtocol::OpenAiCompatible);
    reply
        .push_data(r#"{"choices":[{"delta":{"content":"partial"}}]}"#)
        .unwrap();
    let error = ReplyError::Provider("fixture failure".into());
    assert_eq!(
        reply.push_data(r#"{"error":{"message":"fixture failure"}}"#),
        Err(error.clone())
    );
    assert_eq!(reply.push_data("[DONE]"), Err(error.clone()));
    assert_eq!(reply.finish(), Err(error));
}

#[test]
fn completion_preserves_finish_reason_and_usage() {
    let mut reply = ReplyStream::new(ProviderProtocol::Anthropic);
    reply
        .push_data(r#"{"type":"message_start","message":{"usage":{"input_tokens":21}}}"#)
        .unwrap();
    reply.push_data(r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":5}}"#).unwrap();
    reply.push_data(r#"{"type":"message_stop"}"#).unwrap();
    let complete = reply.finish().unwrap();
    assert_eq!(complete.finish_reason(), Some("max_tokens"));
    assert_eq!(complete.usage().input_tokens, Some(21));
    assert_eq!(complete.usage().output_tokens, Some(5));
}
