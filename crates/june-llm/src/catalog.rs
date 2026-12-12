//! The model catalog: which request lists a route's models, and how to read
//! the answer.
//!
//! Sans-I/O like the rest of the crate. The runtime sends the request, adds
//! the credential, and follows `ModelPage::next` for more pages.

use serde_json::Value;

use crate::anthropic;
use crate::types::{Failure, Protocol};

/// One listed model. Absent numbers mean the provider did not say.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: Option<String>,
    /// Input context window, in tokens.
    pub context_window: Option<u32>,
    /// Output cap, in tokens.
    pub max_output: Option<u32>,
}

/// One page of a listing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelPage {
    pub models: Vec<ModelInfo>,
    /// The cursor for the next page, when there is one and it is safe to put
    /// in a URL.
    pub next: Option<String>,
}

/// A listing request for the runtime to send under the route's base URL.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListRequest {
    pub path: String,
    pub headers: Vec<(&'static str, String)>,
}

/// The request that lists models; `after` is a cursor from a previous page.
///
/// A cursor is used only when it is made of `A-Za-z0-9._:-` and is 1 to 256
/// bytes long, which keeps provider text out of our URLs.
pub fn list_request(protocol: Protocol, after: Option<&str>) -> ListRequest {
    match protocol {
        Protocol::OpenAiCompatible => ListRequest {
            path: "/models".to_owned(),
            headers: Vec::new(),
        },
        Protocol::Anthropic => {
            let mut path = "/models?limit=1000".to_owned();
            if let Some(cursor) = after.filter(|cursor| safe_cursor(cursor)) {
                path.push_str("&after_id=");
                path.push_str(cursor);
            }
            ListRequest {
                path,
                headers: vec![("anthropic-version", anthropic::VERSION.to_owned())],
            }
        }
    }
}

/// Reads one page of a listing. Entries without a string `id` are skipped, and
/// so are retired models.
pub fn parse_models(protocol: Protocol, body: &[u8]) -> Result<ModelPage, Failure> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|_| Failure::Malformed("the model list was not JSON".to_owned()))?;
    let entries = value["data"]
        .as_array()
        .ok_or_else(|| Failure::Malformed("the model list had no data array".to_owned()))?;
    let anthropic = protocol == Protocol::Anthropic;
    let mut models = Vec::new();
    for entry in entries {
        let Some(id) = entry["id"].as_str() else {
            continue;
        };
        if !anthropic {
            models.push(ModelInfo {
                id: id.to_owned(),
                display_name: None,
                context_window: None,
                max_output: None,
            });
            continue;
        }
        if entry["lifecycle"].as_str() == Some("retired") {
            continue;
        }
        models.push(ModelInfo {
            id: id.to_owned(),
            display_name: entry["display_name"].as_str().map(str::to_owned),
            context_window: count(&entry["max_input_tokens"]),
            max_output: count(&entry["max_tokens"]),
        });
    }
    let next = if anthropic && value["has_more"].as_bool() == Some(true) {
        value["last_id"]
            .as_str()
            .filter(|cursor| safe_cursor(cursor))
            .map(str::to_owned)
    } else {
        None
    };
    Ok(ModelPage { models, next })
}

fn count(value: &Value) -> Option<u32> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .filter(|number| *number > 0)
}

fn safe_cursor(cursor: &str) -> bool {
    (1..=256).contains(&cursor.len())
        && cursor
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(protocol: Protocol, body: &str) -> Result<ModelPage, Failure> {
        parse_models(protocol, body.as_bytes())
    }

    #[test]
    fn openai_requests_and_ids_only() {
        let request = list_request(Protocol::OpenAiCompatible, Some("ignored"));
        assert_eq!(request.path, "/models");
        assert!(request.headers.is_empty());
        let page = parse(
            Protocol::OpenAiCompatible,
            r#"{"data":[{"id":"a","max_tokens":5},{"id":"b"},{"nope":1}],"has_more":true,"last_id":"b"}"#,
        )
        .unwrap();
        assert_eq!(page.next, None);
        let ids: Vec<&str> = page.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["a", "b"]);
        assert_eq!(page.models[0].max_output, None);
    }

    #[test]
    fn anthropic_request_carries_version_and_cursor() {
        let first = list_request(Protocol::Anthropic, None);
        assert_eq!(first.path, "/models?limit=1000");
        assert_eq!(
            first.headers,
            [("anthropic-version", anthropic::VERSION.to_owned())]
        );
        let next = list_request(Protocol::Anthropic, Some("model_1.x:y-z"));
        assert_eq!(next.path, "/models?limit=1000&after_id=model_1.x:y-z");
    }

    #[test]
    fn unsafe_cursors_are_not_used() {
        for cursor in ["", "a b", "a&b=c", "a/b", "é", &"a".repeat(257)] {
            assert_eq!(
                list_request(Protocol::Anthropic, Some(cursor)).path,
                "/models?limit=1000",
                "{cursor:?}"
            );
        }
        assert!(safe_cursor(&"a".repeat(256)));
        let body = r#"{"data":[],"has_more":true,"last_id":"a&b"}"#;
        assert_eq!(parse(Protocol::Anthropic, body).unwrap().next, None);
    }

    #[test]
    fn anthropic_next_needs_has_more() {
        let more = r#"{"data":[],"has_more":true,"last_id":"m2"}"#;
        assert_eq!(
            parse(Protocol::Anthropic, more).unwrap().next.as_deref(),
            Some("m2")
        );
        let done = r#"{"data":[],"has_more":false,"last_id":"m2"}"#;
        assert_eq!(parse(Protocol::Anthropic, done).unwrap().next, None);
        let missing = r#"{"data":[],"last_id":"m2"}"#;
        assert_eq!(parse(Protocol::Anthropic, missing).unwrap().next, None);
        let null = r#"{"data":[],"has_more":true,"last_id":null}"#;
        assert_eq!(parse(Protocol::Anthropic, null).unwrap().next, None);
    }

    #[test]
    fn anthropic_entries_skip_and_read() {
        let body = r#"{"data":[
            {"id":"m1","display_name":"Model One","max_input_tokens":200000,"max_tokens":64000,"lifecycle":"active"},
            {"display_name":"no id"},
            {"id":7},
            {"id":"old","lifecycle":"retired"},
            {"id":"m2","lifecycle":"deprecated"}
        ],"has_more":false}"#;
        let page = parse(Protocol::Anthropic, body).unwrap();
        assert_eq!(page.models.len(), 2);
        assert_eq!(
            page.models[0],
            ModelInfo {
                id: "m1".into(),
                display_name: Some("Model One".into()),
                context_window: Some(200_000),
                max_output: Some(64_000),
            }
        );
        assert_eq!(page.models[1].id, "m2");
        assert_eq!(page.models[1].display_name, None);
    }

    #[test]
    fn numbers_that_do_not_count_are_none() {
        let body = r#"{"data":[
            {"id":"a","max_input_tokens":null,"max_tokens":0},
            {"id":"b","max_input_tokens":4294967296,"max_tokens":-5},
            {"id":"c","max_input_tokens":"9","max_tokens":1.5},
            {"id":"d","max_input_tokens":4294967295}
        ]}"#;
        let page = parse(Protocol::Anthropic, body).unwrap();
        for model in &page.models[..3] {
            assert_eq!((model.context_window, model.max_output), (None, None));
        }
        assert_eq!(page.models[3].context_window, Some(u32::MAX));
    }

    #[test]
    fn malformed_bodies_fail() {
        for protocol in [Protocol::Anthropic, Protocol::OpenAiCompatible] {
            for body in ["not json", "{}", r#"{"data":{"id":"a"}}"#, "[]"] {
                assert!(
                    matches!(parse(protocol, body), Err(Failure::Malformed(_))),
                    "{body}"
                );
            }
        }
    }
}
