//! Sans-I/O client for the stateless MCP tool-list and tool-call methods.
//! Server output is external data. The runtime owns connection identity,
//! pagination limits, egress, live grants and any follow-up interaction.

pub mod server;

use june_agent::{ToolDef, ToolEffect};
use june_core::{canonical_json, sha256_hex};
use june_llm::ToolSpec;
use serde::Deserialize;
use serde_json::{Value, json};

pub const VERSION: &str = "2026-07-28";
/// The version asked of a server that wants a greeting first: the last one
/// that has it, which the servers of today speak.
const GREETED: &str = "2025-06-18";
/// Maximum size of one encoded message in either direction.
pub const MAX_MESSAGE_BYTES: usize = 256 * 1024;

/// Client identity comes from the composition root.
pub struct Client<'a> {
    pub name: &'a str,
    pub version: &'a str,
}

#[derive(Debug, Eq, PartialEq)]
pub enum McpError {
    MessageSize,
    Malformed,
    WrongId,
    Remote { code: i32 },
    InputRequired,
    UnsupportedResult,
    InvalidTool,
    InvalidArguments,
}

#[derive(Deserialize)]
struct Envelope {
    jsonrpc: String,
    id: Value,
    result: Option<Value>,
    error: Option<RpcError>,
}

#[derive(Deserialize)]
struct RpcError {
    code: i32,
    #[serde(rename = "message")]
    _message: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolPage {
    pub tools: Vec<CatalogTool>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogTool {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    #[serde(default)]
    pub annotations: Value,
    /// What the server says of the tool to those who know its names for it.
    #[serde(default, rename = "_meta")]
    pub meta: Value,
}

/// What a server of an older version answers to its greeting.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hello {
    pub protocol_version: String,
}

/// What a line from a server is, other than the reply June waits for.
#[derive(Debug, Eq, PartialEq)]
pub enum Aside {
    /// It says something and waits for nothing.
    Notice,
    /// It asks June something; this is the answer.
    Asks(String),
}

impl Aside {
    /// Reads `line`; none if it is a reply. June tells a server that she is
    /// there, and nothing else.
    pub fn read(line: &[u8]) -> Option<Self> {
        let line: Value = serde_json::from_slice(line).ok()?;
        let method = line["method"].as_str()?;
        let Some(id) = line.get("id") else {
            return Some(Self::Notice);
        };
        let answer = match method {
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            _ => {
                let error = json!({ "code": -32601, "message": "June answers no such request" });
                json!({ "jsonrpc": "2.0", "id": id, "error": error })
            }
        };
        Some(Self::Asks(answer.to_string()))
    }
}

/// A tool explicitly bound by local configuration to one authorized server.
pub struct BoundTool {
    server: String,
    remote_name: String,
    definition: ToolDef,
}

#[derive(Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ToolReply {
    /// External content blocks. The caller must attach source provenance.
    #[serde(default)]
    pub content: Vec<Value>,
    pub structured_content: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
}

/// A JSON-RPC request and its response decoder. One active ID per transport.
pub struct Request<T> {
    id: u64,
    server: String,
    body: String,
    result: std::marker::PhantomData<T>,
}

impl<T: serde::de::DeserializeOwned> Request<T> {
    pub fn server(&self) -> &str {
        &self.server
    }

    pub fn body(&self) -> &str {
        &self.body
    }

    pub fn decode(&self, bytes: &[u8]) -> Result<T, McpError> {
        if bytes.len() > MAX_MESSAGE_BYTES {
            return Err(McpError::MessageSize);
        }
        let reply: Envelope = serde_json::from_slice(bytes).map_err(|_| McpError::Malformed)?;
        if reply.jsonrpc != "2.0" {
            return Err(McpError::Malformed);
        }
        if reply.id.as_u64() != Some(self.id) {
            return Err(McpError::WrongId);
        }
        let result = match (reply.result, reply.error) {
            (Some(result), None) => result,
            (None, Some(error)) => return Err(McpError::Remote { code: error.code }),
            _ => return Err(McpError::Malformed),
        };
        let fields = result.as_object().ok_or(McpError::Malformed)?;
        match fields.get("resultType") {
            None => {}
            Some(Value::String(kind)) if kind == "complete" => {}
            Some(Value::String(kind)) if kind == "input_required" => {
                return Err(McpError::InputRequired);
            }
            Some(_) => return Err(McpError::UnsupportedResult),
        }
        serde_json::from_value(result).map_err(|_| McpError::Malformed)
    }
}

impl Client<'_> {
    /// The greeting that a server of an older version waits for. Once it is
    /// answered, June sends [`Client::GREETED`].
    pub fn greet(&self, server: &str, id: u64) -> Result<Request<Hello>, McpError> {
        let me = json!({ "name": self.name, "version": self.version });
        let params = json!({
            "protocolVersion": GREETED,
            "capabilities": {},
            "clientInfo": me,
        });
        self.request(server, id, "initialize", params)
    }

    /// The word that ends the greeting; nothing answers it.
    pub const GREETED: &'static str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;

    pub fn list(
        &self,
        server: &str,
        id: u64,
        cursor: Option<&str>,
    ) -> Result<Request<ToolPage>, McpError> {
        let params = cursor.map_or_else(|| json!({}), |cursor| json!({ "cursor": cursor }));
        self.request(server, id, "tools/list", params)
    }

    pub fn call(
        &self,
        id: u64,
        tool: &BoundTool,
        arguments: Value,
    ) -> Result<Request<ToolReply>, McpError> {
        if !tool.definition.schema().check(&arguments).is_empty() {
            return Err(McpError::InvalidArguments);
        }
        self.request(
            tool.server(),
            id,
            "tools/call",
            json!({
                "name": tool.remote_name,
                "arguments": arguments,
            }),
        )
    }

    fn request<T>(
        &self,
        server: &str,
        id: u64,
        method: &str,
        mut params: Value,
    ) -> Result<Request<T>, McpError> {
        if server.is_empty() || id > (1u64 << 53) - 1 {
            return Err(McpError::Malformed);
        }
        params["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion": VERSION,
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": self.name, "version": self.version },
        });
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        })
        .to_string();
        if body.len() > MAX_MESSAGE_BYTES {
            return Err(McpError::MessageSize);
        }
        Ok(Request {
            id,
            server: server.into(),
            body,
            result: std::marker::PhantomData,
        })
    }
}

impl CatalogTool {
    /// What configuration pins for this tool's input schema: the SHA-256 of
    /// its canonical JSON, so key order and spacing do not change it.
    pub fn schema_hash(&self) -> String {
        sha256_hex(&canonical_json(&self.input_schema))
    }

    /// Whether the server says that the tool only reads. Only the person can
    /// decide to believe it.
    pub fn says_read_only(&self) -> bool {
        self.annotations["readOnlyHint"] == true
    }

    /// Only caller-reviewed aliases, descriptions and effect declarations are
    /// advertised, with the input schema [`closed`]. The host should pin the reviewed schema before binding.
    pub fn bind(
        self,
        server: &str,
        alias: &str,
        description: &str,
        effects: Vec<ToolEffect>,
    ) -> Result<BoundTool, McpError> {
        if server.is_empty()
            || self.name.is_empty()
            || self.name.len() > 128
            || !self
                .name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
            || alias.is_empty()
            || alias.len() > 64
            || !alias
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err(McpError::InvalidTool);
        }
        let definition = ToolDef::new(
            ToolSpec {
                name: alias.into(),
                description: description.into(),
                parameters: closed(self.input_schema),
            },
            effects,
        )
        .map_err(|_| McpError::InvalidTool)?;
        Ok(BoundTool {
            server: server.into(),
            remote_name: self.name,
            definition,
        })
    }
}

/// `schema` as June offers it: an object takes only what it names, unless the
/// server says otherwise, and the limits that June does not check are left to
/// the server, which checks what it gets.
fn closed(mut schema: Value) -> Value {
    const LEFT_OUT: [&str; 6] = [
        "pattern",
        "multipleOf",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "$id",
    ];
    let Some(map) = schema.as_object_mut() else {
        return schema;
    };
    map.retain(|word, _| !LEFT_OUT.contains(&&word[..]));
    if map.get("type").is_some_and(|kind| kind == "object") {
        let more = map.entry("additionalProperties").or_insert(json!(false));
        if *more == json!(true) {
            *more = json!(false);
        }
    }
    for (word, inner) in map {
        *inner = match (&word[..], inner.take()) {
            ("properties", Value::Object(named)) => {
                let named = named.into_iter().map(|(name, it)| (name, closed(it)));
                Value::Object(named.collect())
            }
            ("anyOf" | "oneOf" | "allOf", Value::Array(all)) => {
                Value::Array(all.into_iter().map(closed).collect())
            }
            ("items" | "additionalProperties" | "not", inner) => closed(inner),
            (_, other) => other,
        };
    }
    schema
}

impl BoundTool {
    /// Local configured server ID. The runtime routes only to its pinned transport.
    pub fn server(&self) -> &str {
        &self.server
    }

    pub fn definition(&self) -> &ToolDef {
        &self.definition
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_binds_and_calls_a_tool_through_the_modern_wire_contract() {
        let client = Client {
            name: "fixture",
            version: "1",
        };
        let list = client.list("fixture-agenda", 1, Some("page")).unwrap();
        let payload: Value = serde_json::from_str(list.body()).unwrap();
        assert_eq!(payload["method"], "tools/list");
        assert_eq!(payload["params"]["cursor"], "page");
        assert_eq!(
            payload["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"],
            VERSION
        );
        assert_eq!(
            payload["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"],
            json!({})
        );
        let mut page = list
            .decode(
                br#"{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete",
          "tools":[{"name":"read","description":"external","annotations":{"readOnlyHint":true},
          "inputSchema":{"type":"object","additionalProperties":false}}],"nextCursor":"more"}}"#,
            )
            .unwrap();
        assert_eq!(page.next_cursor.as_deref(), Some("more"));
        let reordered: CatalogTool = serde_json::from_str(
            r#"{"name":"read","inputSchema":{"additionalProperties":false, "type":"object"}}"#,
        )
        .unwrap();
        assert_eq!(page.tools[0].schema_hash(), reordered.schema_hash());
        assert_ne!(
            page.tools[0].schema_hash(),
            CatalogTool {
                input_schema: json!({"type":"object"}),
                ..reordered
            }
            .schema_hash()
        );
        let tool = page
            .tools
            .remove(0)
            .bind("fixture-agenda", "agenda_read", "Read agenda", vec![])
            .unwrap();
        assert_eq!(tool.server(), "fixture-agenda");
        assert!(!tool.definition().read_only());
        assert_eq!(tool.definition().spec().description, "Read agenda");
        assert!(matches!(
            client.call(2, &tool, json!({"extra": true})),
            Err(McpError::InvalidArguments)
        ));
        let call = client.call(2, &tool, json!({})).unwrap();
        assert_eq!(call.server(), list.server());
        let payload: Value = serde_json::from_str(call.body()).unwrap();
        assert_eq!(payload["params"]["name"], "read");
        let result = call
            .decode(
                br#"{"jsonrpc":"2.0","id":2,"result":{"resultType":"complete",
          "content":[],"structuredContent":{"count":2}}}"#,
            )
            .unwrap();
        assert_eq!(result.structured_content, Some(json!({"count":2})));
        assert_eq!(
            call.decode(br#"{"jsonrpc":"2.0","id":3,"result":{"content":[]}}"#),
            Err(McpError::WrongId)
        );
        assert_eq!(
            call.decode(br#"{"jsonrpc":"2.0","id":2,"result":{"resultType":"input_required"}}"#),
            Err(McpError::InputRequired)
        );
    }
}
