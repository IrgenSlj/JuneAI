//! The serving side of the tool protocol, for programs that call June's
//! tools: it reads one message and writes one answer, and does no I/O. It
//! speaks the stateless version, and with a program that greets first, as
//! older ones do, theirs.

use serde_json::{Value, json};

use super::{MAX_MESSAGE_BYTES, VERSION};

/// The versions that begin with a greeting, newest first.
const OLDER: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const MALFORMED: i32 = -32700;
const NO_REQUEST: i32 = -32600;
const NO_METHOD: i32 = -32601;
const WRONG_PARAMS: i32 = -32602;
const WRONG_VERSION: i32 = -32022;
/// June herself could not do it.
pub const REFUSED: i32 = -32000;

/// What a program asks for.
#[derive(Debug, PartialEq)]
pub enum Asked {
    /// What June offers here.
    Hello,
    Tools,
    Call {
        name: String,
        arguments: Value,
    },
    Ping,
}

/// A request that wants an answer.
#[derive(Debug, PartialEq)]
pub struct Heard {
    pub id: Value,
    pub asked: Asked,
    /// What the program calls itself.
    pub who: Option<String>,
}

/// One program's connection.
pub struct Server<'a> {
    name: &'a str,
    version: &'a str,
    /// The version of a program that greeted.
    older: Option<&'static str>,
}

impl<'a> Server<'a> {
    pub fn new(name: &'a str, version: &'a str) -> Self {
        Self {
            name,
            version,
            older: None,
        }
    }

    /// Reads one message: none where it wants no answer, and the answer
    /// itself where it asks for nothing June can do.
    pub fn read(&mut self, message: &[u8]) -> Option<Result<Heard, String>> {
        let refuse = |id: &Value, code, why: &str| Some(Err(self::refuse(id, code, why, None)));
        if message.len() > MAX_MESSAGE_BYTES {
            return refuse(&Value::Null, NO_REQUEST, "the message is too long");
        }
        let Ok(message) = serde_json::from_slice::<Value>(message) else {
            return refuse(&Value::Null, MALFORMED, "this is not JSON");
        };
        let id = &message["id"];
        let method = message["method"].as_str();
        let (true, Some(method)) = (message["jsonrpc"] == "2.0", method) else {
            return refuse(&Value::Null, NO_REQUEST, "this is no JSON-RPC request");
        };
        message.get("id")?;
        if !(id.is_string() || id.is_i64() || id.is_u64()) {
            return refuse(
                &Value::Null,
                NO_REQUEST,
                "`id` must be a string or a number",
            );
        }
        let params = &message["params"];
        let meta = |key: &str| &params["_meta"][format!("io.modelcontextprotocol/{key}")];
        if method == "initialize" {
            let wanted = params["protocolVersion"].as_str().unwrap_or_default();
            let known = OLDER.into_iter().find(|version| *version == wanted);
            self.older = Some(known.unwrap_or(OLDER[0]));
        } else if self.older.is_none() || !meta("protocolVersion").is_null() {
            let Some(version) = meta("protocolVersion").as_str() else {
                return refuse(id, WRONG_PARAMS, "`_meta` must name the protocol version");
            };
            if version != VERSION {
                let data = json!({ "supported": [VERSION], "requested": version });
                let why = "Unsupported protocol version";
                return Some(Err(self::refuse(id, WRONG_VERSION, why, Some(data))));
            }
            if !meta("clientCapabilities").is_object() {
                return refuse(id, WRONG_PARAMS, "`_meta` must name what the client can do");
            }
        }
        let asked = match method {
            "initialize" | "server/discover" => Asked::Hello,
            "ping" => Asked::Ping,
            "tools/list" => Asked::Tools,
            "tools/call" => {
                let arguments = params.get("arguments").cloned();
                let arguments = arguments.unwrap_or_else(|| json!({}));
                match params["name"].as_str() {
                    Some(name) if arguments.is_object() => Asked::Call {
                        name: name.to_owned(),
                        arguments,
                    },
                    _ => {
                        let why = "a call needs `name`, and `arguments` as an object";
                        return refuse(id, WRONG_PARAMS, why);
                    }
                }
            }
            _ => return refuse(id, NO_METHOD, "June does not know this method"),
        };
        let named = [&params["clientInfo"], meta("clientInfo")];
        let who = named.iter().find_map(|info| info["name"].as_str());
        Some(Ok(Heard {
            id: id.clone(),
            asked,
            who: who.map(str::to_owned),
        }))
    }

    /// The answer to a hello, with what the program should know first.
    pub fn hello(&self, id: &Value, instructions: &str) -> String {
        let capabilities = json!({ "tools": {} });
        let itself = json!({ "name": self.name, "version": self.version });
        answer(
            id,
            match self.older {
                Some(version) => json!({
                    "protocolVersion": version,
                    "capabilities": capabilities,
                    "serverInfo": itself,
                    "instructions": instructions,
                }),
                None => json!({
                    "resultType": "complete",
                    "supportedVersions": [VERSION],
                    "capabilities": capabilities,
                    "instructions": instructions,
                    "ttlMs": 0,
                    "cacheScope": "private",
                    "_meta": { "io.modelcontextprotocol/serverInfo": itself },
                }),
            },
        )
    }
}

/// The answer with the list of `tools`, which may be another one next time.
pub fn tools(id: &Value, tools: &Value) -> String {
    let list = json!({
        "resultType": "complete",
        "tools": tools,
        "ttlMs": 0,
        "cacheScope": "private",
    });
    answer(id, list)
}

/// The answer to a call: what the tool told, and whether it failed.
pub fn told(id: &Value, text: &str, is_error: bool) -> String {
    let content = json!([{ "type": "text", "text": text }]);
    let result = json!({
        "resultType": "complete",
        "content": content,
        "isError": is_error,
    });
    answer(id, result)
}

pub fn pong(id: &Value) -> String {
    answer(id, json!({}))
}

/// The answer to a request that June did not take.
pub fn refused(id: &Value, why: &str) -> String {
    refuse(id, REFUSED, why, None)
}

fn answer(id: &Value, result: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string()
}

fn refuse(id: &Value, code: i32, why: &str, data: Option<Value>) -> String {
    let mut error = json!({ "code": code, "message": why });
    if let Some(data) = data {
        error["data"] = data;
    }
    json!({ "jsonrpc": "2.0", "id": id, "error": error }).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn june() -> Server<'static> {
        Server::new("june", "1")
    }

    fn read(server: &mut Server<'_>, message: &Value) -> Option<Result<Heard, String>> {
        server.read(message.to_string().as_bytes())
    }

    fn meta(version: &str) -> Value {
        json!({
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": "Guest", "version": "2" },
        })
    }

    fn error(told: Option<Result<Heard, String>>) -> Value {
        let told = told.expect("an answer").expect_err("a refusal");
        assert!(!told.contains('\n'), "one line for each message");
        serde_json::from_str::<Value>(&told).unwrap()
    }

    #[test]
    fn an_id_is_a_whole_number_or_words() {
        let ping = |id: Value| json!({ "jsonrpc": "2.0", "id": id, "method": "initialize" });
        for id in [json!(-3), json!(3), json!(u64::MAX), json!("three")] {
            let heard = read(&mut june(), &ping(id.clone())).unwrap().unwrap();
            assert_eq!(heard.id, id);
        }
        for id in [json!(1.5), json!(null), json!([3])] {
            let told = error(read(&mut june(), &ping(id)));
            assert_eq!(told["error"]["code"], -32600);
        }
    }

    #[test]
    fn a_program_of_today_asks_without_a_greeting() {
        let mut server = june();
        let ask = |method: &str, more: Value| {
            let mut params = json!({ "_meta": meta(VERSION) });
            for (key, value) in more.as_object().unwrap() {
                params[key] = value.clone();
            }
            json!({ "jsonrpc": "2.0", "id": 7, "method": method, "params": params })
        };
        let hello = read(&mut server, &ask("server/discover", json!({})));
        let hello = hello.unwrap().unwrap();
        assert_eq!(hello.asked, Asked::Hello);
        assert_eq!(hello.who.as_deref(), Some("Guest"));
        let told: Value = serde_json::from_str(&server.hello(&hello.id, "Be kind.")).unwrap();
        assert_eq!(told["id"], 7);
        assert_eq!(told["result"]["supportedVersions"], json!([VERSION]));
        assert_eq!(told["result"]["instructions"], "Be kind.");

        let call = json!({ "name": "save_note", "arguments": { "title": "Fern" } });
        let call = read(&mut server, &ask("tools/call", call))
            .unwrap()
            .unwrap();
        let Asked::Call { name, arguments } = call.asked else {
            panic!("a call");
        };
        assert_eq!(
            (&name[..], &arguments["title"]),
            ("save_note", &json!("Fern"))
        );
        for wrong in [json!({}), json!({ "name": "x", "arguments": [1] })] {
            let told = error(read(&mut server, &ask("tools/call", wrong)));
            assert_eq!(
                (&told["id"], &told["error"]["code"]),
                (&json!(7), &json!(-32602))
            );
        }
        let told = error(read(&mut server, &ask("resources/list", json!({}))));
        assert_eq!(told["error"]["code"], -32601);
    }

    #[test]
    fn an_older_program_greets_first_and_then_needs_no_version() {
        let mut server = june();
        let list = json!({ "jsonrpc": "2.0", "id": "a", "method": "tools/list" });
        assert_eq!(error(read(&mut server, &list))["error"]["code"], -32602);
        for (wants, gets) in [("2025-06-18", "2025-06-18"), ("1999-01-01", "2025-11-25")] {
            let hello = json!({ "jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
                "protocolVersion": wants, "capabilities": {}, "clientInfo": { "name": "Old" } } });
            let hello = read(&mut server, &hello).unwrap().unwrap();
            assert_eq!(hello.who.as_deref(), Some("Old"));
            let told: Value = serde_json::from_str(&server.hello(&hello.id, "")).unwrap();
            assert_eq!(told["result"]["protocolVersion"], gets);
        }
        let done = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert_eq!(read(&mut server, &done), None, "a notice gets no answer");
        assert_eq!(
            read(&mut server, &list).unwrap().unwrap().asked,
            Asked::Tools
        );
        let ping = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" });
        assert_eq!(
            read(&mut server, &ping).unwrap().unwrap().asked,
            Asked::Ping
        );
    }

    #[test]
    fn what_june_cannot_read_is_told_and_does_nothing() {
        let mut server = june();
        let other = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list",
            "params": { "_meta": meta("1900-01-01") } });
        let told = error(read(&mut server, &other));
        assert_eq!(told["error"]["code"], -32022);
        assert_eq!(told["error"]["data"]["supported"], json!([VERSION]));
        assert_eq!(error(server.read(b"{"))["error"]["code"], -32700);
        let long = vec![b' '; MAX_MESSAGE_BYTES + 1];
        for no_request in [&b"[]"[..], b"{\"id\":1}", &long] {
            let told = error(server.read(no_request));
            assert_eq!(
                (&told["id"], &told["error"]["code"]),
                (&Value::Null, &json!(-32600))
            );
        }
        let id = json!({ "jsonrpc": "2.0", "id": null, "method": "ping" });
        assert_eq!(error(read(&mut server, &id))["error"]["code"], -32600);
    }
}
