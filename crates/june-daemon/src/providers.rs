//! Provider presets and the tiny HTTP client June uses for local models.
//!
//! Only loopback OpenAI-compatible routes are reachable in this slice. Remote
//! presets are listed with `ready: false`: their keys live in the Keychain,
//! which the daemon does not read yet. No TLS client is linked.

use std::time::Duration;

use bytes::Bytes;
use http::{header::HOST, HeaderValue, Method, Request, StatusCode, Uri};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use june_llm::{Protocol, Usage};
use serde::Serialize;
use serde_json::Value;
use tokio::net::TcpStream;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DataSource {
    pub url: &'static str,
    pub checked: &'static str,
}

/// The facts the UI shows before a send.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Route {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: &'static str,
    pub host: String,
    pub leaves_device: bool,
    pub billing: &'static str,
    pub data_note: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_note_source: Option<DataSource>,
}

#[derive(Clone, Debug)]
pub struct Preset {
    pub route: Route,
    pub protocol: Protocol,
    pub base_url: String,
    pub needs_key: bool,
}

const CHECKED: &str = "2026-11-15";

fn local(id: &'static str, name: &'static str, host: &'static str) -> Route {
    Route {
        id,
        name,
        kind: "local",
        host: host.to_owned(),
        leaves_device: false,
        billing: "none (local)",
        data_note: "Runs on this Mac. Nothing is sent anywhere.",
        data_note_source: None,
    }
}

fn remote(
    id: &'static str,
    name: &'static str,
    host: &'static str,
    data_note: &'static str,
    url: &'static str,
    kind: &'static str,
) -> Route {
    Route {
        id,
        name,
        kind,
        host: host.to_owned(),
        leaves_device: true,
        billing: "your API key",
        data_note,
        data_note_source: Some(DataSource {
            url,
            checked: CHECKED,
        }),
    }
}

/// The reference presets, with Ollama relocated when `OLLAMA_HOST` names
/// another loopback address.
pub fn presets(ollama_url: Option<&str>) -> Vec<Preset> {
    let mut ollama = Preset {
        route: local("ollama", "Ollama (this Mac)", "localhost:11434"),
        protocol: Protocol::OpenAiCompatible,
        base_url: "http://localhost:11434/v1".to_owned(),
        needs_key: false,
    };
    if let Some(base_url) = ollama_url {
        if let Some(host) = host_of(base_url) {
            ollama.route.host = host;
            ollama.base_url = base_url.to_owned();
        }
    }
    vec![
        ollama,
        Preset {
            route: local("lm-studio", "LM Studio (this Mac)", "localhost:1234"),
            protocol: Protocol::OpenAiCompatible,
            base_url: "http://localhost:1234/v1".to_owned(),
            needs_key: false,
        },
        Preset {
            route: remote(
                "openai",
                "OpenAI",
                "api.openai.com",
                "OpenAI says API data is not used to train its models, and keeps abuse-monitoring logs for up to 30 days.",
                "https://developers.openai.com/api/docs/guides/your-data",
                "api-key",
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://api.openai.com/v1".to_owned(),
            needs_key: true,
        },
        Preset {
            route: remote(
                "anthropic",
                "Anthropic",
                "api.anthropic.com",
                "Anthropic says API inputs and outputs are not used for training by default and are deleted within 30 days, with exceptions such as policy enforcement.",
                "https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data",
                "api-key",
            ),
            protocol: Protocol::Anthropic,
            base_url: "https://api.anthropic.com/v1".to_owned(),
            needs_key: true,
        },
        Preset {
            route: remote(
                "mistral",
                "Mistral",
                "api.mistral.ai",
                "Mistral's terms rule out training unless you opt in or leave an opt-in-by-default product on; check the training toggle in its Admin panel. Retention is not stated.",
                "https://legal.mistral.ai/terms/commercial-terms-of-service",
                "api-key",
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://api.mistral.ai/v1".to_owned(),
            needs_key: true,
        },
        Preset {
            route: remote(
                "openrouter",
                "OpenRouter",
                "openrouter.ai",
                "OpenRouter says it does not train on your inputs, but forwards each request to a provider whose own logging and training policy applies; its privacy settings can exclude providers that train.",
                "https://openrouter.ai/docs/features/privacy-and-logging",
                "api-key",
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://openrouter.ai/api/v1".to_owned(),
            needs_key: true,
        },
        Preset {
            route: remote(
                "opencode-zen",
                "OpenCode Zen",
                "opencode.ai",
                "OpenCode says training and retention vary by model: most providers keep nothing and do not train, but some retain data and may train on it.",
                "https://opencode.ai/docs/zen",
                "gateway",
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://opencode.ai/inference/openai/v1".to_owned(),
            needs_key: true,
        },
    ]
}

/// `OLLAMA_HOST` ("127.0.0.1:11500" or "http://localhost:11500") is honoured
/// only for loopback hosts: a local route must stay on this Mac, or its label
/// would lie.
pub fn ollama_from_env(value: Option<&str>) -> Option<String> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    let (scheme, rest) = if let Some(rest) = raw.strip_prefix("http://") {
        ("http", rest)
    } else if let Some(rest) = raw.strip_prefix("https://") {
        ("https", rest)
    } else {
        ("http", raw)
    };
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(rest)
        .rsplit('@')
        .next()
        .unwrap_or(rest);
    let (hostname, port) = split_authority(authority)?;
    if !matches!(hostname.as_str(), "127.0.0.1" | "localhost" | "[::1]") {
        return None;
    }
    let host = display_host(&hostname, port, scheme == "https");
    Some(format!("{scheme}://{host}/v1"))
}

fn host_of(url: &str) -> Option<String> {
    let (scheme, rest) = if let Some(rest) = url.strip_prefix("http://") {
        ("http", rest)
    } else if let Some(rest) = url.strip_prefix("https://") {
        ("https", rest)
    } else {
        return None;
    };
    let authority = rest.split('/').next().unwrap_or(rest);
    let (hostname, port) = split_authority(authority)?;
    Some(display_host(&hostname, port, scheme == "https"))
}

fn split_authority(authority: &str) -> Option<(String, Option<u16>)> {
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let hostname = format!("[{}]", &rest[..end]);
        let after = &rest[end + 1..];
        let port = match after.strip_prefix(':') {
            Some(port) => Some(port.parse().ok()?),
            None if after.is_empty() => None,
            None => return None,
        };
        return Some((hostname, port));
    }
    match authority.rsplit_once(':') {
        Some((host, port)) => Some((host.to_ascii_lowercase(), Some(port.parse().ok()?))),
        None => Some((authority.to_ascii_lowercase(), None)),
    }
}

fn display_host(hostname: &str, port: Option<u16>, https: bool) -> String {
    match port {
        Some(port) if port != if https { 443 } else { 80 } => format!("{hostname}:{port}"),
        _ => hostname.to_owned(),
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProviderInfo<'a> {
    route: &'a Route,
    needs_key: bool,
    ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    running: Option<bool>,
}

/// All routes, with the two local ones probed together and remotes marked
/// unready because no key store is connected yet.
pub async fn provider_infos(http: &HttpClient, ollama_url: Option<&str>) -> Vec<Value> {
    let presets = presets(ollama_url);
    let local: Vec<&Preset> = presets
        .iter()
        .filter(|preset| preset.route.kind == "local")
        .collect();
    let running =
        futures_util::future::join_all(local.iter().map(|preset| answers(http, &preset.base_url)))
            .await;

    presets
        .iter()
        .map(|preset| {
            let info = if preset.route.kind == "local" {
                let running = local
                    .iter()
                    .position(|candidate| candidate.route.id == preset.route.id)
                    .and_then(|index| running.get(index).copied())
                    .unwrap_or(false);
                ProviderInfo {
                    route: &preset.route,
                    needs_key: false,
                    ready: running,
                    running: Some(running),
                }
            } else {
                ProviderInfo {
                    route: &preset.route,
                    needs_key: preset.needs_key,
                    ready: false,
                    running: None,
                }
            };
            serde_json::to_value(info).expect("provider info serializes")
        })
        .collect()
}

/// A closed port fails in a millisecond; the timeout covers a hung one.
async fn answers(http: &HttpClient, base_url: &str) -> bool {
    let url = format!("{base_url}/models");
    match tokio::time::timeout(Duration::from_millis(800), http.get(&url)).await {
        Ok(Ok(response)) => response.status.is_success(),
        _ => false,
    }
}

#[derive(Clone, Debug)]
pub struct LocalProvider {
    pub route: Route,
    pub base_url: String,
    pub protocol: Protocol,
}

impl LocalProvider {
    pub fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.base_url.trim_end_matches('/'))
    }

    /// Sorted model ids; any failure reads as an empty list, matching the UI.
    pub async fn list_models(&self, http: &HttpClient) -> Vec<String> {
        let Ok(response) = http.get(&self.endpoint("/models")).await else {
            return Vec::new();
        };
        if !response.status.is_success() {
            return Vec::new();
        }
        let Ok(bytes) = crate::web::read_all(response.body, 16 * 1024 * 1024).await else {
            return Vec::new();
        };
        let Ok(payload) = serde_json::from_slice::<Value>(&bytes) else {
            return Vec::new();
        };
        let mut models: Vec<String> = payload["data"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|model| model["id"].as_str().map(str::to_owned))
            .collect();
        models.sort();
        models
    }

    /// Start a streamed completion. The caller consumes the response body as SSE.
    /// Local routes send no credentials.
    pub async fn chat(
        &self,
        http: &HttpClient,
        request: &june_llm::Request,
    ) -> Result<HttpResponse, String> {
        let wire = june_llm::encode(self.protocol, request);
        http.post_json(&self.endpoint(wire.path), wire.body, &wire.headers)
            .await
    }
}

pub struct HttpResponse {
    pub status: StatusCode,
    pub body: Incoming,
}

impl HttpResponse {
    /// Pull a readable message out of an error body.
    pub async fn error_message(self, host: &str, max: usize) -> String {
        let status = self.status.as_u16();
        let body = crate::web::read_all(self.body, max)
            .await
            .unwrap_or_default();
        let text = String::from_utf8_lossy(&body);
        let bounded = |message: &str| message.chars().take(500).collect::<String>();
        if let Ok(json) = serde_json::from_str::<Value>(&text) {
            if let Some(message) = json["error"].as_str() {
                return bounded(message);
            }
            if let Some(message) = json["error"]["message"].as_str() {
                return bounded(message);
            }
            if let Some(message) = json["message"].as_str() {
                return bounded(message);
            }
        }
        let text = bounded(&text);
        if text.is_empty() {
            format!("{host} answered {status}")
        } else {
            text
        }
    }
}

/// A loopback HTTP/1.1 client. No TLS: remote routes are not reachable here.
#[derive(Clone, Default)]
pub struct HttpClient;

impl HttpClient {
    pub async fn get(&self, url: &str) -> Result<HttpResponse, String> {
        self.request(Method::GET, url, None, &[]).await
    }

    pub async fn post_json(
        &self,
        url: &str,
        body: Vec<u8>,
        headers: &[(&'static str, String)],
    ) -> Result<HttpResponse, String> {
        self.request(Method::POST, url, Some(Bytes::from(body)), headers)
            .await
    }

    async fn request(
        &self,
        method: Method,
        url: &str,
        body: Option<Bytes>,
        headers: &[(&'static str, String)],
    ) -> Result<HttpResponse, String> {
        let uri: Uri = url
            .parse()
            .map_err(|error| format!("invalid URL: {error}"))?;
        if uri.scheme_str() != Some("http") {
            return Err("only http is available for local providers".to_owned());
        }
        let authority = uri
            .authority()
            .ok_or_else(|| "the URL has no host".to_owned())?;
        let host = authority
            .host()
            .trim_start_matches('[')
            .trim_end_matches(']');
        let port = authority.port_u16().unwrap_or(80);
        let stream = TcpStream::connect((host, port))
            .await
            .map_err(|error| error.to_string())?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|error| error.to_string())?;
        tokio::spawn(async move {
            let _ = connection.await;
        });

        // Origin-form on the wire: a direct connection must not send the
        // absolute URL as the request target (some servers bind it as the path
        // and answer 404). The Host header already names the authority.
        let target: Uri = uri
            .path_and_query()
            .map(|path| path.as_str())
            .unwrap_or("/")
            .parse()
            .map_err(|error| format!("invalid path: {error}"))?;
        let mut builder = Request::builder().method(method).uri(target);
        builder = builder.header(
            HOST,
            HeaderValue::from_str(authority.as_str()).map_err(|error| error.to_string())?,
        );
        if body.is_some() {
            builder = builder.header(
                http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
        for (name, value) in headers {
            builder = builder.header(
                *name,
                HeaderValue::from_str(value).map_err(|error| error.to_string())?,
            );
        }
        let request = builder
            .body(Full::new(body.unwrap_or_default()))
            .map_err(|error| error.to_string())?;
        let response = sender
            .send_request(request)
            .await
            .map_err(|error| error.to_string())?;
        let status = response.status();
        Ok(HttpResponse {
            status,
            body: response.into_body(),
        })
    }
}

/// The `usage` frame's optional keys, so the UI sees only what was reported.
pub fn usage_json(usage: Usage) -> Value {
    let mut object = serde_json::Map::new();
    if let Some(input) = usage.input_tokens {
        object.insert("inputTokens".to_owned(), Value::from(input));
    }
    if let Some(output) = usage.output_tokens {
        object.insert("outputTokens".to_owned(), Value::from(output));
    }
    Value::Object(object)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn probes_a_loopback_model_list() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let read = socket.read(&mut buf).await.unwrap();
            let request = String::from_utf8_lossy(&buf[..read]).to_string();
            let body = "{\"data\":[{\"id\":\"m\"}]}";
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = socket.write_all(response.as_bytes()).await;
            request
        });
        let base = format!("http://127.0.0.1:{port}/v1");
        let infos = provider_infos(&HttpClient, Some(&base)).await;
        assert_eq!(infos[0]["route"]["id"], "ollama");
        assert_eq!(infos[0]["running"], true);
        // Origin-form on the wire, with the authority in the Host header.
        let request = handle.await.unwrap();
        assert!(
            request.starts_with("GET /v1/models HTTP/1.1\r\n"),
            "{request}"
        );
        assert!(request.contains(&format!("host: 127.0.0.1:{port}\r\n")));
    }

    #[test]
    fn reads_loopback_ollama_hosts_with_or_without_a_scheme() {
        assert_eq!(
            ollama_from_env(Some("127.0.0.1:11500")).as_deref(),
            Some("http://127.0.0.1:11500/v1")
        );
        assert_eq!(
            ollama_from_env(Some("http://localhost:11500")).as_deref(),
            Some("http://localhost:11500/v1")
        );
        assert_eq!(
            ollama_from_env(Some("[::1]:11500")).as_deref(),
            Some("http://[::1]:11500/v1")
        );
        assert_eq!(
            ollama_from_env(Some("http://localhost/path")).as_deref(),
            Some("http://localhost/v1")
        );
    }

    #[test]
    fn refuses_ollama_hosts_that_are_not_on_this_mac() {
        assert_eq!(ollama_from_env(None), None);
        assert_eq!(ollama_from_env(Some("   ")), None);
        assert_eq!(ollama_from_env(Some("0.0.0.0:11434")), None);
        assert_eq!(ollama_from_env(Some("192.168.1.20:11434")), None);
        assert_eq!(ollama_from_env(Some("http://ollama.example.com")), None);
        assert_eq!(
            ollama_from_env(Some("http://localhost.evil.com:11434")),
            None
        );
    }

    #[test]
    fn relocates_the_ollama_route_and_keeps_its_facts() {
        let routes = presets(Some("http://127.0.0.1:11500/v1"));
        let ollama = &routes[0];
        assert_eq!(ollama.route.id, "ollama");
        assert_eq!(ollama.route.host, "127.0.0.1:11500");
        assert_eq!(ollama.base_url, "http://127.0.0.1:11500/v1");
        assert!(!ollama.route.leaves_device);
        assert!(!ollama.needs_key);
        assert!(presets(None)[0].route.host == "localhost:11434");
    }
}
