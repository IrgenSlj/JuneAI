//! Provider presets and the model routes built from them.
//!
//! Local routes (Ollama, LM Studio) are plain HTTP on loopback and send no
//! credentials. Remote routes are reachable over HTTPS with a key from the
//! secrets port. A key goes only to its preset's host: `check_key_binding`
//! refuses anything else before a request is built.

use std::future::{Future, poll_fn};
use std::io;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use http_body_util::BodyExt;
use june_llm::{Event, Failure, Message, ModelInfo, Protocol, StopReason, Usage};
use serde::Serialize;
use serde_json::Value;

use crate::net::{Credential, describe};
pub use crate::net::{HttpClient, HttpResponse};
use crate::opening::{self, Opener};
use crate::prices;
use crate::receipts::{self, Attempt};
use crate::route::{DataSource, OLLAMA_AWAY, Route, is_offered};
use crate::secrets::{Account, Secret, Secrets};

#[derive(Clone, Debug)]
pub struct Preset {
    pub route: Route,
    pub protocol: Protocol,
    pub base_url: String,
    pub needs_key: bool,
    /// The ways to start it when the person presses for it, if it runs here.
    pub openers: Vec<Opener>,
    /// Whether it tells how much a model holds, once that is in memory.
    pub tells_window: bool,
    /// The route on this computer that hands its requests on, if one does: it
    /// is asked at that one's address, and runs when that one does.
    pub through: Option<Route>,
}

impl Preset {
    /// The route on this computer that June asks whether it runs.
    fn here(&self) -> Option<&Route> {
        let own = self.route.is_local().then_some(&self.route);
        self.through.as_ref().or(own)
    }

    /// Where its server listens, as a socket takes it.
    pub(crate) fn address(&self) -> Option<String> {
        let (_, rest) = self.base_url.split_once("://")?;
        let (host, port) = split_authority(rest.split('/').next()?)?;
        Some(format!("{host}:{}", port.unwrap_or(80)))
    }
}

const CHECKED: &str = "2026-11-15";

/// Ollama itself says "unauthorized", and no more that a person can use.
const SIGNED_OUT: &str = "Ollama is not signed in, so its computers did not answer. In the Terminal, type ollama signin, then ask me again.";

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
        key_page: None,
    }
}

fn remote(
    id: &'static str,
    name: &'static str,
    host: &'static str,
    data_note: &'static str,
    url: &'static str,
    kind: &'static str,
    key_page: Option<&'static str>,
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
        key_page,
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
        openers: opening::ollama(ollama_url.is_some()),
        tells_window: true,
        through: None,
    };
    if let Some(base_url) = ollama_url
        && let Some(host) = host_of(base_url)
    {
        ollama.route.host = host;
        ollama.base_url = base_url.to_owned();
    }
    let away = Preset {
        route: Route {
            billing: "your Ollama account",
            data_note_source: Some(DataSource {
                url: "https://ollama.com/pricing",
                checked: "2026-12-30",
            }),
            ..remote(
                OLLAMA_AWAY,
                "Ollama's computers",
                "ollama.com",
                "Ollama says it keeps what you send only while it answers, and never trains on it. Its computers are mostly in the United States. Sign in to Ollama first: in the Terminal, type ollama signin",
                "",
                "sign-in",
                None,
            )
        },
        openers: Vec::new(),
        tells_window: false,
        through: Some(ollama.route.clone()),
        ..ollama.clone()
    };
    vec![
        ollama,
        Preset {
            route: local("lm-studio", "LM Studio (this Mac)", "localhost:1234"),
            protocol: Protocol::OpenAiCompatible,
            base_url: "http://localhost:1234/v1".to_owned(),
            needs_key: false,
            openers: Vec::new(),
            tells_window: false,
            through: None,
        },
        away,
        Preset {
            route: remote(
                "openai",
                "OpenAI",
                "api.openai.com",
                "OpenAI says API data is not used to train its models, and keeps abuse-monitoring logs for up to 30 days.",
                "https://developers.openai.com/api/docs/guides/your-data",
                "api-key",
                Some("https://platform.openai.com/api-keys"),
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://api.openai.com/v1".to_owned(),
            needs_key: true,
            openers: Vec::new(),
            tells_window: false,
            through: None,
        },
        Preset {
            route: remote(
                "anthropic",
                "Anthropic",
                "api.anthropic.com",
                "Anthropic says API inputs and outputs are not used for training by default and are deleted within 30 days, with exceptions such as policy enforcement.",
                "https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data",
                "api-key",
                Some("https://platform.claude.com/docs/en/get-api-key"),
            ),
            protocol: Protocol::Anthropic,
            base_url: "https://api.anthropic.com/v1".to_owned(),
            needs_key: true,
            openers: Vec::new(),
            tells_window: false,
            through: None,
        },
        Preset {
            route: remote(
                "mistral",
                "Mistral",
                "api.mistral.ai",
                "Mistral's terms rule out training unless you opt in or leave an opt-in-by-default product on; check the training toggle in its Admin panel. Retention is not stated.",
                "https://legal.mistral.ai/terms/commercial-terms-of-service",
                "api-key",
                Some("https://console.mistral.ai/api-keys"),
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://api.mistral.ai/v1".to_owned(),
            needs_key: true,
            openers: Vec::new(),
            tells_window: false,
            through: None,
        },
        Preset {
            route: remote(
                "openrouter",
                "OpenRouter",
                "openrouter.ai",
                "OpenRouter says it does not train on your inputs, but forwards each request to a provider whose own logging and training policy applies; its privacy settings can exclude providers that train.",
                "https://openrouter.ai/docs/features/privacy-and-logging",
                "api-key",
                None,
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://openrouter.ai/api/v1".to_owned(),
            needs_key: true,
            openers: Vec::new(),
            tells_window: false,
            through: None,
        },
        Preset {
            route: remote(
                "opencode-zen",
                "OpenCode Zen",
                "opencode.ai",
                "OpenCode says training and retention vary by model: most providers keep nothing and do not train, but some retain data and may train on it.",
                "https://opencode.ai/docs/zen",
                "gateway",
                None,
            ),
            protocol: Protocol::OpenAiCompatible,
            base_url: "https://opencode.ai/inference/openai/v1".to_owned(),
            needs_key: true,
            openers: Vec::new(),
            tells_window: false,
            through: None,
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
    let (https, rest) = match url.strip_prefix("http://") {
        Some(rest) => (false, rest),
        None => (true, url.strip_prefix("https://")?),
    };
    let authority = rest.split('/').next().unwrap_or(rest);
    let (hostname, port) = split_authority(authority)?;
    Some(display_host(&hostname, port, https))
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
    /// It does not run, and a press can start it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    can_open: bool,
    models: Vec<Offered>,
}

/// A model a task may use: one a local runtime has, or a remote one whose
/// price June knows.
#[derive(Clone, Serialize)]
struct Offered {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    price: Option<Value>,
}

/// Polls the futures together and returns their outputs in order.
async fn join_all<F: Future>(futures: impl IntoIterator<Item = F>) -> Vec<F::Output> {
    let mut futures: Vec<Pin<Box<F>>> = futures.into_iter().map(Box::pin).collect();
    let mut outputs: Vec<Option<F::Output>> = futures.iter().map(|_| None).collect();
    poll_fn(|cx| {
        for (future, output) in futures.iter_mut().zip(&mut outputs) {
            if output.is_none()
                && let Poll::Ready(value) = future.as_mut().poll(cx)
            {
                *output = Some(value);
            }
        }
        if outputs.iter().all(Option::is_some) {
            Poll::Ready(outputs.iter_mut().filter_map(Option::take).collect())
        } else {
            Poll::Pending
        }
    })
    .await
}

/// The state of `presets` and the models each offers: the local ones are
/// probed together and answer with theirs, and a remote one is ready when its
/// key is stored, or when the one here that hands its requests on runs; it is
/// not asked. A probe needs its receipt in `vault` first; without one nobody
/// asks the route, and `running` stays out.
pub async fn provider_infos(
    http: &HttpClient,
    presets: &[Preset],
    secrets: &Arc<dyn Secrets>,
    vault: Option<&Path>,
) -> Vec<Value> {
    // Two routes at one address are asked once.
    let mut asked: Vec<&Preset> = Vec::new();
    for preset in presets.iter().filter(|preset| preset.here().is_some()) {
        if asked.iter().all(|other| other.base_url != preset.base_url) {
            asked.push(preset);
        }
    }
    let admitted = match vault {
        Some(vault) => admit_probes(vault, &asked).await,
        None => false,
    };
    let probed = join_all(asked.iter().map(|preset| async move {
        match admitted {
            true => probe(http, preset).await,
            false => None,
        }
    }));
    let probed = probed.await;
    let answer = |preset: &Preset| {
        let mut both = asked.iter().zip(&probed);
        let found = both.find(|(other, _)| other.base_url == preset.base_url);
        found.and_then(|(_, models)| models.clone())
    };

    let mut infos = Vec::new();
    for preset in presets {
        let here = preset.here().is_some();
        let found = if here { answer(preset) } else { None };
        let ready = match here {
            true => found.is_some(),
            false => has_key(secrets, &preset.route).await,
        };
        let models = match preset.route.is_local() {
            true => found.unwrap_or_default(),
            false => prices::of(preset.route.id)
                .map(|model| Offered {
                    id: model.id().to_owned(),
                    price: Some(prices::json(model)),
                })
                .collect(),
        };
        let info = ProviderInfo {
            route: &preset.route,
            needs_key: preset.needs_key,
            ready,
            running: (here && admitted).then_some(ready),
            can_open: admitted && !ready && preset.openers.iter().any(Opener::can),
            models,
        };
        infos.push(serde_json::to_value(info).expect("provider info serializes"));
    }
    infos
}

async fn admit_probes(vault: &Path, presets: &[&Preset]) -> bool {
    let attempts: Vec<Attempt> = presets
        .iter()
        .filter_map(|preset| preset.here())
        .map(|route| Attempt {
            kind: "route.probe",
            route,
            path: PROBE_PATH,
        })
        .collect();
    let admitted = receipts::admit(vault, &attempts).await;
    if let Err(error) = &admitted {
        crate::note!("june: no local route was checked, its receipt failed: {error}");
    }
    admitted.is_ok()
}

/// A stored key makes a remote route ready; an error reads as not ready.
async fn has_key(secrets: &Arc<dyn Secrets>, route: &Route) -> bool {
    let Ok(account) = Account::for_route(route.id) else {
        return false;
    };
    let secrets = secrets.clone();
    matches!(
        tokio::task::spawn_blocking(move || secrets.contains(&account)).await,
        Ok(Ok(true))
    )
}

/// The longest model list read, in bytes.
const MAX_LIST: usize = 16 * 1024 * 1024;
/// Every local runtime answers this without loading a model.
const PROBE_PATH: &str = "/models";

/// How long a runtime on this computer may take over a short question. A
/// closed port fails in a millisecond, so only a hung one costs this much; on
/// a busy computer a good one has taken more than a second.
pub(crate) const LOCAL_ANSWER: Duration = Duration::from_secs(5);

/// The models of a local runtime; none when it does not answer.
async fn probe(http: &HttpClient, preset: &Preset) -> Option<Vec<Offered>> {
    let url = format!("{}{PROBE_PATH}", preset.base_url);
    let list = async {
        let response = http.get(&url, None).await.ok()?;
        if !response.status.is_success() {
            return None;
        }
        crate::web::read_all(response.body, MAX_LIST).await.ok()
    };
    let list = tokio::time::timeout(LOCAL_ANSWER, list).await;
    // One that answers with something else runs, and offers nothing.
    let page = june_llm::parse_models(preset.protocol, &list.ok()??);
    let models = page.map(|page| page.models).unwrap_or_default();
    let here = |model: &ModelInfo| is_offered(preset.route.id, &model.id);
    let offered = |model: ModelInfo| Offered {
        id: model.id,
        price: None,
    };
    Some(models.into_iter().filter(here).map(offered).collect())
}

/// Whether a preset's key may go to its base URL; the error is the refusal.
///
/// The base URL must be https and its host (with any non-default port) must be
/// the host the label shows.
pub fn check_key_binding(preset: &Preset) -> Result<(), String> {
    let refused = || {
        let host = host_of(&preset.base_url).unwrap_or_else(|| "that address".to_owned());
        format!("June will not send the {} key to {host}", preset.route.name)
    };
    if !preset.base_url.starts_with("https://") {
        return Err(refused());
    }
    match host_of(&preset.base_url) {
        Some(host) if host == preset.route.host => Ok(()),
        _ => Err(refused()),
    }
}

/// A route ready to send: its facts, where it lives, and its key if it takes one.
#[derive(Clone, Debug)]
pub struct Provider {
    pub route: Route,
    pub base_url: String,
    pub protocol: Protocol,
    pub key: Option<Secret>,
    /// The saved key's id: the account a remote task's scope records.
    pub key_id: Option<String>,
}

impl Provider {
    pub fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.base_url.trim_end_matches('/'))
    }

    fn credential(&self) -> Option<Credential> {
        self.key
            .as_ref()
            .and_then(|key| Credential::for_auth(june_llm::auth(self.protocol), key))
    }

    /// Provider text with every occurrence of the key, raw or JSON-escaped,
    /// replaced by `[key]`.
    pub fn redact(&self, text: &str) -> String {
        let Some(key) = &self.key else {
            return text.to_owned();
        };
        let raw = key.expose();
        let escaped = serde_json::to_string(raw)
            .map(|quoted| quoted[1..quoted.len() - 1].to_owned())
            .unwrap_or_default();
        let mut out = text.to_owned();
        if !escaped.is_empty() && escaped != raw {
            out = out.replace(&escaped, "[key]");
        }
        out.replace(raw, "[key]")
    }

    /// Models sorted by id. Follows `next` for at most 5 pages of 16 MiB each,
    /// stopping if a cursor repeats, all under one deadline (the client's list
    /// timeout). A provider's failure ends the listing with what was read so
    /// far. When the deadline passes before any page was read, the error names
    /// the host; when the provider refuses the key, it says so in the
    /// provider's words. Each page has a receipt in `vault` before it is asked
    /// for.
    pub async fn list_models(
        &self,
        http: &HttpClient,
        vault: &Path,
    ) -> Result<Vec<ModelInfo>, ListError> {
        const PAGES: usize = 5;
        let credential = self.credential();
        let deadline = tokio::time::Instant::now() + http.list_timeout();
        let mut models: Vec<ModelInfo> = Vec::new();
        let mut cursor: Option<String> = None;
        let mut used: Vec<String> = Vec::new();
        let mut pages = 0;
        let mut expired = false;
        for _ in 0..PAGES {
            let request = june_llm::list_request(self.protocol, cursor.as_deref());
            let attempt = Attempt {
                kind: "models.list",
                route: &self.route,
                path: &request.path,
            };
            // Outside the deadline, which would cut an append short.
            receipts::admit(vault, &[attempt])
                .await
                .map_err(ListError::Receipt)?;
            let fetched = tokio::time::timeout_at(deadline, async {
                let url = self.endpoint(&request.path);
                let sent = http.get_with(&url, &request.headers, credential.as_ref());
                let Ok(response) = sent.await else {
                    return Ok(None);
                };
                if response.status.is_success() {
                    let read = crate::web::read_all(response.body, MAX_LIST).await;
                    return Ok(read.ok());
                }
                let refused = matches!(response.status.as_u16(), 401 | 403);
                match refused && credential.is_some() && pages == 0 {
                    true => Err(response.error_message(&self.route.host, 1_000_000).await),
                    false => Ok(None),
                }
            })
            .await;
            let bytes = match fetched {
                Ok(Ok(Some(bytes))) => bytes,
                Ok(Ok(None)) => break,
                Ok(Err(why)) => {
                    return Err(ListError::Refused(self.redact(&format!(
                        "{} refused to list its models for this key: {why}",
                        self.route.name
                    ))));
                }
                Err(_) => {
                    expired = true;
                    break;
                }
            };
            let Ok(page) = june_llm::parse_models(self.protocol, &bytes) else {
                break;
            };
            pages += 1;
            models.extend(page.models);
            match page.next {
                Some(next) if !used.contains(&next) => {
                    used.push(next.clone());
                    cursor = Some(next);
                }
                _ => break,
            }
        }
        if expired && pages == 0 {
            return Err(ListError::Late(self.redact(&format!(
                "{} did not list its models within {}",
                self.route.host,
                describe(http.list_timeout())
            ))));
        }
        models.retain(|model| is_offered(self.route.id, &model.id));
        models.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(models)
    }

    /// Start a streamed completion. The caller consumes the response body as SSE.
    pub async fn chat(
        &self,
        http: &HttpClient,
        request: &june_llm::Request,
    ) -> Result<HttpResponse, String> {
        let wire = june_llm::encode(self.protocol, request);
        http.post_json(
            &self.endpoint(wire.path),
            wire.body,
            &wire.headers,
            self.credential().as_ref(),
        )
        .await
    }

    /// Sends `request` and reads its streamed reply to the end, handing each
    /// text delta and usage update to `observe`. When `stop` resolves it
    /// stops reading and returns what arrived, as aborted. A request that
    /// cannot be sent, an error status and a broken or idle stream end as a
    /// provider failure, with the key redacted.
    pub async fn complete(
        &self,
        http: &HttpClient,
        request: &june_llm::Request,
        stop: impl Future<Output = ()>,
        mut observe: impl AsyncFnMut(&Event),
    ) -> Message {
        let mut decoder = june_llm::decoder(self.protocol);
        let mut events = Vec::new();
        let read = async {
            let response = self.chat(http, request).await?;
            if self.route.is_signed_in() && response.status.as_u16() == 401 {
                return Err(SIGNED_OUT.to_owned());
            }
            if !response.status.is_success() {
                return Err(response.error_message(&self.route.host, 1_000_000).await);
            }
            let (idle, mut body) = (response.idle, response.body);
            while !matches!(events.last(), Some(Event::Done(_))) {
                let frame = match tokio::time::timeout(idle, body.frame()).await {
                    Err(_) => {
                        let idle = describe(idle);
                        return Err(format!(
                            "{} sent nothing for {idle}; no reply was saved",
                            self.route.host
                        ));
                    }
                    Ok(None) => break,
                    Ok(Some(Err(error))) => {
                        return Err(format!("connection to {} broke: {error}", self.route.host));
                    }
                    Ok(Some(Ok(frame))) => frame,
                };
                if let Some(data) = frame.data_ref() {
                    decoder.push(data, &mut events);
                    // Deltas are for clients; only the final message is kept.
                    for event in &events {
                        if matches!(event, Event::Text { .. } | Event::Usage(_)) {
                            observe(event).await;
                        }
                    }
                    events.retain(|event| matches!(event, Event::Done(_)));
                }
            }
            Ok(())
        };
        let read = tokio::select! {
            // A stop that came before sends nothing.
            biased;
            () = stop => None,
            read = read => Some(read),
        };
        match read {
            Some(Ok(())) => decoder.finish(&mut events),
            Some(Err(message)) => return failed(self.redact(&message)),
            None => decoder.abort(&mut events),
        }
        match events.pop() {
            Some(Event::Done(message)) => message,
            _ => failed("the stream ended without a message".into()),
        }
    }
}

/// Why a route's models could not be listed.
#[derive(Debug)]
pub enum ListError {
    /// The receipt could not be written, so nothing was sent.
    Receipt(io::Error),
    /// No page arrived in time; the message names the host.
    Late(String),
    /// The provider did not take the key, or not for this. Some give a key
    /// that may only chat the same status as a wrong one.
    Refused(String),
}

fn failed(message: String) -> Message {
    Message {
        parts: Vec::new(),
        stop: StopReason::Error,
        usage: Usage::default(),
        failure: Some(Failure::Provider(message)),
    }
}

/// The `usage` frame's optional keys, so the UI sees only what was reported.
pub fn usage_json(usage: Usage) -> Value {
    Value::Object(usage_fields(usage))
}

pub(crate) fn usage_fields(usage: Usage) -> serde_json::Map<String, Value> {
    let mut object = serde_json::Map::new();
    for (name, count) in [
        ("inputTokens", usage.input_tokens),
        ("outputTokens", usage.output_tokens),
        ("cacheReadTokens", usage.cache_read_tokens),
        ("cacheWriteTokens", usage.cache_write_tokens),
    ] {
        if let Some(count) = count {
            object.insert(name.to_owned(), Value::from(count));
        }
    }
    object
}
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn join_all_keeps_input_order_when_later_futures_finish_first() {
        let delays = [3, 0, 1];
        let outputs = join_all(
            delays
                .iter()
                .enumerate()
                .map(|(index, &yields)| async move {
                    for _ in 0..yields {
                        tokio::task::yield_now().await;
                    }
                    index
                }),
        )
        .await;
        assert_eq!(outputs, [0, 1, 2]);
        assert!(
            join_all(std::iter::empty::<std::future::Ready<()>>())
                .await
                .is_empty()
        );
    }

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
        let secrets: Arc<dyn Secrets> = Arc::new(crate::secrets::MemorySecrets::new());
        let vault = std::env::temp_dir().join(format!("june-probe-{}", crate::random::hex::<8>()));
        let presets = presets(Some(&base));
        let infos = provider_infos(&HttpClient::new(), &presets, &secrets, Some(&vault)).await;
        std::fs::remove_dir_all(&vault).unwrap();
        assert_eq!(infos[0]["route"]["id"], "ollama");
        assert_eq!(infos[0]["running"], true);
        assert_eq!(infos[0]["models"], serde_json::json!([{ "id": "m" }]));
        assert_eq!(infos[1]["models"], serde_json::json!([]), "nobody answers");
        // A provider's models come from June's own table: nobody is asked.
        let anthropic = infos.iter().find(|info| info["route"]["id"] == "anthropic");
        let models = anthropic.unwrap()["models"].as_array().unwrap();
        let haiku = models
            .iter()
            .find(|model| model["id"] == "claude-haiku-5-5");
        assert_eq!(haiku.unwrap()["price"]["input"], 100_000);
        let unpriced = infos
            .iter()
            .find(|info| info["route"]["id"] == "openrouter");
        assert_eq!(unpriced.unwrap()["models"], serde_json::json!([]));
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

    fn anthropic_with(base_url: &str) -> Preset {
        let mut preset = presets(None)
            .into_iter()
            .find(|preset| preset.route.id == "anthropic")
            .unwrap();
        preset.base_url = base_url.to_owned();
        preset
    }

    #[test]
    fn a_key_goes_only_to_its_own_https_host() {
        assert!(check_key_binding(&anthropic_with("https://api.anthropic.com/v1")).is_ok());
        assert!(check_key_binding(&anthropic_with("https://API.anthropic.com:443/v1")).is_ok());
        for bad in [
            "http://api.anthropic.com/v1",
            "https://evil.example/v1",
            "https://api.anthropic.com.evil.example/v1",
            "https://api.anthropic.com:8443/v1",
            "https://api.anthropic.com@evil.example/v1",
            "ftp://api.anthropic.com/v1",
        ] {
            let error = check_key_binding(&anthropic_with(bad)).unwrap_err();
            assert!(
                error.starts_with("June will not send the Anthropic key to"),
                "{bad}: {error}"
            );
        }
    }

    #[test]
    fn redaction_replaces_every_occurrence_of_the_key() {
        let provider = Provider {
            route: presets(None)[2].route.clone(),
            base_url: String::new(),
            protocol: Protocol::OpenAiCompatible,
            key: Some(Secret::parse("test-key-0123456789").unwrap()),
            key_id: None,
        };
        assert_eq!(
            provider.redact("bad test-key-0123456789 and test-key-0123456789!"),
            "bad [key] and [key]!"
        );
        let quoted = Provider {
            key: Some(Secret::parse(r#"ab"c\d"#).unwrap()),
            ..provider.clone()
        };
        assert_eq!(
            quoted.redact(r#"raw ab"c\d json {"m":"ab\"c\\d"}"#),
            r#"raw [key] json {"m":"[key]"}"#
        );
        let keyless = Provider {
            key: None,
            ..provider
        };
        assert_eq!(keyless.redact("unchanged"), "unchanged");
    }
}
