//! How much a model on this computer holds at once. Its runtime decides that
//! as it loads the model, by the memory it finds or by the person's setting,
//! and quietly drops the start of a longer request: June's own instructions.
//! So June asks before the first request of each task.

use std::path::Path;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::load::Load;
use crate::net::{HttpClient, HttpResponse};
use crate::providers::{LOCAL_ANSWER, Provider};
use crate::receipts::{self, Attempt};

const LOADED: &str = "/api/ps";
const LOAD: &str = "/api/generate";
const SIZES: &str = "/api/tags";
/// The longest answer read, in bytes.
const MAX: usize = 1024 * 1024;

/// The tokens `model` holds, loading it when it is not in memory: the first
/// request would do the same. The one June loaded before leaves the memory
/// first. None for a runtime that does not tell, and when `interrupt` turns on
/// first. Nothing is asked without a receipt in `vault`.
pub(crate) async fn window(
    http: &HttpClient,
    provider: &Provider,
    model: &str,
    vault: &Path,
    load: &Load,
    mut interrupt: watch::Receiver<bool>,
) -> Option<u32> {
    let base = base(provider)?;
    let now = list(http, provider, vault, LOADED).await?;
    // Another program at this address knows no such list, and is asked no more.
    now["models"].as_array()?;
    if let Some(window) = window_of(&now, model) {
        return Some(window);
    }
    if let Some(before) = load.before(base, model)
        && window_of(&now, &before).is_some()
    {
        release(http, provider, &before, vault).await?;
    }
    admit(vault, provider, "model.load", LOAD).await?;
    load.loaded(base, model);
    let loading = ask(http, base, json!({ "model": model }));
    tokio::select! {
        answer = tokio::time::timeout(http.idle_timeout(), loading) => answer.ok()??,
        _ = interrupt.wait_for(|on| *on) => return None,
    };
    window_of(&list(http, provider, vault, LOADED).await?, model)
}

/// The bytes of `model` on the disk, if its runtime tells.
pub(crate) async fn size(
    http: &HttpClient,
    provider: &Provider,
    model: &str,
    vault: &Path,
) -> Option<u64> {
    let all = list(http, provider, vault, SIZES).await?;
    listed(&all, model)?["size"].as_u64()
}

/// Has the runtime let go of the model that June loaded there, if any.
pub(crate) async fn free(http: &HttpClient, provider: &Provider, vault: &Path, load: &Load) {
    if let Some(hers) = base(provider).and_then(|base| load.take(base)) {
        release(http, provider, &hers, vault).await;
    }
}

async fn release(http: &HttpClient, provider: &Provider, model: &str, vault: &Path) -> Option<()> {
    admit(vault, provider, "model.free", LOAD).await?;
    let free = ask(
        http,
        base(provider)?,
        json!({ "model": model, "keep_alive": 0 }),
    );
    // One that stays leaves by itself some minutes after its last use.
    let _ = tokio::time::timeout(LOCAL_ANSWER, free).await;
    Some(())
}

/// The part of Ollama's address before the one that other programs share.
fn base(provider: &Provider) -> Option<&str> {
    provider.base_url.strip_suffix("/v1")
}

async fn list(http: &HttpClient, provider: &Provider, vault: &Path, path: &str) -> Option<Value> {
    admit(vault, provider, "route.probe", path).await?;
    let url = format!("{}{path}", base(provider)?);
    let answer = async { read(http.get(&url, None).await).await };
    tokio::time::timeout(LOCAL_ANSWER, answer).await.ok()?
}

async fn ask(http: &HttpClient, base: &str, body: Value) -> Option<Value> {
    let url = format!("{base}{LOAD}");
    let sent = http.post_json(&url, body.to_string().into(), &[], None);
    read(sent.await).await
}

async fn admit(vault: &Path, provider: &Provider, kind: &'static str, path: &str) -> Option<()> {
    let attempt = Attempt {
        kind,
        route: &provider.route,
        path,
    };
    receipts::admit(vault, &[attempt]).await.ok()
}

async fn read(sent: Result<HttpResponse, String>) -> Option<Value> {
    let response = sent.ok()?;
    if !response.status.is_success() {
        return None;
    }
    let bytes = crate::web::read_all(response.body, MAX).await.ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// What the `list` of loaded models says that `model` holds.
fn window_of(list: &Value, model: &str) -> Option<u32> {
    u32::try_from(listed(list, model)?["context_length"].as_u64()?).ok()
}

/// What `list` says of `model`. A name without a tag stands for the tag it
/// takes by default.
fn listed<'a>(list: &'a Value, model: &str) -> Option<&'a Value> {
    let latest = format!("{model}:latest");
    let mut models = list["models"].as_array()?.iter();
    models.find(|held| held["name"] == model || held["name"] == latest.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loaded_model_is_found_with_and_without_its_tag() {
        let list = json!({ "models": [
            { "name": "qwen3:8b", "context_length": 32_768 },
            { "name": "small:latest", "context_length": 4_096 },
            { "name": "old:1b" },
        ]});
        assert_eq!(window_of(&list, "qwen3:8b"), Some(32_768));
        assert_eq!(window_of(&list, "small"), Some(4_096));
        assert_eq!(
            window_of(&list, "old:1b"),
            None,
            "an older Ollama does not tell"
        );
        assert_eq!(window_of(&list, "qwen3"), None);
        assert_eq!(window_of(&json!({ "data": [] }), "small"), None);
    }
}
