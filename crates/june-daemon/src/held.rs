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
    // The part of Ollama's address before the one that other programs share.
    let base = provider.base_url.strip_suffix("/v1")?;
    let loaded = async || {
        admit(vault, provider, "route.probe", LOADED).await?;
        let url = format!("{base}{LOADED}");
        let answer = async { read(http.get(&url, None).await).await };
        let answer = tokio::time::timeout(LOCAL_ANSWER, answer).await;
        answer.ok()?
    };
    let now = loaded().await?;
    // Another program at this address knows no such list, and is asked no more.
    now["models"].as_array()?;
    if let Some(window) = listed(&now, model) {
        return Some(window);
    }
    let url = format!("{base}{LOAD}");
    let ask = async |body: Value| {
        let sent = http.post_json(&url, body.to_string().into(), &[], None);
        read(sent.await).await
    };
    if let Some(before) = load.before(base, model)
        && listed(&now, &before).is_some()
    {
        admit(vault, provider, "model.free", LOAD).await?;
        let free = ask(json!({ "model": before, "keep_alive": 0 }));
        // One that stays leaves by itself some minutes after its last use.
        let _ = tokio::time::timeout(LOCAL_ANSWER, free).await;
    }
    admit(vault, provider, "model.load", LOAD).await?;
    load.loaded(base, model);
    let loading = ask(json!({ "model": model }));
    tokio::select! {
        answer = tokio::time::timeout(http.idle_timeout(), loading) => answer.ok()??,
        _ = interrupt.wait_for(|on| *on) => return None,
    };
    listed(&loaded().await?, model)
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

/// What the list of loaded models says of `model`. A name without a tag
/// stands for the tag it takes by default.
fn listed(list: &Value, model: &str) -> Option<u32> {
    let latest = format!("{model}:latest");
    let models = list["models"].as_array()?;
    let found = models
        .iter()
        .find(|held| held["name"] == model || held["name"] == latest.as_str())?;
    u32::try_from(found["context_length"].as_u64()?).ok()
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
        assert_eq!(listed(&list, "qwen3:8b"), Some(32_768));
        assert_eq!(listed(&list, "small"), Some(4_096));
        assert_eq!(
            listed(&list, "old:1b"),
            None,
            "an older Ollama does not tell"
        );
        assert_eq!(listed(&list, "qwen3"), None);
        assert_eq!(listed(&json!({ "data": [] }), "small"), None);
    }
}
