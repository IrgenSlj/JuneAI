//! Has Ollama fetch a model, because the person pressed for it and never
//! otherwise. The file comes from Ollama's own library to its own folder; June
//! only asks for it and tells how far it is. One at a time.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::task::AbortHandle;

use crate::net::HttpClient;
use crate::providers::Provider;
use crate::receipts::{self, Attempt};

const FETCH: &str = "/api/pull";
/// The longest line of news read, in bytes.
const MAX_LINE: usize = 64 * 1024;
const MAX_ERROR: usize = 64 * 1024;

/// The model that is fetched now, or was last.
#[derive(Default)]
pub(crate) struct Fetching(Arc<Mutex<Option<Fetch>>>);

struct Fetch {
    model: String,
    /// The bytes of the whole model, as June measured it.
    size: u64,
    news: News,
    /// Whether it is over: it is there, or why it is not.
    over: Option<Result<(), String>>,
    work: Option<AbortHandle>,
}

/// What Ollama has told of its work: for each part its bytes, and how many of
/// them are here.
#[derive(Default)]
struct News {
    parts: HashMap<String, (u64, u64)>,
    done: bool,
}

impl Fetching {
    /// Begins to fetch `model`, of `size` bytes. The same one twice is one
    /// fetch; the error names the other that goes on.
    pub(crate) fn begin(
        &self,
        http: HttpClient,
        provider: Provider,
        (model, size): (&str, u64),
        vault: &Path,
    ) -> Result<(), String> {
        let mut now = self.now();
        if let Some(fetch) = now.as_ref().filter(|fetch| fetch.over.is_none()) {
            return match fetch.model == model {
                true => Ok(()),
                false => Err(format!("I am still fetching {}.", fetch.model)),
            };
        }
        let (told, vault, asked) = (Arc::clone(&self.0), vault.to_owned(), model.to_owned());
        // It waits for `now`, so its news finds the fetch in its place.
        let work = tokio::spawn(async move {
            let over = run(&http, &provider, &asked, &vault, &told).await;
            if let Some(fetch) = lock(&told).as_mut() {
                fetch.over = Some(over);
            }
        });
        *now = Some(Fetch {
            model: model.to_owned(),
            size,
            news: News::default(),
            over: None,
            work: Some(work.abort_handle()),
        });
        Ok(())
    }

    /// Ends the fetch that goes on. Ollama keeps what is here, and goes on
    /// from there the next time.
    pub(crate) fn stop(&self) {
        let mut now = self.now();
        if let Some(work) = now.take_if(|fetch| fetch.over.is_none()) {
            work.work.inspect(AbortHandle::abort);
        }
    }

    /// How far it is, for the window; null when June fetched nothing.
    pub(crate) fn tell(&self) -> Value {
        let now = self.now();
        let Some(fetch) = now.as_ref() else {
            return Value::Null;
        };
        let (here, whole) = fetch.news.sum();
        let whole = whole.max(fetch.size);
        json!({
            "model": fetch.model,
            "here": here.min(whole),
            "size": whole,
            "there": matches!(fetch.over, Some(Ok(()))),
            "failed": fetch.over.as_ref().and_then(|over| over.as_ref().err()),
        })
    }

    fn now(&self) -> MutexGuard<'_, Option<Fetch>> {
        lock(&self.0)
    }
}

fn lock(now: &Mutex<Option<Fetch>>) -> MutexGuard<'_, Option<Fetch>> {
    now.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Asks for the model and reads the news until it ends. The error is told to
/// the person.
async fn run(
    http: &HttpClient,
    provider: &Provider,
    model: &str,
    vault: &Path,
    told: &Mutex<Option<Fetch>>,
) -> Result<(), String> {
    let base = provider.base_url.strip_suffix("/v1");
    let base = base.ok_or("This program cannot fetch a model for me.")?;
    let attempt = Attempt {
        kind: "model.fetch",
        route: &provider.route,
        path: FETCH,
    };
    receipts::admit(vault, &[attempt])
        .await
        .map_err(|error| format!("I could not write a receipt, so I fetched nothing: {error}"))?;
    let (url, body) = (format!("{base}{FETCH}"), json!({ "model": model }));
    let sent = http.post_json(&url, body.to_string().into(), &[], None);
    let response = sent.await.map_err(|why| broke(model, &why))?;
    if !response.status.is_success() {
        let why = response.error_message("Ollama", MAX_ERROR).await;
        return Err(broke(model, &why));
    }
    let (idle, mut body) = (response.idle, response.body);
    let mut line = Vec::new();
    loop {
        let frame = tokio::time::timeout(idle, body.frame()).await;
        let frame = frame.map_err(|_| broke(model, "Ollama says nothing more"))?;
        let Some(frame) = frame else { break };
        let frame = frame.map_err(|error| broke(model, &error.to_string()))?;
        for byte in frame.data_ref().into_iter().flatten() {
            if *byte != b'\n' {
                line.push(*byte);
                if line.len() > MAX_LINE {
                    return Err(broke(model, "Ollama's news is too long"));
                }
                continue;
            }
            hear(model, &std::mem::take(&mut line), told)?;
        }
    }
    hear(model, &line, told)?;
    let done = lock(told).as_ref().is_some_and(|fetch| fetch.news.done);
    let early = || broke(model, "Ollama stopped before the end");
    done.then_some(()).ok_or_else(early)
}

fn hear(model: &str, line: &[u8], told: &Mutex<Option<Fetch>>) -> Result<(), String> {
    match lock(told).as_mut() {
        Some(fetch) => fetch.news.hear(line).map_err(|why| broke(model, &why)),
        None => Ok(()),
    }
}

impl News {
    /// Takes in one line. The error is Ollama's.
    fn hear(&mut self, line: &[u8]) -> Result<(), String> {
        let Ok(said) = serde_json::from_slice::<Value>(line) else {
            return Ok(());
        };
        if let Some(why) = said["error"].as_str() {
            return Err(why.to_owned());
        }
        self.done |= said["status"] == "success";
        if let (Some(part), Some(size)) = (said["digest"].as_str(), said["total"].as_u64()) {
            let here = said["completed"].as_u64().unwrap_or(0);
            self.parts.insert(part.to_owned(), (here.min(size), size));
        }
        Ok(())
    }

    /// The bytes here, and those of all parts named so far.
    fn sum(&self) -> (u64, u64) {
        let mut parts = self.parts.values();
        parts
            .try_fold((0_u64, 0_u64), |(here, size), part| {
                Some((here.checked_add(part.0)?, size.checked_add(part.1)?))
            })
            .unwrap_or_default()
    }
}

/// What the person reads of a fetch that ended early.
fn broke(model: &str, why: &str) -> String {
    let why = why.trim_end_matches('.');
    if why.contains("no space left") {
        return format!("I could not fetch {model}: the disk is full.");
    }
    format!("I could not fetch {model}: {why}. Another try goes on from what is here.")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(lines: &[&str]) -> (News, Result<(), String>) {
        let mut news = News::default();
        let mut lines = lines.iter();
        let said = lines.try_for_each(|line| news.hear(line.as_bytes()));
        (news, said)
    }

    #[test]
    fn the_parts_add_up_and_a_later_word_on_one_replaces_the_first() {
        let (news, said) = heard(&[
            r#"{"status":"pulling manifest"}"#,
            r#"{"status":"pulling a","digest":"a","total":100}"#,
            r#"{"status":"pulling a","digest":"a","total":100,"completed":40}"#,
            r#"{"status":"pulling a","digest":"a","total":100,"completed":100}"#,
            r#"{"status":"pulling b","digest":"b","total":10,"completed":99}"#,
            "not JSON",
        ]);
        assert_eq!((news.sum(), news.done, said), ((110, 110), false, Ok(())));
        let (news, _) = heard(&[r#"{"status":"success"}"#]);
        assert!(news.done);
    }

    #[test]
    fn numbers_past_all_measure_do_not_stop_june() {
        let part = |name| {
            format!(
                r#"{{"digest":"{name}","total":{0},"completed":{0}}}"#,
                u64::MAX
            )
        };
        let (news, _) = heard(&[&part("a"), &part("b")]);
        assert_eq!(news.sum(), (0, 0));
    }

    #[test]
    fn a_full_disk_is_said_in_plain_words() {
        let (_, said) = heard(&[r#"{"error":"write /x/blobs: no space left on device"}"#]);
        let words = broke("a", &said.unwrap_err());
        assert_eq!(words, "I could not fetch a: the disk is full.");
        assert!(broke("a", "gone.").ends_with("a: gone. Another try goes on from what is here."));
    }
}
