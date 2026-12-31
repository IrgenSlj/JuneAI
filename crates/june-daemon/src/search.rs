//! Searches the web for the person, once they have said yes to the words that
//! go. June asks two places that need no account: Wikipedia, and Marginalia,
//! an open-source search engine with an index of its own. Each request leaves
//! a receipt before it goes and carries the words and nothing else. What comes
//! back is other people's text: a model may answer from it, and in the turn
//! that reads it no other tool is there.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use june_core::ReceiptDraft;
use serde_json::{Map, Value, json};

use crate::added::plain;
use crate::net::HttpClient;
use crate::receipts;

/// Whom June asks, as the person reads it.
pub(crate) const WHOM: &str = "Wikipedia and Marginalia";

/// June names herself and nobody who uses her.
const AGENT: &str = concat!(
    "June/",
    env!("CARGO_PKG_VERSION"),
    " (a personal assistant)"
);
/// The key that Marginalia gives to everyone.
const EVERYONE: &str = "public";
const PATIENCE: Duration = Duration::from_secs(15);
/// The longest answer read, in bytes, and how many pages June takes of each.
const MAX: usize = 1024 * 1024;
const EACH: usize = 4;
/// The most letters of a page's title and of its text that a model reads.
const TITLE: usize = 120;
const TEXT: usize = 900;

/// Where June asks.
#[derive(Clone, Debug)]
pub struct Places {
    wikipedia: String,
    marginalia: String,
}

impl Default for Places {
    fn default() -> Self {
        Self {
            wikipedia: "https://en.wikipedia.org".to_owned(),
            marginalia: "https://api2.marginalia-search.com".to_owned(),
        }
    }
}

impl Places {
    /// Both at one address, for tests.
    pub fn at(base: &str) -> Self {
        Self {
            wikipedia: base.to_owned(),
            marginalia: base.to_owned(),
        }
    }
}

/// A page that a search found.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Page {
    pub title: String,
    pub url: String,
    pub text: String,
}

/// What a search the person allowed brought.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Found {
    pub words: String,
    pub pages: Vec<Page>,
}

/// What the searches brought that no model has read yet, by conversation. It
/// is never written to the disk from here.
#[derive(Default)]
pub(crate) struct Waiting(Mutex<HashMap<String, Found>>);

impl Waiting {
    pub(crate) fn put(&self, thread: &str, found: Found) {
        let mut waiting = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.insert(thread.to_owned(), found);
    }

    pub(crate) fn take(&self, thread: &str) -> Option<Found> {
        let mut waiting = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.remove(thread)
    }
}

/// Asks both places for `words`, for the conversation `thread` of the vault at
/// `root`. The error is told to the person: neither place answered, or June
/// could write no receipt and sent nothing.
pub(crate) async fn run(
    http: &HttpClient,
    places: &Places,
    root: &Path,
    thread: &str,
    words: &str,
) -> Result<Found, String> {
    let words = plain(words, 200);
    if words.is_empty() {
        return Err("There are no words to search for.".to_owned());
    }
    let asked = encoded(&words);
    let wikipedia = format!(
        "{}/w/api.php?action=query&format=json&formatversion=2&generator=search&gsrlimit={EACH}\
         &prop=extracts%7Cinfo&exintro=1&explaintext=1&exlimit={EACH}&inprop=url&gsrsearch={asked}",
        places.wikipedia
    );
    let marginalia = format!(
        "{}/search?count={EACH}&dc=1&query={asked}",
        places.marginalia
    );
    for url in [&wikipedia, &marginalia] {
        let receipt = receipts::append(root, sent(thread, &words, url));
        receipt.await.map_err(|error| {
            format!("I could not write a receipt, so I searched nothing: {error}")
        })?;
    }
    let key = [("api-key", EVERYONE.to_owned())];
    let (first, second) = tokio::join!(ask(http, &wikipedia, &[]), ask(http, &marginalia, &key),);
    if let (Err(why), Err(other)) = (&first, &second) {
        return Err(format!(
            "I could not search: Wikipedia ({why}), Marginalia ({other})."
        ));
    }
    let mut pages = first.map(|told| of_wikipedia(&told)).unwrap_or_default();
    pages.extend(second.map(|told| of_marginalia(&told)).unwrap_or_default());
    Ok(Found { words, pages })
}

/// The receipt of one request: where it goes stands there to be read, and the
/// words are bound to it.
fn sent(thread: &str, words: &str, url: &str) -> ReceiptDraft {
    let host = url.split('/').nth(2).unwrap_or_default();
    let meta: Map<String, Value> = [
        ("route", json!("web")),
        ("host", json!(host)),
        ("leavesDevice", json!(true)),
        ("bytes", json!(url.len())),
    ]
    .map(|(key, value)| (key.to_owned(), value))
    .into_iter()
    .collect();
    ReceiptDraft {
        kind: "web.search".to_owned(),
        actor: "june".to_owned(),
        targets: vec![thread.to_owned()],
        payload: json!({ "words": words }),
        meta: Some(meta),
    }
}

async fn ask(
    http: &HttpClient,
    url: &str,
    headers: &[(&'static str, String)],
) -> Result<Value, String> {
    let mut all = vec![("user-agent", AGENT.to_owned())];
    all.extend_from_slice(headers);
    let asked = async {
        let response = http.get_with(url, &all, None).await?;
        if !response.status.is_success() {
            return Err(match response.status.as_u16() {
                429 | 503 => "too many ask it now".to_owned(),
                status => format!("it answered {status}"),
            });
        }
        let bytes = crate::web::read_all(response.body, MAX).await?;
        serde_json::from_slice(&bytes).map_err(|_| "its answer makes no sense".to_owned())
    };
    let answered = tokio::time::timeout(PATIENCE, asked).await;
    answered.unwrap_or_else(|_| Err("no answer".to_owned()))
}

fn of_wikipedia(told: &Value) -> Vec<Page> {
    let mut all: Vec<&Value> = told["query"]["pages"]
        .as_array()
        .into_iter()
        .flatten()
        .collect();
    // It lists them by number, and says beside each how well it fits.
    all.sort_by_key(|page| page["index"].as_u64().unwrap_or(u64::MAX));
    let pages = all.into_iter();
    let pages = pages.filter_map(|one| page(one, "title", "canonicalurl", "extract"));
    pages.take(EACH).collect()
}

fn of_marginalia(told: &Value) -> Vec<Page> {
    let all = told["results"].as_array().into_iter().flatten();
    let pages = all.filter_map(|one| page(one, "title", "url", "description"));
    pages.take(EACH).collect()
}

/// None for a page without an address of the web or without a word.
fn page(told: &Value, title: &str, url: &str, text: &str) -> Option<Page> {
    let read = |name: &str, most: usize| plain(told[name].as_str().unwrap_or_default(), most);
    let url = told[url].as_str()?;
    let is_plain = url.bytes().all(|byte| byte.is_ascii_graphic()) && url.len() <= 500;
    let is_web = url.starts_with("https://") || url.starts_with("http://");
    let (title, text) = (read(title, TITLE), read(text, TEXT));
    (is_web && is_plain && !(title.is_empty() && text.is_empty())).then(|| Page {
        title,
        url: url.to_owned(),
        text,
    })
}

/// `words` as they stand in an address.
fn encoded(words: &str) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    for byte in words.bytes() {
        match byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            true => text.push(char::from(byte)),
            false => write!(text, "%{byte:02X}").expect("a string takes text"),
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_words_cannot_add_anything_to_the_address() {
        assert_eq!(encoded("a b&key=1#ü"), "a%20b%26key%3D1%23%C3%BC");
    }

    #[test]
    fn pages_come_best_first_and_strange_addresses_are_left_out() {
        let told = json!({ "query": { "pages": [
            { "index": 2, "title": "Second", "canonicalurl": "https://a.example/2", "extract": "b" },
            { "index": 1, "title": "First\u{202e}", "canonicalurl": "https://a.example/1", "extract": "a\nc" },
            { "index": 3, "title": "Third", "canonicalurl": "javascript:alert(1)", "extract": "c" },
        ]}});
        let pages = of_wikipedia(&told);
        let titles: Vec<&str> = pages.iter().map(|page| page.title.as_str()).collect();
        assert_eq!(
            (titles, pages[0].text.as_str()),
            (vec!["First", "Second"], "a c")
        );
        let told = json!({ "results": [
            { "url": "https://b.example/ x", "title": "Two lines", "description": "" },
            { "url": "https://b.example/", "title": "", "description": "" },
            { "url": "http://b.example/ok", "title": "Good", "description": "x".repeat(5000) },
        ]});
        let pages = of_marginalia(&told);
        assert_eq!((pages.len(), pages[0].text.chars().count()), (1, TEXT + 1));
        assert!(of_marginalia(&json!([])).is_empty() && of_wikipedia(&json!(null)).is_empty());
    }
}
