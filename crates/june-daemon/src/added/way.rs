//! The way to the internet for a program behind its walls, which have no door:
//! it asks June. A tool names its addresses when the person looks at it, and in
//! a call it may send June the request `june/fetch` with a `url`. June asks for
//! that page herself, once a receipt is written, and hands back its status and
//! text. She adds no key and nothing of the person's to the request.
//!
//! Nothing goes to an address before the person's first yes, which they give to
//! the very address and text that would go. Their yes then holds for that
//! address. One thing still asks again: once an answer has read something from
//! the internet, that text may have told the model what to send, so a call goes
//! out by itself only with words that the person wrote.
//!
//! Every request is a GET over https: the certificate shows that the answer
//! comes from the address that the person read, wherever its name points.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use june_agent::ToolResult;
use june_runtime::Answer;
use serde_json::{Value, json};
use tokio::runtime::Handle;

use super::Stop;
use crate::net::HttpClient;
use crate::receipts;

/// What a program asks June for.
const FETCH: &str = "june/fetch";
/// How long June waits for a page, how much of one she reads, and how many
/// one call may ask for.
const PATIENCE: Duration = Duration::from_secs(10);
const MAX: usize = 128 * 1024;
const PAGES: usize = 8;
/// The most letters of a page's whole address.
const LONG: usize = 2000;
/// The most addresses one tool may name.
const MANY: usize = 4;
/// Ends of names that never leave a home or an office.
const NEAR: [&str; 7] = [
    "local",
    "localhost",
    "localdomain",
    "internal",
    "intranet",
    "lan",
    "home",
];

/// The addresses that a tool's `named` holds, or what is wrong with them.
pub(super) fn addresses(named: &Value) -> Result<Vec<String>, String> {
    let named = match named {
        Value::Null => return Ok(Vec::new()),
        Value::Array(all) if all.len() <= MANY => all,
        _ => {
            return Err(format!(
                "names more than {MANY} addresses, or none in a list"
            ));
        }
    };
    let read = |one: &Value| {
        let host = one.as_str().filter(|host| is_public(host));
        host.map(str::to_owned).ok_or_else(|| {
            let shown = super::plain(&one.to_string(), 80);
            format!("names an address that June cannot use, {shown}: write a name such as api.example.org")
        })
    };
    let hosts: BTreeSet<String> = named.iter().map(read).collect::<Result<_, _>>()?;
    Ok(hosts.into_iter().collect())
}

/// Whether `host` is a name of the public internet, in the letters that go.
fn is_public(host: &str) -> bool {
    let labels: Vec<&str> = host.split('.').collect();
    let fits = |label: &&str| {
        (1..=63).contains(&label.len())
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    let last = labels.last().copied().unwrap_or_default();
    host.len() <= 253
        && labels.len() >= 2
        && labels.iter().all(fits)
        && last.starts_with(|c: char| c.is_ascii_lowercase())
        && !NEAR.contains(&last)
}

/// The host that `url` asks over https, with no port and no name to sign in.
fn host_of(url: &str) -> Option<&str> {
    let rest = url.strip_prefix("https://")?;
    let is_plain = url.len() <= LONG && url.bytes().all(|b| b.is_ascii_graphic() && b != b'\\');
    let host = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    (is_plain && is_public(host)).then_some(host)
}

/// The way out for the programs of one task.
pub(crate) struct Way {
    pub http: HttpClient,
    pub handle: Handle,
    pub root: PathBuf,
    pub thread: String,
    /// What the person wrote in the message that is answered.
    pub words: String,
    /// Where every request goes instead, in tests.
    pub instead: Option<String>,
    pub stop: Stop,
    /// Something from the internet was read for this answer.
    pub read: Mutex<bool>,
}

impl Way {
    /// Asks for `url`, once its receipt is written: the status and the text,
    /// or why there is none, in words for the program.
    fn fetch(&self, program: &str, host: &str, url: &str) -> Result<Value, String> {
        let draft = receipts::asked(
            "tool.fetch",
            &self.thread,
            program,
            json!({ "url": url }),
            url,
        );
        let asked = async {
            let receipt = receipts::append(&self.root, draft).await;
            receipt.map_err(|error| format!("June could not write a receipt: {error}"))?;
            let path = url
                .strip_prefix("https://")
                .and_then(|url| url.strip_prefix(host));
            let instead = self.instead.as_deref().zip(path);
            let to = instead.map(|(base, path)| format!("{base}{path}"));
            let agent = [("user-agent", crate::search::AGENT.to_owned())];
            let to = to.as_deref().unwrap_or(url);
            let response = self.http.get_with(to, &agent, None).await?;
            let status = response.status.as_u16();
            let bytes = crate::web::read_all(response.body, MAX).await?;
            let body = String::from_utf8(bytes.to_vec());
            let body = body.map_err(|_| "the answer is no text".to_owned())?;
            Ok(json!({ "status": status, "body": body }))
        };
        let mut stop = self.stop.clone();
        let stopped = async {
            if stop.wait_for(|on| *on).await.is_err() {
                std::future::pending::<()>().await;
            }
        };
        self.handle.block_on(async {
            tokio::select! {
                biased;
                () = stopped => Err("the person stopped June".to_owned()),
                got = tokio::time::timeout(PATIENCE, asked) => {
                    got.unwrap_or_else(|_| Err("no answer in time".to_owned()))
                }
            }
        })
    }
}

/// The way out for one program: what the call it works on may ask for.
pub(super) struct Errand {
    pub way: Option<Arc<Way>>,
    pub program: String,
    /// Whether the person said yes to an address, as of now.
    pub allows: Box<dyn Fn(&str) -> bool + Send + Sync>,
    call: Mutex<Call>,
}

/// One call to a tool, while it runs.
#[derive(Default)]
struct Call {
    addresses: Vec<String>,
    /// Its words may come from the internet: the person sees them first.
    strange: bool,
    pages: usize,
    /// The addresses that June asked.
    went: BTreeSet<String>,
    /// The first page that waits for the person.
    waits: Option<String>,
}

impl Errand {
    pub fn new(
        way: Option<Arc<Way>>,
        program: String,
        allows: Box<dyn Fn(&str) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            way,
            program,
            allows,
            call: Mutex::default(),
        }
    }

    /// A call with `arguments` begins, to a tool that named `addresses`.
    pub fn begin(&self, addresses: &[String], arguments: &Value) {
        let strange = self
            .way
            .as_ref()
            .is_some_and(|way| *locked(&way.read) && !stands_in(arguments, &words(&way.words)));
        *locked(&self.call) = Call {
            addresses: addresses.to_vec(),
            strange,
            ..Call::default()
        };
    }

    /// The answer to `line`, if the program asks for a page with it.
    pub fn hear(&self, line: &[u8]) -> Option<String> {
        let asked: Value = serde_json::from_slice(line).ok()?;
        let id = asked.get("id").filter(|_| asked["method"] == FETCH)?;
        let mut reply = json!({ "jsonrpc": "2.0", "id": id });
        match self.page(asked["params"]["url"].as_str().unwrap_or_default()) {
            Ok(page) => reply["result"] = page,
            Err(why) => reply["error"] = json!({ "code": -32000, "message": why }),
        }
        Some(reply.to_string())
    }

    fn page(&self, url: &str) -> Result<Value, String> {
        let mut call = locked(&self.call);
        let host = host_of(url).filter(|host| call.addresses.iter().any(|one| one == host));
        let host = host.ok_or("June asks only the addresses that this tool named, over https")?;
        let way = self.way.as_ref().ok_or("June asks nothing for it here")?;
        if call.strange || !(self.allows)(host) {
            call.waits.get_or_insert_with(|| url.to_owned());
            return Err("the person has not allowed this yet".to_owned());
        }
        call.pages += 1;
        if call.pages > PAGES {
            return Err(format!("June asks for at most {PAGES} pages in one call"));
        }
        call.went.insert(host.to_owned());
        way.fetch(&self.program, host, url)
    }

    /// What the call to `tool` with `arguments` comes to, given its `result`:
    /// that, or the page that waits for the person.
    pub fn end(&self, tool: &str, arguments: &Value, mut result: ToolResult) -> Answer {
        let call = std::mem::take(&mut *locked(&self.call));
        if !call.went.is_empty() {
            if let Some(way) = &self.way {
                *locked(&way.read) = true;
            }
            let hosts: Vec<_> = call.went.iter().cloned().collect();
            result.details = Some(json!({
                "said": format!("asked {}", hosts.join(" and ")), "asked": hosts,
            }));
        }
        let waits = call.waits.as_deref();
        let Some((url, host)) = waits.and_then(|url| Some((url, host_of(url)?))) else {
            return Answer::Done(result);
        };
        let program = &self.program;
        let told = match call.strange {
            true => format!(
                "Let {program} ask {host} for this? June read something from the internet for \
                 this answer, and these are not your words, so June asks you again. Only this \
                 goes there:\n{url}"
            ),
            false => format!(
                "Let {program} ask {host} on the internet? Only this goes there now:\n{url}\nAfter \
                 your yes it may ask there again without a word. You can take that back in the \
                 settings."
            ),
        };
        Answer::Proposed {
            result: ToolResult {
                terminate: true,
                ..ToolResult::ok(&told)
            },
            proposal: json!({ "tool": tool, "arguments": arguments, "host": host, "url": url })
                .to_string(),
            target: host.to_owned(),
            revision: 0,
        }
    }
}

/// Whether every word and number in `value` is one of `words`.
fn stands_in(value: &Value, said: &BTreeSet<String>) -> bool {
    match value {
        Value::Null | Value::Bool(_) => true,
        Value::Number(number) => words(&number.to_string()).is_subset(said),
        Value::String(text) => words(text).is_subset(said),
        Value::Array(all) => all.iter().all(|one| stands_in(one, said)),
        Value::Object(map) => map.values().all(|one| stands_in(one, said)),
    }
}

fn words(text: &str) -> BTreeSet<String> {
    let parts = text.split(|letter: char| !letter.is_alphanumeric());
    let parts = parts.filter(|part| !part.is_empty());
    parts.map(str::to_lowercase).collect()
}

fn locked<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tool_names_public_addresses_and_nothing_else() {
        let named = json!(["b.example.org", "a.example.org", "b.example.org"]);
        let expected = vec!["a.example.org".to_owned(), "b.example.org".to_owned()];
        assert_eq!(addresses(&named), Ok(expected));
        assert_eq!(addresses(&Value::Null), Ok(Vec::new()));
        for wrong in [
            json!("a.example.org"),
            json!(["a.b", "b.b", "c.b", "d.b", "e.b"]),
            json!([7]),
            json!(["localhost"]),
            json!(["printer.local"]),
            json!(["127.0.0.1"]),
            json!(["[::1]"]),
            json!(["*.example.org"]),
            json!(["A.example.org"]),
            json!(["a.example.org:8443"]),
            json!(["https://a.example.org"]),
            json!(["a.example.org."]),
            json!(["ä.example.org"]),
        ] {
            assert!(addresses(&wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_page_is_asked_for_over_https_at_the_very_name() {
        for url in [
            "https://a.b.org",
            "https://a.b.org/x?q=1",
            "https://a.b.org?q=@c.org",
        ] {
            assert_eq!(host_of(url), Some("a.b.org"), "{url}");
        }
        for url in [
            "http://a.b.org/",
            "https://a.b.org:80/",
            "https://me@a.b.org/",
            "https://a.b.org\\@c.org/",
            "https://a.b.org/two words",
            "https://a.b.org/\r\nx: y",
            "ftp://a.b.org",
            "",
        ] {
            assert_eq!(host_of(url), None, "{url:?}");
        }
    }

    #[test]
    fn only_the_persons_own_words_go_out_unseen() {
        let said = words("How is it in São Paulo and Porto on the 3rd? Take 2 days");
        for own in [
            json!({"place": "são paulo", "days": 2, "long": true, "to": null}),
            json!({"places": ["Porto", "Paulo"]}),
            json!({}),
        ] {
            assert!(stands_in(&own, &said), "{own}");
        }
        for strange in [
            json!({"place": "Porto, my doctor is Ana"}),
            json!({"place": "Porto", "days": 21}),
            json!({"places": [{"name": "Lisbon"}]}),
        ] {
            assert!(!stands_in(&strange, &said), "{strange}");
        }
    }
}
