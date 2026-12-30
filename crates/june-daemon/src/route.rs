//! Where a request goes: a provider's route and the facts the person sees before a send.

use serde::Serialize;
use serde_json::{Map, Value};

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
    /// Where the provider's own guide sends a person for a key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_page: Option<&'static str>,
}

impl Route {
    /// Where a request goes, as its receipt records it.
    pub(crate) fn destination(&self) -> Map<String, Value> {
        [
            ("route", self.id.into()),
            ("host", self.host.as_str().into()),
            ("leavesDevice", self.leaves_device.into()),
        ]
        .map(|(key, value): (&str, Value)| (key.to_owned(), value))
        .into_iter()
        .collect()
    }

    /// The way to a program that `june mcp` lets in. June cannot see where it
    /// takes what it reads, so it counts as elsewhere.
    pub(crate) fn visitor() -> Self {
        Self {
            id: "visitor",
            name: "A visiting program",
            kind: "visitor",
            host: "a program on this computer".to_owned(),
            leaves_device: true,
            billing: "none (June pays nothing)",
            data_note: "What a visiting program reads may leave this computer.",
            data_note_source: None,
            key_page: None,
        }
    }

    pub(crate) fn is_visitor(&self) -> bool {
        self.kind == "visitor"
    }

    /// Whether the person signs in to it in another program: June has no key.
    pub(crate) fn is_signed_in(&self) -> bool {
        self.kind == "sign-in"
    }

    pub(crate) fn is_local(&self) -> bool {
        self.kind == "local"
    }
}

/// The name of a route without the place it adds: "Ollama (this Mac)".
pub(crate) fn short(name: &str) -> &str {
    name.split(" (").next().unwrap_or(name)
}

/// The route of the runtime June asks first.
pub(crate) const OLLAMA: &str = "ollama";

/// The route of the models that Ollama's own computers run.
pub(crate) const OLLAMA_AWAY: &str = "ollama-cloud";

/// Whether the name of `model` on `route` says that Ollama's own computers run
/// it. The list that other programs read marks such a model no other way.
pub(crate) fn is_elsewhere(route: &str, model: &str) -> bool {
    let tag = model.rsplit_once(':').map(|(_, tag)| tag);
    let tag = tag.unwrap_or_default().to_ascii_lowercase();
    route == OLLAMA && (tag == "cloud" || tag.ends_with("-cloud"))
}

/// Whether June offers `model` of `route`, by its name alone.
pub(crate) fn is_offered(route: &str, model: &str) -> bool {
    answers(model) && !is_elsewhere(route, model)
}

/// Whether `model` answers in words, by its name: a list also holds those
/// that only turn a text into numbers, to search with.
fn answers(model: &str) -> bool {
    let name = model.to_ascii_lowercase();
    let own = name.rsplit('/').next().unwrap_or(&name);
    let searchers = ["bge-", "all-minilm", "paraphrase-multilingual"];
    !own.contains("embed") && !searchers.iter().any(|start| own.starts_with(start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_that_only_searches_is_told_by_its_name() {
        for name in [
            "nomic-embed-text:latest",
            "embeddinggemma:300m",
            "text-embedding-3-small",
            "mistral-embed",
            "BAAI/bge-m3",
            "all-minilm:22m",
        ] {
            assert!(!answers(name), "{name}");
        }
        for name in ["gemma4:e4b", "qwen3:8b", "me/bge", "embed/llama3.2:3b"] {
            assert!(answers(name), "{name}");
        }
    }

    #[test]
    fn a_model_that_answers_from_elsewhere_is_told_by_its_name() {
        for name in ["kimi-k2.5:cloud", "gpt-oss:120b-cloud", "x/y:7b-Cloud"] {
            assert!(is_elsewhere(OLLAMA, name), "{name}");
            assert!(!is_elsewhere("openrouter", name), "{name}");
        }
        for name in [
            "qwen3:8b",
            "cloud",
            "my-cloud",
            "cloud:8b",
            "a-cloud:latest",
        ] {
            assert!(!is_elsewhere(OLLAMA, name), "{name}");
        }
    }
}
