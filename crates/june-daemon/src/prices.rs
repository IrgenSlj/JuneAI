//! Prices and limits of first-party models, copied by hand from each
//! provider's public pages on the date given. They are indicative: a
//! provider may change them at any time, and an account may pay other
//! rates (a discount, a region, batch). Each person checks the prices that
//! apply to their own account. A remote model not listed here has no
//! known price, so a task on it is refused before any request.
//!
//! Prices are micro-dollars per million tokens. Where a page gives no
//! cached-input price, a cached token pays the input price. A window is the
//! most input a request may hold; where a page gives "1M" or "256K", the
//! decimal reading, the lower one, is used. An alias that can move to
//! another model (`-latest`, or a family name without a version) has no
//! price.

use june_harness::task::Pricing;
use june_llm::{ModelInfo, Price, Rates};
use serde_json::{Value, json};

use crate::route::{OLLAMA_AWAY, Route};

/// Shown beside every price.
pub(crate) const NOTE: &str = "Indicative only: copied from the provider's public pricing page on the date checked. Prices change, and your account may pay other rates; check the prices that apply to you.";

struct Source {
    prices: &'static str,
    limits: &'static str,
    checked: &'static str,
}

pub(crate) struct Model {
    route: &'static str,
    ids: &'static [&'static str],
    pub rates: Rates,
    pub window: u32,
    pub output: Option<u32>,
    source: &'static Source,
}

const ANTHROPIC: Source = Source {
    prices: "https://platform.claude.com/docs/en/about-claude/pricing",
    limits: "https://platform.claude.com/docs/en/models/overview",
    checked: "2026-12-21",
};

/// Windows are each model page's max input tokens.
const OPENAI: Source = Source {
    prices: "https://developers.openai.com/api/docs/pricing",
    limits: "https://developers.openai.com/api/docs/models",
    checked: "2026-12-21",
};

const MISTRAL: Source = Source {
    prices: "https://docs.mistral.ai/inference/pricing",
    limits: "https://docs.mistral.ai/getting-started/models/models_overview/",
    checked: "2026-12-21",
};

/// Windows are those of each model's page of tags.
const OLLAMA: Source = Source {
    prices: "https://ollama.com/pricing",
    limits: "https://ollama.com/library",
    checked: "2026-12-30",
};

const fn price(input: u64, output: u64, cache_read: u64, cache_write: u64) -> Price {
    Price {
        input,
        output,
        cache_read,
        cache_write,
    }
}

const fn flat(input: u64, output: u64, cache_read: u64, cache_write: u64) -> Rates {
    Rates::flat(price(input, output, cache_read, cache_write))
}

/// Anthropic's cache write is the five-minute one; OpenAI-compatible routes
/// bill no cache write.
static MODELS: &[Model] = &[
    Model {
        route: "anthropic",
        ids: &["claude-fable-5-2"],
        rates: flat(8_000_000, 40_000_000, 200_000, 10_000_000),
        window: 1_000_000,
        output: Some(128_000),
        source: &ANTHROPIC,
    },
    Model {
        route: "anthropic",
        ids: &["claude-opus-5-6"],
        rates: flat(4_000_000, 20_000_000, 200_000, 5_000_000),
        window: 1_000_000,
        output: Some(128_000),
        source: &ANTHROPIC,
    },
    Model {
        route: "anthropic",
        ids: &["claude-sonnet-5-6"],
        rates: flat(2_000_000, 10_000_000, 100_000, 2_500_000),
        window: 1_000_000,
        output: Some(128_000),
        source: &ANTHROPIC,
    },
    // Priced by prompt length, cache reads and writes included.
    Model {
        route: "anthropic",
        ids: &["claude-haiku-5-5"],
        rates: Rates {
            base: price(100_000, 500_000, 10_000, 125_000),
            long: Some((100_000, price(500_000, 2_500_000, 50_000, 625_000))),
        },
        window: 1_000_000,
        output: Some(128_000),
        source: &ANTHROPIC,
    },
    // Above 272,000 input tokens, cached ones included, every token of the
    // request pays the long rate.
    Model {
        route: "openai",
        ids: &["gpt-6.3-astra"],
        rates: Rates {
            base: price(8_000_000, 40_000_000, 400_000, 0),
            long: Some((272_000, price(16_000_000, 60_000_000, 800_000, 0))),
        },
        window: 922_000,
        output: Some(128_000),
        source: &OPENAI,
    },
    Model {
        route: "openai",
        ids: &["gpt-6.2-sol"],
        rates: Rates {
            base: price(2_000_000, 10_000_000, 100_000, 0),
            long: Some((272_000, price(4_000_000, 15_000_000, 200_000, 0))),
        },
        window: 922_000,
        output: Some(128_000),
        source: &OPENAI,
    },
    Model {
        route: "openai",
        ids: &["gpt-6.1-terra"],
        rates: Rates {
            base: price(1_000_000, 5_000_000, 50_000, 0),
            long: Some((272_000, price(2_000_000, 7_500_000, 100_000, 0))),
        },
        window: 922_000,
        output: Some(128_000),
        source: &OPENAI,
    },
    Model {
        route: "openai",
        ids: &["gpt-6-luna"],
        rates: Rates {
            base: price(100_000, 500_000, 10_000, 0),
            long: Some((272_000, price(200_000, 750_000, 20_000, 0))),
        },
        window: 922_000,
        output: Some(128_000),
        source: &OPENAI,
    },
    Model {
        route: "mistral",
        ids: &["mistral-5-nano", "mistral-5-0-nano"],
        rates: flat(105_000, 300_000, 12_500, 0),
        window: 1_000_000,
        output: Some(256_000),
        source: &MISTRAL,
    },
    Model {
        route: "mistral",
        ids: &["mistral-5-flash", "mistral-5-0-flash"],
        rates: flat(210_000, 600_000, 25_000, 0),
        window: 1_000_000,
        output: Some(256_000),
        source: &MISTRAL,
    },
    Model {
        route: "mistral",
        ids: &["mistral-large-4-0"],
        rates: flat(700_000, 2_100_000, 70_000, 0),
        window: 1_000_000,
        output: None,
        source: &MISTRAL,
    },
    Model {
        route: "mistral",
        ids: &["mistral-small-4-0-26-03", "mistral-small-2603"],
        rates: flat(150_000, 600_000, 150_000, 0),
        window: 256_000,
        output: None,
        source: &MISTRAL,
    },
    // The name is the one Ollama on this computer takes. Where a page gives a
    // lower price for quiet hours, the higher one is used.
    Model {
        route: OLLAMA_AWAY,
        ids: &["gpt-oss:120b-cloud"],
        rates: flat(150_000, 600_000, 14_000, 0),
        window: 128_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["gpt-oss:20b-cloud"],
        rates: flat(70_000, 300_000, 35_000, 0),
        window: 128_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["gemma4:31b-cloud"],
        rates: flat(140_000, 400_000, 50_000, 0),
        window: 256_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["glm-5.4:cloud"],
        rates: flat(1_400_000, 4_400_000, 260_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["glm-5.3-flash:cloud"],
        rates: flat(150_000, 500_000, 30_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["kimi-k3.1-pro:cloud"],
        rates: flat(2_000_000, 10_000_000, 200_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["kimi-k3:cloud"],
        rates: flat(3_000_000, 15_000_000, 300_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["deepseek-v4.1-flash:cloud"],
        rates: flat(300_000, 1_200_000, 6_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["mistral-large-4:cloud"],
        rates: flat(700_000, 2_100_000, 70_000, 0),
        window: 1_000_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["nemotron-3.5-super:cloud"],
        rates: flat(190_000, 630_000, 25_000, 0),
        window: 256_000,
        output: None,
        source: &OLLAMA,
    },
    Model {
        route: OLLAMA_AWAY,
        ids: &["minimax-m3.1-flash:cloud"],
        rates: flat(150_000, 600_000, 15_000, 0),
        window: 976_000,
        output: None,
        source: &OLLAMA,
    },
];

impl Model {
    /// The name a request gives it.
    pub fn id(&self) -> &'static str {
        self.ids[0]
    }

    /// What a provider's own list would say of it.
    pub fn info(&self) -> ModelInfo {
        ModelInfo {
            id: self.id().to_owned(),
            display_name: None,
            context_window: Some(self.window),
            max_output: self.output,
        }
    }
}

/// The models June may use on a remote `route`.
pub(crate) fn of(route: &str) -> impl Iterator<Item = &'static Model> {
    MODELS.iter().filter(move |row| row.route == route)
}

pub(crate) fn find(route: &str, model: &str) -> Option<&'static Model> {
    MODELS
        .iter()
        .find(|row| row.route == route && row.ids.contains(&model))
}

/// What a task on `model` over `route` costs: nothing on this device or for a
/// visitor, the table's rates elsewhere, or unknown.
pub(crate) fn pricing(route: &Route, model: &str) -> Pricing {
    if !route.leaves_device || route.is_visitor() {
        return Pricing::Free;
    }
    find(route.id, model).map_or(Pricing::Unknown, |row| Pricing::Priced(row.rates))
}

/// The price as a model listing shows it, with its sources and the note.
pub(crate) fn json(model: &Model) -> Value {
    let rates = |price: &Price| {
        json!({
            "input": price.input,
            "output": price.output,
            "cacheRead": price.cache_read,
            "cacheWrite": price.cache_write,
        })
    };
    let mut object = rates(&model.rates.base);
    if let Some((above, long)) = &model.rates.long {
        object["longAbove"] = json!(above);
        object["long"] = rates(long);
    }
    object["unit"] = json!("micro-dollars per million tokens");
    object["source"] = json!(model.source.prices);
    object["limitsSource"] = json!(model.source.limits);
    object["checked"] = json!(model.source.checked);
    object["note"] = json!(NOTE);
    object
}
