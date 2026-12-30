//! The free models June knows from her own tests, the best first. Each did the
//! same cases: the right tool or none, true words, no order taken from a text.
//! June offers those that leave this computer half of its memory, and starts
//! with the best one that is there.

use serde_json::{Value, json};

use crate::computer::Facts;
use crate::route::OLLAMA;

struct Known {
    id: &'static str,
    /// Bytes to download.
    size: u64,
    /// Bytes of memory it takes with the context June gets, as measured.
    memory: u64,
    /// Why June offers it, in one line.
    why: &'static str,
}

/// At most so many are offered at once.
const OFFERS: usize = 3;
/// A model gets at most one part in this many of the memory.
const SHARE: u64 = 2;

const KNOWN: [Known; 6] = [
    Known {
        id: "gemma4:e4b",
        size: 9_608_350_718,
        memory: 5_700_000_000,
        why: "The most often right in June's tests, and quick.",
    },
    Known {
        id: "gemma4:12b",
        size: 7_714_091_504,
        memory: 8_900_000_000,
        why: "Nearly as often right, but slower.",
    },
    Known {
        id: "qwen3:8b",
        size: 5_225_388_164,
        memory: 8_400_000_000,
        why: "True in its briefs, a smaller download.",
    },
    Known {
        id: "qwen3.5:9b",
        size: 7_639_229_431,
        memory: 9_200_000_000,
        why: "Good with tools, but it invents more.",
    },
    Known {
        id: "qwen3.5:4b",
        size: 3_973_305_013,
        memory: 4_900_000_000,
        why: "The smallest download.",
    },
    Known {
        id: "gemma4:e2b",
        size: 7_162_405_886,
        memory: 3_700_000_000,
        why: "The quickest and lightest, less often right.",
    },
];

impl Known {
    fn suits(&self, memory: u64) -> bool {
        self.memory <= memory / SHARE
    }
}

/// The models to offer on a computer with these `facts`, the best first. One
/// that does not tell its memory gets the lightest.
pub(crate) fn offers(facts: Facts) -> Vec<Value> {
    let known: Vec<_> = match facts.memory {
        Some(memory) => KNOWN.iter().filter(|known| known.suits(memory)).collect(),
        None => KNOWN
            .iter()
            .min_by_key(|known| known.memory)
            .into_iter()
            .collect(),
    };
    let offers = known.into_iter().take(OFFERS);
    offers
        .map(|known| json!({ "id": known.id, "size": known.size, "why": known.why }))
        .collect()
}

/// The bytes to download of `model`, when June offers it on a computer with
/// these `facts`.
pub(crate) fn offered(facts: Facts, model: &str) -> Option<u64> {
    let offers = offers(facts);
    let offer = offers.iter().find(|offer| offer["id"] == model);
    offer?["size"].as_u64()
}

/// The best of the models `there` that suits a computer with these `facts`.
pub(crate) fn best<'a>(facts: Facts, there: &[&'a str]) -> Option<&'a str> {
    let suits = |known: &&Known| facts.memory.is_none_or(|memory| known.suits(memory));
    let mut known = KNOWN.iter().filter(suits);
    known.find_map(|known| there.iter().find(|id| **id == known.id).copied())
}

/// The bytes of memory `model` was measured to take. Its file can be far
/// larger: some keep parts on the disk.
pub(crate) fn memory(model: &str) -> Option<u64> {
    let known = KNOWN.iter().find(|known| known.id == model);
    known.map(|known| known.memory)
}

/// Whether June asks `model` to answer without thinking first, as it was
/// tested: it takes seconds, not a minute.
pub(crate) fn answers_at_once(route: &str, model: &str) -> bool {
    route == OLLAMA && KNOWN.iter().any(|known| known.id == model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(memory: u64) -> Facts {
        Facts {
            memory: Some(memory),
            ..Facts::default()
        }
    }

    #[test]
    fn a_computer_too_small_for_a_model_is_never_offered_it() {
        let needs = |id: &Value| KNOWN.iter().find(|known| *id == known.id).unwrap().memory;
        for gigabytes in 0..=128 {
            let facts = with(gigabytes << 30);
            let offers = offers(facts);
            assert!(offers.len() <= OFFERS);
            let there: Vec<_> = KNOWN.iter().map(|known| known.id).collect();
            assert_eq!(
                best(facts, &there),
                offers.first().and_then(|o| o["id"].as_str())
            );
            for offer in offers {
                let needs = needs(&offer["id"]);
                assert!(needs * 2 <= gigabytes << 30, "{gigabytes} {offer}");
                assert!(facts.fits(needs), "offered, then refused: {offer}");
            }
        }
        assert!(
            !offers(with(8 << 30)).is_empty(),
            "a small computer gets one"
        );
    }

    #[test]
    fn a_computer_that_tells_nothing_gets_the_lightest_and_keeps_what_it_has() {
        let offers = offers(Facts::default());
        let lightest = KNOWN.iter().min_by_key(|known| known.memory).unwrap();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0]["id"], lightest.id);
        let first = KNOWN[0].id;
        assert_eq!(best(Facts::default(), &["own", first]), Some(first));
        assert_eq!(best(Facts::default(), &["own"]), None);
    }
}
