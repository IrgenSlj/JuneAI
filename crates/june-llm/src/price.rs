//! Usage normalized across protocols, and what a route charges for it.

use crate::types::{Protocol, Usage};

impl Usage {
    /// Every input token the request read, cached or not; `None` when the
    /// provider left out a count this needs. OpenAI-compatible routes count
    /// cached tokens in `input_tokens`; Anthropic reports cache reads and
    /// writes beside it, and all three are needed.
    pub fn prompt_tokens(&self, protocol: Protocol) -> Option<u64> {
        match protocol {
            Protocol::OpenAiCompatible => self.input_tokens,
            Protocol::Anthropic => self
                .input_tokens?
                .checked_add(self.cache_read_tokens?)?
                .checked_add(self.cache_write_tokens?),
        }
    }

    /// Prompt and output tokens together; `None` when either is unknown.
    pub fn tokens(&self, protocol: Protocol) -> Option<u64> {
        self.prompt_tokens(protocol)?
            .checked_add(self.output_tokens?)
    }
}

/// A route's prices in micro-dollars per million tokens, so 3 dollars per
/// million is `3_000_000`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Price {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Price {
    /// The cost of one request in micro-dollars, rounded up; `None` when a
    /// count it needs is missing. An OpenAI-compatible route that leaves out
    /// its cached count is charged the full input price.
    pub fn cost(&self, protocol: Protocol, usage: &Usage) -> Option<u64> {
        let output = u128::from(usage.output_tokens?) * u128::from(self.output);
        let input = match protocol {
            Protocol::OpenAiCompatible => {
                let read = usage.cache_read_tokens.unwrap_or(0);
                let fresh = usage.input_tokens?.saturating_sub(read);
                u128::from(fresh) * u128::from(self.input)
                    + u128::from(read) * u128::from(self.cache_read)
            }
            Protocol::Anthropic => {
                u128::from(usage.input_tokens?) * u128::from(self.input)
                    + u128::from(usage.cache_read_tokens?) * u128::from(self.cache_read)
                    + u128::from(usage.cache_write_tokens?) * u128::from(self.cache_write)
            }
        };
        u64::try_from((input + output).div_ceil(1_000_000)).ok()
    }

    /// The least a request with `prompt_tokens` of input can cost: at least
    /// one micro-dollar, since a priced route never answers for free.
    pub fn floor(&self, prompt_tokens: u64) -> u64 {
        let cheapest = self.input.min(self.cache_read);
        let cost = (u128::from(prompt_tokens) * u128::from(cheapest)).div_ceil(1_000_000);
        u64::try_from(cost).unwrap_or(u64::MAX).max(1)
    }
}

/// What a model charges: one price, or a second that every token of a
/// request pays once its prompt is longer than a threshold, as some
/// providers price long prompts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rates {
    pub base: Price,
    /// The threshold in prompt tokens, and the price past it.
    pub long: Option<(u64, Price)>,
}

impl Rates {
    pub const fn flat(base: Price) -> Self {
        Self { base, long: None }
    }

    fn at(&self, prompt_tokens: u64) -> &Price {
        match &self.long {
            Some((above, long)) if prompt_tokens > *above => long,
            _ => &self.base,
        }
    }

    /// As [`Price::cost`], at the price for the request's prompt length.
    pub fn cost(&self, protocol: Protocol, usage: &Usage) -> Option<u64> {
        self.at(usage.prompt_tokens(protocol)?)
            .cost(protocol, usage)
    }

    /// As [`Price::floor`]: a longer prompt never pays less.
    pub fn floor(&self, prompt_tokens: u64) -> u64 {
        self.at(prompt_tokens).floor(prompt_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRICE: Price = Price {
        input: 3_000_000,
        output: 15_000_000,
        cache_read: 300_000,
        cache_write: 3_750_000,
    };

    fn usage(input: u64, output: u64, read: Option<u64>, write: Option<u64>) -> Usage {
        Usage {
            input_tokens: Some(input),
            output_tokens: Some(output),
            cache_read_tokens: read,
            cache_write_tokens: write,
        }
    }

    #[test]
    fn prompt_tokens_count_cached_input_once_on_each_protocol() {
        // The recorded Anthropic fixture: 12 fresh, 4 read, 2 written.
        let anthropic = usage(12, 9, Some(4), Some(2));
        assert_eq!(anthropic.prompt_tokens(Protocol::Anthropic), Some(18));
        assert_eq!(anthropic.tokens(Protocol::Anthropic), Some(27));
        // OpenAI-compatible input already holds its cached tokens.
        let openai = usage(14, 9, Some(4), None);
        assert_eq!(openai.prompt_tokens(Protocol::OpenAiCompatible), Some(14));
        assert_eq!(openai.tokens(Protocol::OpenAiCompatible), Some(23));
    }

    #[test]
    fn a_missing_count_is_unknown_and_a_reported_zero_is_not() {
        let zero = usage(0, 0, Some(0), Some(0));
        assert_eq!(zero.tokens(Protocol::Anthropic), Some(0));
        assert_eq!(PRICE.cost(Protocol::Anthropic, &zero), Some(0));
        let no_reads = usage(12, 9, None, Some(2));
        assert_eq!(no_reads.prompt_tokens(Protocol::Anthropic), None);
        assert_eq!(PRICE.cost(Protocol::Anthropic, &no_reads), None);
        let no_output = Usage {
            output_tokens: None,
            ..zero
        };
        assert_eq!(no_output.tokens(Protocol::OpenAiCompatible), None);
        assert_eq!(PRICE.cost(Protocol::OpenAiCompatible, &no_output), None);
        assert_eq!(Usage::default().tokens(Protocol::OpenAiCompatible), None);
    }

    #[test]
    fn cost_prices_each_count_and_rounds_up() {
        // 12 × 3 + 4 × 0.3 + 2 × 3.75 + 9 × 15 = 179.7 micro-dollars.
        let anthropic = usage(12, 9, Some(4), Some(2));
        assert_eq!(PRICE.cost(Protocol::Anthropic, &anthropic), Some(180));
        // 10 fresh × 3 + 4 read × 0.3 + 9 × 15 = 166.2.
        let openai = usage(14, 9, Some(4), None);
        assert_eq!(PRICE.cost(Protocol::OpenAiCompatible, &openai), Some(167));
        // Without a cached count all 14 pay the input price: 177.
        let unsplit = usage(14, 9, None, None);
        assert_eq!(PRICE.cost(Protocol::OpenAiCompatible, &unsplit), Some(177));
    }

    /// The second price for prompts over 100 tokens, twice the first and
    /// one and a half times for output, as a tiered page gives it.
    const TIERED: Rates = Rates {
        base: PRICE,
        long: Some((
            100,
            Price {
                input: 6_000_000,
                output: 22_500_000,
                cache_read: 600_000,
                cache_write: 7_500_000,
            },
        )),
    };

    #[test]
    fn a_prompt_over_the_threshold_pays_the_long_price_for_every_token() {
        // 100 tokens in is not over: 100 × 3 + 10 × 15 = 450.
        let at = usage(100, 10, Some(0), Some(0));
        assert_eq!(TIERED.cost(Protocol::Anthropic, &at), Some(450));
        // A cache read counts toward the prompt: 100 × 6 + 0.6 + 10 × 22.5.
        let over = usage(100, 10, Some(1), Some(0));
        assert_eq!(TIERED.cost(Protocol::Anthropic, &over), Some(826));
        // 101 in, 50 of them cached: 51 × 6 + 50 × 0.6 + 10 × 22.5 = 561.
        let openai = usage(101, 10, Some(50), None);
        assert_eq!(TIERED.cost(Protocol::OpenAiCompatible, &openai), Some(561));
        assert_eq!(TIERED.floor(100), PRICE.floor(100));
        assert_eq!(TIERED.floor(10_000), 6_000);
        let flat = Rates::flat(PRICE);
        assert_eq!(
            flat.cost(Protocol::Anthropic, &over),
            PRICE.cost(Protocol::Anthropic, &over)
        );
        assert_eq!(flat.floor(10_000), PRICE.floor(10_000));
    }

    #[test]
    fn floor_is_the_prompt_at_the_cheapest_input_price_and_never_zero() {
        assert_eq!(PRICE.floor(10_000), 3_000);
        assert_eq!(PRICE.floor(0), 1);
        assert_eq!(Price::default().floor(10_000), 1);
    }
}
