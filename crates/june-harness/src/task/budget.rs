//! What the model step spends, held to the node budget across every run.
//!
//! Before each model request the task asks whether the request would break
//! a limit. The request is certain to cost at least one call and, within a
//! run, a prompt as long as the previous one, which it extends; on a priced
//! route, that prompt at the cheapest input price. A count the provider
//! left out makes the spend unknown, and an unknown spend stops the task as
//! surely as a spent one.
//!
//! Wall time is the host's clock: when it runs out the host sends
//! `Expired`. Model and tool work stops as on an abort, and no request is
//! sent after it. A preview waiting for the person, a commit and the checks
//! are not the model's work and go on.

use june_agent::Input as RunInput;
use june_llm::{Message, Protocol, Rates, Request, Usage};

use super::{Effect, Open, State, Task};

/// The route the model step uses: how it reports usage and what it costs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Meter {
    pub protocol: Protocol,
    pub price: Pricing,
}

/// What the route's tokens cost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pricing {
    /// A model on this device spends no money.
    Free,
    Priced(Rates),
    /// A remote model without a known price: its spend cannot be held to
    /// the money limit, so the task sends nothing.
    Unknown,
}

/// A limit of the node budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Limit {
    Turns,
    Tokens,
    Money,
    Wall,
}

/// One model request of the task, once its reply has arrived.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Charge {
    /// The request keeps the previous request of the task as its prefix.
    /// Every request of a task uses the same route and options.
    pub extends_prefix: bool,
    /// As the provider reported it.
    pub usage: Usage,
}

/// What the task's model requests have spent, across all its runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Spent {
    pub calls: u32,
    /// `None` once a reply left out a count it needs.
    pub tokens: Option<u64>,
    /// Zero on a free route; `None` as for tokens, or on a route without a
    /// known price.
    pub usd_micros: Option<u64>,
}

impl Task {
    /// Every model request answered so far, in order.
    pub fn charges(&self) -> &[Charge] {
        &self.charges
    }

    pub fn spent(&self) -> Spent {
        let mut spent = Spent {
            calls: 0,
            tokens: Some(0),
            usd_micros: Some(0),
        };
        let Meter { protocol, price } = self.meter;
        for charge in &self.charges {
            spent.calls = spent.calls.saturating_add(1);
            let tokens = charge.usage.tokens(protocol);
            spent.tokens = add(spent.tokens, tokens);
            let cost = match price {
                Pricing::Free => Some(0),
                Pricing::Priced(rates) => rates.cost(protocol, &charge.usage),
                Pricing::Unknown => None,
            };
            spent.usd_micros = add(spent.usd_micros, cost);
        }
        spent
    }

    /// Notes a request on its way out.
    pub(super) fn requested(&mut self, request: &Request) {
        let extends = self
            .previous
            .as_ref()
            .is_some_and(|previous| request.extends_prefix(previous));
        self.in_flight = Some(extends);
        self.previous = Some(request.clone());
    }

    /// Charges the reply, then hands it to the run. A reply that leaves no
    /// room for the next request tells the run to send nothing more.
    pub(super) fn model_done(&mut self, message: Message, out: &mut Vec<Effect>) {
        if let (State::Model(_), Some(extends_prefix)) = (&self.state, self.in_flight.take()) {
            self.charges.push(Charge {
                extends_prefix,
                usage: message.usage,
            });
            let prompt = message.usage.prompt_tokens(self.meter.protocol);
            if let Some(open) = self.over(prompt.unwrap_or(0)) {
                self.overrun = Some(open);
                self.drive(RunInput::Exhausted, out);
            }
        }
        self.drive(RunInput::ModelDone(message), out);
    }

    /// The limit the next request would break, if any; `prompt` is the
    /// least its prompt can be.
    pub(super) fn over(&self, prompt: u64) -> Option<Open> {
        if self.expired {
            return Some(Open::Budget(Limit::Wall));
        }
        let bounds = &self.spec.bounds;
        let spent = self.spent();
        if spent.calls >= bounds.turns {
            return Some(Open::Budget(Limit::Turns));
        }
        let (Some(tokens), Some(usd_micros)) = (spent.tokens, spent.usd_micros) else {
            return Some(Open::Unmetered);
        };
        if tokens.saturating_add(prompt.max(1)) > bounds.tokens {
            return Some(Open::Budget(Limit::Tokens));
        }
        let rates = match self.meter.price {
            Pricing::Free => return None,
            Pricing::Priced(rates) => rates,
            Pricing::Unknown => return Some(Open::Unmetered),
        };
        (usd_micros.saturating_add(rates.floor(prompt)) > bounds.usd_micros)
            .then_some(Open::Budget(Limit::Money))
    }

    /// The wall time has run out.
    pub(super) fn expire(&mut self, out: &mut Vec<Effect>) {
        if self.expired || matches!(self.state, State::Idle | State::Done) {
            return;
        }
        self.expired = true;
        if matches!(self.state, State::Steps(_) | State::Model(_)) {
            self.abort(out);
        }
    }

    /// How cut model or tool work ends the task.
    pub(super) fn aborted(&self) -> Open {
        if self.expired {
            Open::Budget(Limit::Wall)
        } else {
            Open::Aborted
        }
    }
}

fn add(total: Option<u64>, count: Option<u64>) -> Option<u64> {
    total?.checked_add(count?)
}
