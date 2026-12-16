//! The egress gate: where a model request gets its receipt before it leaves.

use std::io;

use june_llm::Request;

/// Writes one receipt per model request and returns once it is durable.
/// An error means the request must not leave; the caller stops.
pub trait Gate {
    fn admit(&mut self, request: &Request) -> io::Result<()>;
}

impl<G: Gate + ?Sized> Gate for &mut G {
    fn admit(&mut self, request: &Request) -> io::Result<()> {
        (**self).admit(request)
    }
}

/// Picks the requests whose receipt fails.
type Trigger = fn(&Request) -> bool;

/// Receipts in memory for tests and replays, with an optional fault.
#[derive(Default)]
pub struct Receipts {
    admitted: Vec<Request>,
    fault: Option<Trigger>,
}

impl Receipts {
    pub fn new() -> Self {
        Self::default()
    }

    /// A gate whose receipt fails for every request `when` matches.
    pub fn failing(when: Trigger) -> Self {
        Self {
            fault: Some(when),
            ..Self::default()
        }
    }

    /// Every request with a durable receipt, in order.
    pub fn admitted(&self) -> &[Request] {
        &self.admitted
    }
}

impl Gate for Receipts {
    fn admit(&mut self, request: &Request) -> io::Result<()> {
        if self.fault.is_some_and(|when| when(request)) {
            return Err(io::Error::other("injected receipt fault"));
        }
        self.admitted.push(request.clone());
        Ok(())
    }
}
