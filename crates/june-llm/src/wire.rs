//! The codec seam: request bytes out, response bytes in, events out.

use serde_json::Value;

use crate::types::Event;

/// A request for the runtime to send under the route's base URL.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WireRequest {
    pub path: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
}

/// Turns response bytes into events. After `Done`, further input is ignored.
pub trait Decoder: Send {
    /// Feed response bytes as they arrive.
    fn push(&mut self, bytes: &[u8], out: &mut Vec<Event>);
    /// The transport reached EOF. Emits `Done` unless one was already emitted.
    fn finish(&mut self, out: &mut Vec<Event>);
    /// The caller stopped. Emits `Done` with `Aborted` unless already done.
    fn abort(&mut self, out: &mut Vec<Event>);
}

/// A JSON object with keys in the given order (serde_json sorts its maps).
pub(crate) fn ordered_object(pairs: Vec<(&str, Value)>) -> Vec<u8> {
    let mut text = String::from("{");
    for (index, (key, value)) in pairs.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        text.push_str(&Value::String((*key).to_owned()).to_string());
        text.push(':');
        text.push_str(&value.to_string());
    }
    text.push('}');
    text.into_bytes()
}
