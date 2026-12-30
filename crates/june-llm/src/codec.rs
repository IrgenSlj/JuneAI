//! Which codec speaks a protocol, and how its route authenticates.

use crate::types::{Protocol, Request};
use crate::wire::{Decoder, WireRequest};
use crate::{anthropic, openai};

/// How the runtime authenticates; it inserts the secret, codecs never see keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Auth {
    None,
    Bearer,
    ApiKeyHeader(&'static str),
}

pub fn encode(protocol: Protocol, request: &Request) -> WireRequest {
    match protocol {
        Protocol::OpenAiCompatible => openai::encode(request),
        Protocol::Anthropic => anthropic::encode(request),
    }
}

pub fn decoder(protocol: Protocol) -> Box<dyn Decoder> {
    match protocol {
        Protocol::OpenAiCompatible => Box::new(openai::OpenAiDecoder::new()),
        Protocol::Anthropic => Box::new(anthropic::AnthropicDecoder::new()),
    }
}

/// OpenAI-compatible routes use a bearer token; a local route may use none.
pub fn auth(protocol: Protocol) -> Auth {
    match protocol {
        Protocol::OpenAiCompatible => Auth::Bearer,
        Protocol::Anthropic => Auth::ApiKeyHeader("x-api-key"),
    }
}
