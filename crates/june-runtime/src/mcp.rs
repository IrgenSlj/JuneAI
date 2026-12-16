//! MCP over stdio: one child per configured server, spoken to through the
//! [`Env`] port in newline-delimited JSON, one request in flight.
//!
//! The first request starts the child, and each child is listed once before
//! any call: a pinned tool is bound only while the listing matches its pin.
//! A timeout, a closed child or a reply the codec refuses ends the child; the
//! next request starts a new one, which is listed again. Replies are
//! external data.

use std::collections::BTreeSet;
use std::time::Duration;

use june_agent::{ToolDef, ToolEffect};
use june_harness::mcp::{
    BoundTool, CatalogTool, Client, MAX_MESSAGE_BYTES, McpError, Request, ToolReply,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::env::{Env, EnvError, Process, Spawn};

/// One configured server.
#[derive(Clone, Debug)]
pub struct Config {
    /// The local server id that bound tools carry.
    pub id: String,
    /// The program and its arguments; no shell reads them.
    pub argv: Vec<String>,
    /// The only variables of June's environment the child sees.
    pub allow: Vec<String>,
    /// The client name and version each request carries.
    pub client: (String, String),
    /// The most `tools/list` pages one listing may take.
    pub pages: usize,
    /// The most tools one listing may hold.
    pub tools: usize,
    /// How long one request waits for its reply.
    pub timeout: Duration,
}

/// A reviewed tool, offered as `alias` only while the server lists `remote`
/// with an input schema whose [hash](CatalogTool::schema_hash) is `schema`.
#[derive(Clone, Debug)]
pub struct Pin {
    pub alias: String,
    pub remote: String,
    pub description: String,
    pub effects: Vec<ToolEffect>,
    pub schema: String,
}

/// Why a request to a server failed.
#[derive(Debug, Eq, PartialEq)]
pub enum Failure {
    /// The child did not start, or closed or exited.
    Unreachable,
    /// No reply in time; the child was ended.
    Timeout,
    /// The listing named a cursor it had named before.
    RepeatedCursor,
    TooManyPages,
    TooManyTools,
    /// The tool is not offered by the current listing.
    Withheld(Withheld),
    /// The codec refused the request or the reply. A refused reply ended
    /// the child, except a remote error or a request for input.
    Mcp(McpError),
}

/// Why a pinned tool is not offered.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Withheld {
    /// The listing does not name it.
    Missing,
    /// Its input schema does not match the pin.
    Changed,
    /// The codec refused to bind it.
    Invalid,
}

/// What the current listing offers.
#[derive(Debug)]
pub struct Offer {
    pub tools: Vec<ToolDef>,
    /// Each pinned tool not offered, by alias.
    pub withheld: Vec<(String, Withheld)>,
}

/// One configured server and its child, if one is running.
pub struct Server<E: Env> {
    config: Config,
    pins: Vec<Pin>,
    env: E,
    child: Option<E::Process>,
    /// The bound tools of the running child, once listed.
    listing: Option<Listing>,
    next_id: u64,
}

struct Listing {
    tools: Vec<BoundTool>,
    withheld: Vec<(String, Withheld)>,
}

impl<E: Env> Server<E> {
    /// Starts nothing until the first request.
    pub fn new(config: Config, pins: Vec<Pin>, env: E) -> Self {
        Self {
            config,
            pins,
            env,
            child: None,
            listing: None,
            next_id: 1,
        }
    }

    /// The pinned tools the server lists now.
    pub fn offer(&mut self) -> Result<Offer, Failure> {
        let listing = self.listed()?;
        let offer = Offer {
            tools: listing
                .tools
                .iter()
                .map(|tool| tool.definition().clone())
                .collect(),
            withheld: listing.withheld.clone(),
        };
        self.listing = Some(listing);
        Ok(offer)
    }

    /// Calls the tool offered as `alias`.
    pub fn call(&mut self, alias: &str, arguments: Value) -> Result<ToolReply, Failure> {
        let listing = self.listed()?;
        let id = self.id();
        let request = match listing.tools.iter().find(|tool| alias_of(tool) == alias) {
            Some(tool) => client(&self.config)
                .call(id, tool, arguments)
                .map_err(Failure::Mcp),
            None => Err(Failure::Withheld(
                listing
                    .withheld
                    .iter()
                    .find(|(withheld, _)| withheld == alias)
                    .map_or(Withheld::Missing, |(_, why)| *why),
            )),
        };
        self.listing = Some(listing);
        self.exchange(request?)
    }

    /// The current child's listing, listing it first if it has none. The
    /// caller puts it back.
    fn listed(&mut self) -> Result<Listing, Failure> {
        if let Some(listing) = self.listing.take() {
            return Ok(listing);
        }
        let mut catalog = self.list()?;
        let mut listing = Listing {
            tools: Vec::new(),
            withheld: Vec::new(),
        };
        for pin in &self.pins {
            let bound = match catalog.iter().position(|tool| tool.name == pin.remote) {
                None => Err(Withheld::Missing),
                Some(at) if catalog[at].schema_hash() != pin.schema => Err(Withheld::Changed),
                Some(at) => catalog
                    .swap_remove(at)
                    .bind(
                        &self.config.id,
                        &pin.alias,
                        &pin.description,
                        pin.effects.clone(),
                    )
                    .map_err(|_| Withheld::Invalid),
            };
            match bound {
                Ok(tool) => listing.tools.push(tool),
                Err(why) => listing.withheld.push((pin.alias.clone(), why)),
            }
        }
        Ok(listing)
    }

    /// Every page of `tools/list`, within the page and tool bounds.
    fn list(&mut self) -> Result<Vec<CatalogTool>, Failure> {
        let mut tools = Vec::new();
        let mut cursors = BTreeSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..self.config.pages {
            let id = self.id();
            let request = client(&self.config)
                .list(&self.config.id, id, cursor.as_deref())
                .map_err(Failure::Mcp)?;
            let page = self.exchange(request)?;
            tools.extend(page.tools);
            if tools.len() > self.config.tools {
                return Err(Failure::TooManyTools);
            }
            match page.next_cursor {
                None => return Ok(tools),
                Some(next) if !cursors.insert(next.clone()) => {
                    return Err(Failure::RepeatedCursor);
                }
                next => cursor = next,
            }
        }
        Err(Failure::TooManyPages)
    }

    /// Sends `request` to the child, starting one if none runs, and waits
    /// for its reply. Ends the child unless the reply is one the protocol
    /// allows.
    fn exchange<T: DeserializeOwned>(&mut self, request: Request<T>) -> Result<T, Failure> {
        let mut process = match self.child.take() {
            Some(process) => process,
            None => {
                let spawn = Spawn {
                    argv: self.config.argv.clone(),
                    env: allowed(&self.config.allow),
                    max_line: MAX_MESSAGE_BYTES,
                };
                self.env.spawn(&spawn).map_err(|_| Failure::Unreachable)?
            }
        };
        let reply = match process
            .send(request.body().as_bytes())
            .and_then(|()| process.receive(self.config.timeout))
        {
            Ok(line) => request.decode(&line).map_err(Failure::Mcp),
            Err(EnvError::Timeout) => Err(Failure::Timeout),
            Err(EnvError::Oversized) => Err(Failure::Mcp(McpError::MessageSize)),
            Err(EnvError::Closed | EnvError::Spawn(_)) => Err(Failure::Unreachable),
        };
        let kept = matches!(
            reply,
            Ok(_)
                | Err(Failure::Mcp(
                    McpError::Remote { .. } | McpError::InputRequired
                ))
        );
        if kept {
            self.child = Some(process);
        } else {
            self.listing = None;
        }
        reply
    }

    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }
}

fn client(config: &Config) -> Client<'_> {
    Client {
        name: &config.client.0,
        version: &config.client.1,
    }
}

fn alias_of(tool: &BoundTool) -> &str {
    &tool.definition().spec().name
}

/// The allowed variables June's own environment holds.
fn allowed(names: &[String]) -> Vec<(String, String)> {
    names
        .iter()
        .filter_map(|name| Some((name.clone(), std::env::var(name).ok()?)))
        .collect()
}
