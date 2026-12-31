//! A program that the person added, at work: confined, and started anew for
//! each task that calls one of its tools.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use june_agent::{Call, ToolResult};
use june_harness::mcp::{CatalogTool, McpError};
use june_harness::task::{Approval, Commit};
use june_runtime::Answer;
#[cfg(target_os = "macos")]
use june_runtime::env::Confined as Walls;
#[cfg(not(target_os = "macos"))]
use june_runtime::env::Local as Walls;
use june_runtime::mcp::{Config, Failure, Pin, Server};
use serde_json::Value;
use tokio::sync::watch;

use super::halt::{Halting, Stop};
use super::way::{Errand, Way};
use super::{Program, Tool};

type Cage = Halting<Walls>;

/// How long June waits for a program: one that was just started, while the
/// person looks at the window, and one at work.
const LOOK: Duration = Duration::from_secs(15);
const WORK: Duration = Duration::from_secs(30);

/// The most letters of an answer that a model gets to read.
const MOST: usize = 8000;

/// The code of a call after which nobody can say what the program did.
pub(crate) const UNCLEAR: &str = "unclear";

/// All that the program at `program` offers now.
pub(super) fn listed(program: &Program) -> Result<Vec<CatalogTool>, String> {
    let mut server = open(program, Vec::new(), false, LOOK, never(), None)?;
    server.catalogue().map_err(|failure| match failure {
        Failure::Unreachable => {
            "June started it, and it ended without a word. It has no network and cannot start \
             another program; one that needs either does not work with June"
                .to_owned()
        }
        Failure::Timeout => "June started it and got no answer".to_owned(),
        Failure::Mcp(McpError::Remote { .. } | McpError::MessageSize) => {
            format!("June started it, and it did not tell its tools: {failure}")
        }
        _ => "June started it, but it does not answer as a program with tools (an MCP server) \
              does"
            .to_owned(),
    })
}

/// Nobody stops it before its time.
fn never() -> Stop {
    watch::channel(false).1
}

/// `program` behind its walls, which let it change its folder only if it
/// `acts`. It ends once `stop` is on.
fn open(
    program: &Program,
    pins: Vec<Pin>,
    acts: bool,
    timeout: Duration,
    stop: Stop,
    errand: Option<Arc<Errand>>,
) -> Result<Server<Cage>, String> {
    let mut reads: Vec<&Path> = program.reads.iter().map(AsRef::as_ref).collect();
    let folder = program.folder.as_deref();
    reads.extend(folder.filter(|_| !acts));
    let changes: Vec<&Path> = folder.filter(|_| acts).into_iter().collect();
    let env = walls(&reads, &changes)?;
    let config = Config {
        id: program.name.clone(),
        argv: program.argv.clone(),
        allow: Vec::new(),
        client: ("june".to_owned(), env!("CARGO_PKG_VERSION").to_owned()),
        pages: 8,
        tools: 64,
        timeout,
    };
    Ok(Server::new(config, pins, Halting { env, stop, errand }))
}

#[cfg(target_os = "macos")]
fn walls(reads: &[&Path], changes: &[&Path]) -> Result<Walls, String> {
    Walls::new(reads, changes).map_err(|error| format!("one of its folders is gone: {error}"))
}

#[cfg(not(target_os = "macos"))]
fn walls(_: &[&Path], _: &[&Path]) -> Result<Walls, String> {
    Err(
        "June adds programs only on a Mac for now: only there can it keep one to its folders"
            .into(),
    )
}

/// The same for a call to one of its tools, if it still is what was added.
fn started(
    program: &Program,
    tools: &[&Tool],
    acts: bool,
    stop: Stop,
    errand: Option<Arc<Errand>>,
) -> Result<Server<Cage>, String> {
    if !program.unchanged() {
        return Err(format!(
            "the program `{}` changed since the person added it, so June did not start it. They \
             can look at it again in the settings",
            program.name
        ));
    }
    let pins = tools.iter().map(|tool| Pin {
        alias: tool.name.clone(),
        remote: tool.remote.clone(),
        description: tool.words.clone(),
        effects: Vec::new(),
        schema: tool.schema.clone(),
    });
    open(program, pins.collect(), acts, WORK, stop, errand)
}

/// The tools of one program that only look something up, for one task. It is
/// started at the first call and ends with the task, or when that is stopped.
pub(crate) struct Reader {
    program: Arc<Program>,
    server: Option<Server<Cage>>,
    stop: Stop,
    errand: Arc<Errand>,
}

impl Reader {
    /// `way` leads to the internet, as far as `allows` says of an address now.
    pub fn new(
        program: Arc<Program>,
        stop: Stop,
        way: Option<Arc<Way>>,
        allows: impl Fn(&str) -> bool + Send + Sync + 'static,
    ) -> Self {
        let errand = Errand::new(way, program.name.clone(), Box::new(allows));
        Self {
            program,
            server: None,
            stop,
            errand: Arc::new(errand),
        }
    }

    fn answer(&mut self, call: &Call) -> Result<Answer, String> {
        let program = Arc::clone(&self.program);
        let reads: Vec<&Tool> = program.tools.iter().filter(|tool| tool.reads).collect();
        let tool = reads.iter().find(|tool| tool.name == call.name);
        let tool = tool.ok_or("the program does not have this tool")?;
        let mut server = match self.server.take() {
            Some(server) => server,
            None => {
                let errand = Some(Arc::clone(&self.errand));
                started(&program, &reads, false, self.stop.clone(), errand)?
            }
        };
        self.errand.begin(&tool.addresses, &call.arguments);
        let mut result = server.answer(&tool.name, &tool.remote, call.arguments.clone());
        self.server = Some(server);
        if let Some((end, _)) = result.content.char_indices().nth(MOST) {
            result.content.truncate(end);
            result
                .content
                .push_str("\n[June left out the rest: it is too long]");
        }
        result.structured = None;
        Ok(self.errand.end(&tool.name, &call.arguments, result))
    }
}

impl june_runtime::Tool for Reader {
    fn call(&mut self, call: &Call) -> Answer {
        let answer = self.answer(call);
        answer.unwrap_or_else(|why| Answer::Done(ToolResult::error(&format!("{why}."))))
    }
}

/// Calls the tool `name` of `program` as the person approved. A stop does not
/// cut it short: nobody could say what it had done by then.
pub(crate) fn act(program: &Program, name: &str, approval: &Approval) -> Commit {
    let refused = |code: &str| Commit::Refused { code: code.into() };
    let Some(tool) = program.tools.iter().find(|tool| tool.name == name) else {
        return refused("missing");
    };
    let Ok(arguments) = serde_json::from_str::<Value>(&approval.proposal) else {
        return refused("arguments");
    };
    let Ok(mut server) = started(program, &[tool], true, never(), None) else {
        return refused("changed");
    };
    // Until it has listed its tools, it was asked to do nothing.
    if server.offer().is_err() {
        return refused("not_started");
    }
    match server.call(name, arguments) {
        Ok(reply) if !reply.is_error => Commit::Done {
            revision: approval.revision + 1,
        },
        Err(Failure::Withheld(_) | Failure::Mcp(McpError::InvalidArguments)) => {
            refused("not_offered")
        }
        _ => refused(UNCLEAR),
    }
}
