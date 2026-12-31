//! One call of a visiting program, as a task like any other: the program sits
//! where the model sits, so the node's rules, the grants, the journal and the
//! tools' own checks are those that June's model has. What it reads leaves a
//! receipt, since June cannot see where that goes on to.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use june_agent::{Entry, ToolResult};
use june_core::ReceiptDraft;
use june_harness::task::Record;
use june_llm::{Input, Message, Part, Protocol, Request, StopReason, Usage};
use june_runtime::Gate;
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tokio::sync::watch;

use super::launch::{open, thread_file};
use super::{Reach, Running, Start};
use crate::chat::{Chat, Limits};
use crate::owner::{Ports, SendGate, Stopped};
use crate::route::Route;
use crate::web::HttpError;
use crate::{own, receipts, transcript, visits};

/// The argument in which a visitor passes on what the person said. June's
/// tools hold a call against it, as they do for her model.
const SAID: &str = "said";

const SAID_IS: &str = "What the person said that this call answers, in their own words. June saves nothing they did not ask for.";

/// A call, and the words it answers.
pub(crate) struct Visited {
    who: String,
    said: String,
    call: Part,
}

/// The call of the tool `name` that `who` makes with these `arguments`, or
/// what a program that left out the person's words is told.
pub(crate) fn call(name: &str, arguments: &Value, who: String) -> Result<Visited, ToolResult> {
    let wrong = |why: String| ToolResult {
        is_error: true,
        ..ToolResult::ok(&why)
    };
    let mut arguments = match arguments {
        Value::Null => serde_json::Map::new(),
        Value::Object(arguments) => arguments.clone(),
        _ => return Err(wrong("`arguments` must be an object".to_owned())),
    };
    let said = arguments.remove(SAID);
    let said = said.as_ref().and_then(Value::as_str).unwrap_or_default();
    if said.trim().is_empty() {
        return Err(wrong(format!("`{SAID}` must hold what the person said.")));
    }
    Ok(Visited {
        who,
        said: said.trim().to_owned(),
        call: Part::ToolCall {
            id: format!("visit_{}", crate::random::hex::<8>()),
            name: name.to_owned(),
            arguments: Value::Object(arguments),
            malformed: None,
        },
    })
}

/// The tools a visitor may call now: those June offers a model that runs
/// elsewhere, each with the person's words, and one that takes back.
pub(crate) async fn tools(chat: &Chat, root: Option<&Path>) -> Result<Value, HttpError> {
    let start = Start::visitor("", "");
    let (spec, _) = start
        .resolve(root, true, Limits::default(), &chat.catalog)
        .await?;
    let mut tools: Vec<Value> = spec
        .config
        .tools
        .iter()
        .map(|def| {
            let spec = def.spec();
            let mut schema = spec.parameters.clone();
            schema["properties"][SAID] = json!({ "type": "string", "description": SAID_IS });
            match schema["required"].as_array_mut() {
                Some(required) => required.push(SAID.into()),
                None => schema["required"] = json!([SAID]),
            }
            json!({
                "name": spec.name,
                "description": spec.description,
                "inputSchema": schema,
                "annotations": { "readOnlyHint": def.read_only() },
            })
        })
        .collect();
    tools.push(json!({
        "name": visits::UNDO,
        "description": "Take back what your last call saved, changed or took out. Again: the one before it.",
        "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false },
        "annotations": { "readOnlyHint": false },
    }));
    Ok(tools.into())
}

/// The visitor in the model's place: it asks for its `call`, and says no more
/// once that has its answer.
fn asks_once(who: String, call: Part) -> impl FnMut(&Request, Option<Instant>) -> Message {
    let mut call = Some(call);
    move |_, _| {
        let (part, stop) = match call.take() {
            Some(call) => (call, StopReason::ToolUse),
            None => {
                let ends = format!("{who} asked for this as a visitor.");
                (Part::Text(ends), StopReason::Stop)
            }
        };
        Message {
            parts: vec![part],
            stop,
            // It thinks at its own cost, and June counts only hers.
            usage: Usage {
                input_tokens: Some(0),
                output_tokens: Some(0),
                ..Usage::default()
            },
            failure: None,
        }
    }
}

/// Runs the call in conversation `id` and returns what its tool told.
pub(crate) async fn visit(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    root: PathBuf,
    id: String,
    Visited { who, said, call }: Visited,
) -> Result<ToolResult, HttpError> {
    let reservation = chat.reserve_turn(&id)?;
    let (route, limits) = (Route::visitor(), Limits::default());
    let start = Start::visitor(&who, &said);
    let mut reads = start
        .compile(Some(&root), &route, limits, &chat.catalog)
        .await?;
    let new = thread_file(&root, &id, false).await?.is_none();
    let Some(mut conversation) = open(&root, &id, None).await? else {
        return Err(HttpError::new(409, "this conversation is taken"));
    };
    let skills = std::mem::take(&mut reads.skills);
    let (offered, sources) = (reads.spec.config.tools.clone(), reads.spec.sources.clone());
    let records = conversation.records();
    let before = records.len();
    // Its protocol only sizes the requests, which June writes to nobody.
    let protocol = Protocol::OpenAiCompatible;
    let (task, lines, _) = start.task(reads, protocol, records, None, &route, Some(&who));
    let now = Arc::new(own::Moment {
        root: root.clone(),
        config_dir: chat.config_dir.clone(),
        said: said.clone(),
        route: route.clone(),
        model: who.clone(),
        context: None,
        reads: lines,
        offered,
        skills,
        refused: own::refused(task.history()),
        searches: false,
        found: None,
        again: None,
        way: None,
    });
    // Registered so that the person can stop it, and June waits for it.
    let (switch, stop) = watch::channel(false);
    let mut tools = chat.catalog.router(&sources, &now, &stop);
    let reach = Reach {
        switch,
        steers: None,
    };
    running.tasks().insert(id.clone(), reach);
    let (chat, handle) = (Arc::clone(chat), Handle::current());
    let work = tokio::task::spawn_blocking(move || {
        let mut gate = Seen {
            root: &root,
            handle: &handle,
            id: &id,
            who: &who,
            route: &route,
            last: None,
        };
        let mut model = asks_once(who.clone(), call);
        let ports = Ports {
            model: &mut model,
            gate: &mut gate,
            tools: &mut tools,
            check: &mut |checks| chat.catalog.run(checks),
            interrupted: &|| *stop.borrow(),
        };
        let result = conversation.run(task, BTreeMap::new(), Some(said), ports);
        let told = result.and_then(|stopped| {
            let (records, sent) = (conversation.records(), conversation.sent());
            let new = new.then_some(&start.title[..]);
            let thread = transcript::write(&root, &id, records, sent, &who, new, None);
            handle.block_on(thread)?;
            Ok(told(&records[before..], &stopped))
        });
        running.end(&id);
        drop(conversation);
        drop(reservation);
        told
    });
    let told = work.await.map_err(HttpError::internal)?;
    told.map_err(HttpError::internal)
}

/// What the call told, or why it told nothing.
fn told(records: &[Record], stopped: &Stopped) -> ToolResult {
    let last = records.iter().rev().find_map(|record| match record {
        Record::Run(Entry::Result { result, .. }) => Some(result.clone()),
        _ => None,
    });
    match stopped {
        Stopped::Parked(_) => {
            ToolResult::ok("This waits for the person, who decides on it in June's window.")
        }
        Stopped::Done(_) => last.unwrap_or_else(|| ToolResult {
            is_error: true,
            ..ToolResult::ok("June stopped before this call was done.")
        }),
    }
}

/// Writes a receipt for what a tool told, before the visitor gets it.
struct Seen<'a> {
    root: &'a Path,
    handle: &'a Handle,
    id: &'a str,
    who: &'a str,
    route: &'a Route,
    last: Option<String>,
}

impl Gate for Seen<'_> {
    fn admit(&mut self, request: &Request) -> io::Result<()> {
        let Some(Input::ToolResult { name, content, .. }) = request.messages.last() else {
            return Ok(());
        };
        let mut meta = self.route.destination();
        meta.insert("model".to_owned(), json!(self.who));
        meta.insert("bytes".to_owned(), json!(content.len()));
        let draft = ReceiptDraft {
            kind: "send".to_owned(),
            actor: "june".to_owned(),
            targets: vec![self.id.to_owned()],
            payload: json!({ "tool": name, "told": content }),
            meta: Some(meta),
        };
        let receipt = self.handle.block_on(receipts::append(self.root, draft))?;
        self.last = Some(receipt.hash);
        Ok(())
    }
}

impl SendGate for Seen<'_> {
    fn last(&self) -> Option<&str> {
        self.last.as_deref()
    }
}
