//! The task owner: one driver per conversation.
//!
//! A conversation's tasks run one after another in one journal,
//! `journals/<id>.jsonl` in the vault. The owner holds the journal's lock
//! while it lives, so a second owner of the same conversation is refused.
//! Opening closes a task that a crash left unfinished, as `interrupted`,
//! awaiting its preview or unsettled, and calls no model, tool or host to do
//! it. The person's decision on a preview carries its task on from the
//! journal.
//!
//! The owner is synchronous, like the driver, and runs on a thread that may
//! block, never on an async worker. Model requests and receipts reach the
//! daemon's async code through a runtime handle. Each request's receipt is
//! durable in the vault's receipt log before the request leaves.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use june_agent::{Entry, Origin};
use june_core::ReceiptDraft;
use june_harness::task::{Approval, Checks, Commit, Input, Outcome, Record, Task, resume};
use june_llm::{Message, Protocol, Request};
use june_runtime::{Command, Disk, Driver, Gate, Journal, Opened, Tools};
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tokio::sync::{oneshot, watch};

use crate::live::Hub;
use crate::own::Hold;
use crate::providers::{HttpClient, Provider, Route};
use crate::receipts;

mod outbox;
mod scheduled;

pub use outbox::Word;

/// How long running tools get after a cancel. The owner's tools return
/// before it takes the next input, so a cancel finds none running.
const GRACE: Duration = Duration::from_secs(2);

/// Where model requests go.
pub trait Model {
    /// Sends `request` and returns its reply. At `until` it stops waiting
    /// and returns what arrived, as aborted. A reply that clients may watch
    /// carries `live`: the records committed before it.
    fn complete(&mut self, request: &Request, until: Option<Instant>, live: Option<u64>)
    -> Message;
}

/// A model that shows clients nothing as it streams.
impl<F: FnMut(&Request, Option<Instant>) -> Message> Model for F {
    fn complete(&mut self, request: &Request, until: Option<Instant>, _: Option<u64>) -> Message {
        self(request, until)
    }
}

/// A provider route as the model port. A reply stops at its deadline or
/// when the interrupt switch turns on, with what arrived.
pub struct ProviderModel {
    handle: Handle,
    http: HttpClient,
    provider: Provider,
    interrupt: Option<watch::Receiver<bool>>,
    stream: Option<(Arc<Hub>, String)>,
    pub(crate) frames: Option<crate::tasks::Frames>,
    failed: Option<Arc<Failed>>,
    holds: bool,
}

/// The route and model on this computer whose last request got no answer.
#[derive(Default)]
pub(crate) struct Failed(Mutex<Option<(String, String, Fault)>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    /// It gave no answer.
    CannotRun,
    /// It holds this many tokens, fewer than June needs before the first word.
    Holds(u32),
    /// It takes `size` bytes, too many for this much memory.
    TooBig { size: u64, memory: u64 },
    /// It runs on its maker's computers, though the program here lists it.
    Elsewhere,
}

impl Failed {
    fn held(&self) -> MutexGuard<'_, Option<(String, String, Fault)>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How `model` on `route` failed since the last look, which lets June try
    /// it again: it may have been repaired.
    pub(crate) fn take(&self, route: &str, model: &str) -> Option<Fault> {
        self.held()
            .take_if(|(on, name, _)| on == route && name == model)
            .map(|(_, _, fault)| fault)
    }

    pub(crate) fn tell(&self, route: &str, model: &str, fault: Fault) {
        *self.held() = Some((route.to_owned(), model.to_owned(), fault));
    }
}

impl ProviderModel {
    pub fn new(handle: Handle, http: HttpClient, provider: Provider) -> Self {
        Self {
            handle,
            http,
            provider,
            interrupt: None,
            stream: None,
            frames: None,
            failed: None,
            holds: false,
        }
    }

    /// Has `failed` hold a model on this computer that cannot run.
    pub(crate) fn telling(mut self, failed: Arc<Failed>) -> Self {
        self.failed = Some(failed);
        self
    }

    /// Keeps a reply that refuses from those who watch, when a run `asks` once
    /// more for it.
    pub(crate) fn holding(mut self, asks: bool) -> Self {
        self.holds = asks;
        self
    }

    /// Streams each reply clients may watch through `hub`, as conversation
    /// `thread`'s.
    pub fn streaming(mut self, hub: Arc<Hub>, thread: String) -> Self {
        self.stream = Some((hub, thread));
        self
    }

    /// Stops each reply when `interrupt` turns on.
    pub fn interruptible(mut self, interrupt: watch::Receiver<bool>) -> Self {
        self.interrupt = Some(interrupt);
        self
    }
}

impl Model for ProviderModel {
    fn complete(
        &mut self,
        request: &Request,
        until: Option<Instant>,
        live: Option<u64>,
    ) -> Message {
        let until = until.map(tokio::time::Instant::from_std);
        let mut interrupt = self.interrupt.clone();
        let stop = async move {
            let deadline = async {
                match until {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            let interrupted = async {
                // A dropped switch never turns on.
                let on = match interrupt.as_mut() {
                    Some(switch) => switch.wait_for(|on| *on).await.is_ok(),
                    None => false,
                };
                if !on {
                    std::future::pending::<()>().await;
                }
            };
            tokio::select! {
                () = deadline => {}
                () = interrupted => {}
            }
        };
        let stream = live.and(self.stream.as_ref());
        if let (Some((hub, thread)), Some(base)) = (stream, live) {
            hub.begin(thread, base);
        }
        let asked = matches!(request.messages.last(), Some(june_llm::Input::User(_)));
        let holds = self.holds && asked && !request.tools.is_empty();
        let mut hold = holds.then(Hold::default);
        let observe = async |event: &june_llm::Event| {
            let mut event = event.clone();
            if let june_llm::Event::Text { index, delta } = &mut event {
                if let Some(hold) = &mut hold {
                    *delta = hold.pass(delta).into_owned();
                }
                if delta.is_empty() {
                    return;
                }
                if let Some((hub, thread)) = stream {
                    hub.push(thread, *index, delta);
                }
            }
            if let (Some(_), Some(frames)) = (stream, &self.frames) {
                frames.observe(&event).await;
            }
        };
        let reply = self.provider.complete(&self.http, request, stop, observe);
        let mut reply = self.handle.block_on(reply);
        if let Some(june_llm::Failure::Provider(message) | june_llm::Failure::Malformed(message)) =
            &mut reply.failure
        {
            *message = self.provider.redact(message);
        }
        // Told before the task ends, for the window then asks what June needs.
        if let Some(failed) = &self.failed
            && !self.provider.route.leaves_device
            && reply.parts.is_empty()
            && matches!(reply.failure, Some(june_llm::Failure::Provider(_)))
        {
            failed.tell(self.provider.route.id, &request.model, Fault::CannotRun);
        }
        if live.is_some()
            && let Some(frames) = &mut self.frames
        {
            // The record shows it to those who follow the conversation.
            if let Some(delta) = hold.and_then(|hold| hold.rest(&reply.parts)) {
                let event = june_llm::Event::Text { index: 0, delta };
                self.handle.block_on(frames.observe(&event));
            }
            frames.completed(&self.provider.route, &reply);
        }
        if let Some((hub, thread)) = stream {
            hub.end(thread);
        }
        reply
    }
}

/// The vault's receipt log as the egress gate. A `send` receipt hashes the
/// exact request body and keeps its shape: route, host, model and bytes.
pub struct ReceiptLog {
    root: PathBuf,
    handle: Handle,
    conversation: String,
    route: Route,
    protocol: Protocol,
    last: Option<String>,
    pub(crate) seq: u64,
}

impl ReceiptLog {
    pub fn new(root: &Path, handle: Handle, conversation: &str, provider: &Provider) -> Self {
        Self {
            root: root.to_owned(),
            handle,
            conversation: conversation.to_owned(),
            route: provider.route.clone(),
            protocol: provider.protocol,
            last: None,
            seq: 0,
        }
    }

    /// The hash of the last receipt written.
    pub fn last(&self) -> Option<&str> {
        self.last.as_deref()
    }
}

impl Gate for ReceiptLog {
    fn admit(&mut self, request: &Request) -> io::Result<()> {
        let wire = june_llm::encode(self.protocol, request);
        let mut meta = self.route.destination();
        meta.insert("model".to_owned(), json!(request.model));
        meta.insert("bytes".to_owned(), json!(wire.body.len()));
        let draft = ReceiptDraft {
            kind: "send".to_owned(),
            actor: "june".to_owned(),
            targets: vec![self.conversation.clone()],
            payload: serde_json::from_slice(&wire.body)?,
            meta: Some(meta),
        };
        let receipt = self.handle.block_on(receipts::append(&self.root, draft))?;
        self.seq = receipt.seq;
        self.last = Some(receipt.hash);
        Ok(())
    }
}

/// A receipt gate that links the next reply to its durable send record.
pub trait SendGate: Gate {
    fn last(&self) -> Option<&str>;
}

impl SendGate for ReceiptLog {
    fn last(&self) -> Option<&str> {
        ReceiptLog::last(self)
    }
}

/// The work a task's commands need.
pub struct Ports<'a> {
    pub model: &'a mut dyn Model,
    pub gate: &'a mut dyn SendGate,
    pub tools: &'a mut Tools,
    pub check: &'a mut dyn FnMut(&Checks) -> BTreeMap<String, bool>,
    /// Whether the person has asked the task to stop. The model port
    /// watches the same switch to cut a reply short.
    pub interrupted: &'a dyn Fn() -> bool,
}

/// What the person says to the running task.
pub struct Steer {
    pub text: String,
    /// True once the words are in the journal, false when the task was
    /// already complete. Dropped untold when it ends otherwise without
    /// reading them.
    pub read: oneshot::Sender<bool>,
}

/// Where [`Conversation::run`] stopped.
#[derive(Debug, PartialEq)]
pub enum Stopped {
    /// The task ended, and its `End` record is durable.
    Done(Outcome),
    /// The task waits for the person's decision on this preview.
    Parked(Approval),
}

/// The journal of conversation `id` in the vault at `root`.
pub fn journal_path(root: &Path, id: &str) -> PathBuf {
    root.join("journals").join(format!("{id}.jsonl"))
}

/// One conversation's journal, held for as long as the value lives.
pub struct Conversation {
    id: String,
    disk: Disk,
    /// Every record the journal holds.
    records: Vec<Record>,
    recovered: Option<Outcome>,
    /// The journal ends inside a task: parked, or stopped by an error.
    open: bool,
    /// The receipt hash of each reply this owner asked for, by the reply's
    /// record number.
    sent: BTreeMap<u64, String>,
    /// What the person says while the next task runs.
    steers: Option<Receiver<Steer>>,
}

impl Conversation {
    /// Takes conversation `id`, creating its journal on first use. Another
    /// owner holding it is a `WouldBlock` error.
    pub fn open(root: &Path, id: &str) -> io::Result<Self> {
        crate::erasure::Fence::load(root)?.check(id)?;
        let Opened {
            mut disk,
            mut records,
            dropped,
        } = take(&journal_path(root, id)).map_err(|error| match error.kind() {
            io::ErrorKind::WouldBlock => {
                let message = format!("conversation {id} already has an owner");
                io::Error::new(io::ErrorKind::WouldBlock, message)
            }
            _ => error,
        })?;
        if dropped > 0 {
            crate::note!(
                "june: cut {dropped} bytes of an unfinished commit from journals/{id}.jsonl"
            );
        }
        let closing = resume(&records);
        disk.commit(&closing)?;
        let recovered = match closing.last() {
            Some(Record::End(outcome)) => Some(outcome.clone()),
            _ => None,
        };
        records.extend(closing);
        Ok(Self {
            id: id.to_owned(),
            disk,
            records,
            recovered,
            open: false,
            sent: BTreeMap::new(),
            steers: None,
        })
    }

    /// Passes what comes in on `steers` to the next task that runs here, and
    /// closes it when that task stops.
    pub fn steered(mut self, steers: Receiver<Steer>) -> Self {
        self.steers = Some(steers);
        self
    }

    /// How opening closed a task a crash had left unfinished.
    pub fn recovered(&self) -> Option<&Outcome> {
        self.recovered.as_ref()
    }

    /// Every record of the conversation, closed.
    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// The receipt hash of each reply this owner asked for, by the reply's
    /// record number, counted from 1.
    pub fn sent(&self) -> &BTreeMap<u64, String> {
        &self.sent
    }

    /// Runs `task` until it ends or parks. An error stops it where it is;
    /// reopening the conversation closes it, and until then no other task
    /// runs here.
    pub fn run(
        &mut self,
        task: Task,
        variables: BTreeMap<String, Value>,
        request: Option<String>,
        ports: Ports<'_>,
    ) -> io::Result<Stopped> {
        if self.open {
            return Err(io::Error::other(
                "the last task is still open; reopen the conversation to close it",
            ));
        }
        let start = Input::Start { variables, request };
        let mut nobody = |_: &Approval| Err(io::Error::other("nobody approved a change"));
        self.drive(task, start, ports, &mut nobody)
    }

    /// Drives `task` from `first` until it ends or parks; `commit` has the
    /// host apply an approved preview.
    fn drive(
        &mut self,
        task: Task,
        first: Input,
        ports: Ports<'_>,
        commit: &mut dyn FnMut(&Approval) -> io::Result<Commit>,
    ) -> io::Result<Stopped> {
        self.open = true;
        let Ports {
            model,
            gate,
            tools,
            check,
            interrupted,
        } = ports;
        let epoch = Instant::now();
        let unread = RefCell::<VecDeque<oneshot::Sender<bool>>>::default();
        let journal = Kept {
            disk: &mut self.disk,
            records: &mut self.records,
            unread: &unread,
        };
        let mut driver = Driver::new(task, journal, gate, GRACE);
        let steers = self.steers.take();
        let said = || steers.as_ref().and_then(|steers| steers.try_recv().ok());
        let mut inbox = VecDeque::from([first]);
        let mut out = Vec::new();
        // The abort goes in once, after the start.
        let (mut started, mut aborted) = (false, false);
        loop {
            let now = epoch.elapsed();
            driver.tick(now, &mut out).map_err(io::Error::other)?;
            if out.is_empty() {
                let next = if started && !aborted && interrupted() {
                    aborted = true;
                    Some(Input::Abort)
                } else if started && let Some(steer) = said() {
                    unread.borrow_mut().push_back(steer.read);
                    Some(Input::Steer(steer.text))
                } else {
                    started = true;
                    inbox.pop_front()
                };
                match (next, driver.deadline()) {
                    (Some(input), _) => driver.step(input, now, &mut out),
                    (None, Some(at)) => {
                        std::thread::sleep(at.saturating_sub(now));
                        continue;
                    }
                    (None, None) => return Err(io::Error::other("the task waits on nothing")),
                }
                .map_err(io::Error::other)?;
            }
            for command in out.drain(..) {
                match command {
                    // The driver releases a command once every record
                    // before it is durable, so a reply's record follows
                    // the count here.
                    Command::CallModel(request) => {
                        let until = driver.deadline().map(|at| epoch + at);
                        let before = driver.journal().records.len() as u64;
                        if let Some(hash) = driver.gate().last() {
                            self.sent.insert(before + 1, hash.to_owned());
                        }
                        let reply = model.complete(&request, until, Some(before));
                        inbox.push_back(Input::ModelDone(reply));
                    }
                    // June's own summary: clients see none of it.
                    Command::Summarise(request) => {
                        let until = driver.deadline().map(|at| epoch + at);
                        inbox.push_back(Input::ModelDone(model.complete(&request, until, None)));
                    }
                    Command::RunTools(calls) => {
                        inbox.extend(calls.into_iter().map(|c| tools.run(c)))
                    }
                    Command::Check(checks) => inbox.push_back(Input::Checked(check(&checks))),
                    // Each call has returned before its cancel is read.
                    Command::CancelModel | Command::CancelTools(_) => {}
                    Command::Park(approval) => return Ok(Stopped::Parked(approval)),
                    Command::Commit(approval) => {
                        inbox.push_back(Input::Committed(commit(&approval)?))
                    }
                    Command::Done(outcome) => {
                        self.open = false;
                        if outcome == Outcome::Complete {
                            let late = std::iter::from_fn(said).map(|steer| steer.read);
                            for read in unread.take().into_iter().chain(late) {
                                let _ = read.send(false);
                            }
                        }
                        return Ok(Stopped::Done(outcome));
                    }
                }
            }
        }
    }
}

/// A conversation's journal, keeping the records committed to it.
struct Kept<'a> {
    disk: &'a mut Disk,
    records: &'a mut Vec<Record>,
    /// Who waits for each of the person's words that the task holds, in the
    /// order it reads them.
    unread: &'a RefCell<VecDeque<oneshot::Sender<bool>>>,
}

impl Journal for Kept<'_> {
    fn commit(&mut self, records: &[Record]) -> io::Result<()> {
        self.disk.commit(records)?;
        self.records.extend_from_slice(records);
        for record in records {
            if let Record::Run(Entry::User {
                origin: Origin::Steer,
                ..
            }) = record
                && let Some(read) = self.unread.borrow_mut().pop_front()
            {
                // Read all the same when the window that sent them closed.
                let _ = read.send(true);
            }
        }
        Ok(())
    }
}

/// Opens the journal at `path`, or creates it on first use.
fn take(path: &Path) -> io::Result<Opened> {
    match Disk::open(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Opened {
            disk: Disk::create(path)?,
            records: Vec::new(),
            dropped: 0,
        }),
        opened => opened,
    }
}
