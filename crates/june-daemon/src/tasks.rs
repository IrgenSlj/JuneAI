//! Tasks over HTTP. A start compiles a node of the vault's skill library
//! for the chosen model, takes the conversation's journal and runs the task
//! on a blocking thread through the owner, with the vault's receipt log as
//! its gate. One task runs per conversation; its items reach clients on the
//! conversation's event stream. With `"continue": true` the task carries
//! the conversation's earlier turns on the same node. An interrupt turns
//! the task's switch on; a steer hands it the person's words. A routine's
//! slot starts the same way, through the slot's claim, with no person to
//! answer it. A preview either leaves waits in the outbox for the person's
//! decision.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

use june_agent::Outcome as RunOutcome;
use june_harness::schedule::Slot;
use june_harness::task::{Open, Outcome};
use june_protocol::LeftOut;
use serde_json::Value;
use tokio::runtime::Handle;
use tokio::sync::{Notify, oneshot, watch};

use crate::catalog::Routine;
use crate::chat::Chat;
use crate::frames::Frames;
use crate::live::Hub;
use crate::owner::{Conversation, Fault, Ports, ProviderModel, ReceiptLog, Steer, Stopped};
use crate::web::HttpError;
use crate::{config, held, news, own, readiness, summaries, transcript, vault};

/// How the person reaches a running task.
struct Reach {
    /// Turned on to stop it.
    switch: watch::Sender<bool>,
    /// Takes words for it; none for a task that asks no model.
    steers: Option<Sender<Steer>>,
}

/// Each conversation with a running task.
#[derive(Default)]
pub struct Running {
    tasks: Mutex<HashMap<String, Reach>>,
    /// How many have answered and still listen to what they were told.
    listening: AtomicUsize,
    /// Woken as each task lets go of its conversation, and once it has
    /// listened.
    ended: Notify,
    /// Turned on as June closes.
    closing: watch::Sender<bool>,
}

/// Held by a task that listens, so that June closes no vault it may write to.
struct Listening(Arc<Running>);

impl Drop for Listening {
    fn drop(&mut self) {
        self.0.listening.fetch_sub(1, SeqCst);
        self.0.ended.notify_waiters();
    }
}

/// Held while a task is made ready: a start that fails, or is dropped as June
/// closes, leaves no task behind that nobody ends.
struct Starting(Option<(Arc<Running>, String)>);

impl Starting {
    /// The task runs, and ends itself.
    fn runs(mut self) {
        self.0 = None;
    }
}

impl Drop for Starting {
    fn drop(&mut self) {
        if let Some((running, id)) = self.0.take() {
            running.end(&id);
        }
    }
}

impl Running {
    fn tasks(&self) -> std::sync::MutexGuard<'_, HashMap<String, Reach>> {
        self.tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn end(&self, id: &str) {
        self.tasks().remove(id);
        self.ended.notify_waiters();
    }

    /// Lets a task that has answered go on to listen; none once June closes.
    fn listen(self: Arc<Self>) -> Option<Listening> {
        // Counted before it looks, for `stop_all` counts after it said so.
        self.listening.fetch_add(1, SeqCst);
        let held = Listening(self);
        let closing = *held.0.closing.borrow();
        (!closing).then_some(held)
    }

    /// Asks every running task to stop and returns once each has written
    /// its thread and listens no more, so a closing daemon loses no turn and
    /// writes nothing after it let go of the vault.
    pub async fn stop_all(&self) {
        self.closing.send_replace(true);
        loop {
            let mut ended = std::pin::pin!(self.ended.notified());
            ended.as_mut().enable();
            {
                let tasks = self.tasks();
                if tasks.is_empty() && self.listening.load(SeqCst) == 0 {
                    return;
                }
                for task in tasks.values() {
                    task.switch.send_replace(true);
                }
            }
            ended.await;
        }
    }

    /// The conversations in which a task runs now.
    pub(crate) fn ids(&self) -> Vec<String> {
        let mut ids: Vec<_> = self.tasks().keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Asks the task running on conversation `id` to stop.
    pub fn interrupt(&self, id: &str) -> Result<(), HttpError> {
        match self.tasks().get(id) {
            Some(task) => {
                task.switch.send_replace(true);
                Ok(())
            }
            None => Err(HttpError::new(409, NOTHING_RUNS)),
        }
    }

    /// Hands `text` to the task running on conversation `id`. Returns once
    /// the task has read it, or was stopped or failed before: whether it
    /// was read. A task that is complete runs no more.
    pub async fn steer(&self, id: &str, text: &str) -> Result<bool, HttpError> {
        let text = text.trim().to_owned();
        if text.is_empty() {
            return Err(HttpError::new(400, "the message is empty"));
        }
        let (read, told) = oneshot::channel();
        let steer = Steer { text, read };
        let taken = self
            .tasks()
            .get(id)
            .and_then(|task| task.steers.as_ref())
            .is_some_and(|steers| steers.send(steer).is_ok());
        match told.await {
            Ok(true) => Ok(true),
            Err(_) if taken => Ok(false),
            _ => Err(HttpError::new(409, NOTHING_RUNS)),
        }
    }
}

const NOTHING_RUNS: &str = "no task is running in this conversation";

mod facts;
mod launch;
mod listen;
mod outbox;
mod prepare;
mod reads;
mod run;
mod sum;
mod turn;
mod visit;
use launch::launch;
pub(crate) use listen::resume;
pub(crate) use outbox::decide;
use prepare::Start;
pub(crate) use turn::preview;
pub(crate) use visit::{call as visitor_call, tools as visitor_tools, visit};

/// Starts a task on conversation `id` in the vault at `root`. It returns
/// once the conversation is held and its switch registered, so a second
/// start gets 409 and an interrupt reaches the task. The model of a task
/// with a message is the person's choice, which their clients go on with.
pub async fn start(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    id: String,
    body: &Value,
) -> Result<LeftOut, HttpError> {
    let start = Start::parse(body)?;
    let asked = start.request.is_some();
    let choice = asked.then(|| (start.route.clone(), start.model.clone()));
    let started = launch(chat, running, hub, root, id, start, None).await?;
    if let Some((route, model)) = choice {
        config::remember_choice(&chat.config_dir, &route, &model).await;
    }
    Ok(started.unwrap_or_default())
}

pub async fn send_turn(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    id: String,
    body: &Value,
) -> Result<tokio::sync::mpsc::Receiver<bytes::Bytes>, HttpError> {
    let start = Start::turn(body)?;
    let (frames, receiver) = Frames::channel();
    if start
        .request
        .as_deref()
        .is_none_or(|text| text.trim().is_empty())
    {
        frames.failure("input", "the message is empty").await;
    } else {
        launch(chat, running, hub, root, id, start, Some(frames)).await?;
    }
    Ok(receiver)
}

/// Starts `routine`'s task in `slot`'s conversation, compiled against the
/// grants and budgets of now, and returns whether it did. A slot already
/// claimed, still running, or erased, starts nothing, and one look at the
/// vault says so before anything is compiled; a refusal claims nothing, so
/// a later wake in the window may start it.
pub async fn wake(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    routine: &Routine,
    slot: Slot,
) -> Result<Woken, HttpError> {
    let claimed = Conversation::claimed(&root, &slot).await;
    if claimed.map_err(HttpError::internal)? {
        return Ok(Woken::Before);
    }
    // It never stands before the person's message: a task that ends wakes it.
    // Nor does it add to what strains the computer: the loop looks again
    // within a minute.
    if chat.preset(&routine.route)?.route.is_local() {
        if chat.load.is_taken() {
            return Ok(Woken::Waits("June was busy with something else"));
        }
        if let Some(why) = chat.look().await.strain() {
            return Ok(Woken::Waits(why));
        }
    }
    let id = slot.conversation().to_owned();
    let start = Start::routine(routine, slot);
    match launch(chat, running, hub, root, id, start, None).await {
        Err(refused) if refused.status == 409 => {
            Ok(Woken::Waits("June was busy with something else"))
        }
        Err(refused) if refused.status == TOO_BIG => {
            Ok(Woken::Waits("its model did not fit in the memory"))
        }
        Err(refused) if refused.status == ELSEWHERE => {
            Ok(Woken::Waits("its model does not run on this computer"))
        }
        started => started.map(|started| match started {
            Some(_) => Woken::Started,
            None => Woken::Before,
        }),
    }
}

/// What came of waking a routine.
pub enum Woken {
    Started,
    /// Its slot started a task before.
    Before,
    /// It may start later in its slot; until then, this is why it did not.
    Waits(&'static str),
}

/// Starts the routine that was skipped in conversation `id`, now that the
/// person asks for it: with the same rights, but whatever strains the
/// computer.
pub async fn run_skipped(
    chat: &Arc<Chat>,
    running: Arc<Running>,
    hub: Arc<Hub>,
    root: PathBuf,
    id: &str,
) -> Result<(), HttpError> {
    let gone = || HttpError::new(404, "no routine waits here to be run");
    let skipped = news::skipped(&root, id).await;
    let routine = skipped.map_err(HttpError::internal)?.ok_or_else(gone)?;
    let mut routines = chat.catalog.routines();
    let routine = routines.find(|known| known.id == routine);
    let start = Start::routine(routine.ok_or_else(gone)?, Slot::named(id).ok_or_else(gone)?);
    launch(chat, running, hub, root.clone(), id.to_owned(), start, None).await?;
    news::ran(&root, id).await.map_err(HttpError::internal)
}

/// The status of a task whose model does not fit in the memory.
const TOO_BIG: u16 = 507;
/// The status of a task whose model does not run on this computer.
const ELSEWHERE: u16 = 403;

/// Why a conversation could not be taken.
fn not_opened(error: io::Error) -> HttpError {
    match error.kind() {
        io::ErrorKind::WouldBlock => HttpError::new(409, "a task is running in this conversation"),
        io::ErrorKind::InvalidInput => HttpError::new(400, error.to_string()),
        _ => HttpError::internal(error),
    }
}
