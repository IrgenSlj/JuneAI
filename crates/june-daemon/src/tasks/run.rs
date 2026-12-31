//! A task from its first request to its end, on a thread of its own: the run,
//! its thread on the disk, the answer's last word to the person, and what
//! June hears in their message once they have it.

use std::collections::BTreeMap;

use june_core::Thread;
use june_harness::task::{Record, Task};
use june_runtime::Tools;
use serde_json::json;

use super::*;
use crate::chat::BusyGuard;
use crate::load;
use crate::net::HttpClient;
use crate::providers::{Provider, usage_fields};
use crate::unheard::Unheard;

/// Where a task runs, and on which model.
pub(super) struct Place {
    pub chat: Arc<Chat>,
    pub root: PathBuf,
    pub id: String,
    pub http: HttpClient,
    pub provider: Provider,
    pub model: String,
    pub handle: Handle,
}

/// A task that may start, with all it holds until it ends.
pub(super) struct Ready {
    pub place: Place,
    pub running: Arc<Running>,
    pub hub: Arc<Hub>,
    /// Turned on by the person, to stop it.
    pub interrupt: watch::Receiver<bool>,
    pub conversation: Conversation,
    pub task: Task,
    pub tools: Tools,
    pub variables: BTreeMap<String, Value>,
    pub request: Option<String>,
    /// The person's message whose answer streams; none for a task that
    /// nobody waits for here.
    pub turn: Option<turn::Turn>,
    /// The tokens the loaded model was found to hold.
    pub window: Option<u32>,
    /// It may ask the model once more without tools.
    pub asks_again: bool,
    /// The name of the thread it begins; none goes on with one.
    pub new: Option<String>,
    pub routine: bool,
    /// The message June may learn of the person from.
    pub told: Option<String>,
    /// What June sums up of the conversation, if she does.
    pub sum: Option<sum::Sum>,
    /// The computer's turn, for a model that runs on it.
    pub turn_here: Option<load::Turn>,
    pub reservation: BusyGuard,
}

impl Ready {
    /// Runs the task to its end.
    pub(super) fn run(self) {
        let Self {
            place,
            interrupt,
            mut conversation,
            mut tools,
            ..
        } = self;
        let (chat, handle) = (&place.chat, &place.handle);
        let first = self.task.history().is_empty();
        let mut gate = turn::Admission {
            log: place.log(),
            turn: self.turn,
            root: &place.root,
            route: &place.provider.route,
            handle,
        };
        let mut model = place
            .asker(interrupt.clone())
            .telling(Arc::clone(&chat.failed))
            .holding(self.asks_again)
            .streaming(self.hub, place.id.clone());
        model.frames = gate.turn.as_ref().map(|t| t.frames.clone());
        let ports = Ports {
            model: &mut model,
            gate: &mut gate,
            tools: &mut tools,
            check: &mut |checks| chat.catalog.run(checks),
            interrupted: &|| *interrupt.borrow(),
        };
        let result = conversation.run(self.task, self.variables, self.request, ports);
        let well = matches!(result, Ok(Stopped::Done(Outcome::Complete)));
        let oversized = matches!(
            result,
            Ok(Stopped::Done(Outcome::Open(Open::Run(
                RunOutcome::Oversized
            ))))
        );
        let waits = matches!(result, Ok(Stopped::Parked(_)));
        // Nothing was said yet, so no new conversation would fit either.
        if let Some(window) = self.window.filter(|_| oversized && first) {
            let route = place.provider.route.id;
            chat.failed.tell(route, &place.model, Fault::Holds(window));
        }
        // Write the thread while the owner still holds the journal. A
        // routine's silent slot keeps only its journal.
        let saved = match result {
            Err(error) => Err(error),
            Ok(Stopped::Done(Outcome::Silent)) if self.routine => Ok(None),
            Ok(_) => place
                .save(&conversation, self.new.as_deref(), &gate, &model)
                .map(Some),
        };
        // What a routine ended with waits until the person has seen it.
        if self.routine
            && matches!(saved, Ok(Some(_)))
            && let Err(error) = handle.block_on(news::hold(&place.root, &place.id))
        {
            let id = &place.id;
            crate::note!("june: the news of conversation {id} was not kept: {error}");
        }
        let told = self.told.filter(|_| well && self.turn_here.is_some());
        let told = told.filter(|_| !has_saved(conversation.records()));
        // Kept before June may let go of the vault, for her next start.
        let unheard = told.and_then(|told| listen::keep(&place, told));
        let sum = self.sum.filter(|_| well);
        let sum = sum.zip(saved.as_ref().ok().and_then(Option::as_ref));
        let sum = sum.map(|(sum, thread)| (sum.entries(thread, &conversation), sum));
        self.running.end(&place.id);
        drop(conversation);
        drop(self.reservation);
        place.answer(gate, model.frames.as_ref(), saved, oversized, waits);
        // It holds the answer's stream, which ends here and not once June has listened.
        drop(model);
        if self.turn_here.is_some()
            && let Some(listening) = self.running.listen()
        {
            // They have the answer by now, and may write on.
            let may = well && !*interrupt.borrow();
            let may = may && handle.block_on(chat.look()).strain().is_none();
            if let Some(unheard) = unheard {
                place.listen(&unheard, &listening, may);
            }
            if let Some((entries, sum)) = sum.filter(|_| may) {
                place.sum_up(&sum, &entries, &listening);
            }
            handle.block_on(chat.spare(&place.provider, &place.root));
        }
        drop(self.turn_here);
        // That, a fact it told, or a reminder it set, whose time may come
        // within the minute.
        chat.catalog.nudge();
    }
}

impl Place {
    pub(super) fn log(&self) -> ReceiptLog {
        ReceiptLog::new(&self.root, self.handle.clone(), &self.id, &self.provider)
    }

    /// The model, until `stop` turns on.
    pub(super) fn asker(&self, stop: watch::Receiver<bool>) -> ProviderModel {
        ProviderModel::new(
            self.handle.clone(),
            self.http.clone(),
            self.provider.clone(),
        )
        .interruptible(stop)
    }

    /// Writes what the conversation says into its thread, the last reply
    /// with its receipt and what it used.
    fn save(
        &self,
        conversation: &Conversation,
        new: Option<&str>,
        gate: &turn::Admission<'_>,
        model: &ProviderModel,
    ) -> io::Result<Thread> {
        let delivery = gate.log.last().zip(model.frames.as_ref());
        let delivery = delivery.map(|(hash, frames)| {
            let mut fields = usage_fields(frames.usage);
            fields.insert("receipt".into(), json!(gate.log.seq));
            fields.insert("route".into(), json!(self.provider.route.id));
            fields.insert("notes".into(), json!([]));
            (hash, fields)
        });
        self.handle.block_on(transcript::write(
            &self.root,
            &self.id,
            conversation.records(),
            conversation.sent(),
            &self.model,
            new,
            delivery,
        ))
    }

    /// Ends the person's stream with what came of their message.
    fn answer(
        &self,
        gate: turn::Admission<'_>,
        frames: Option<&Frames>,
        saved: io::Result<Option<Thread>>,
        oversized: bool,
        waits: bool,
    ) {
        let (handle, id) = (&self.handle, &self.id);
        match (gate.turn, frames, saved) {
            (Some(_), Some(frames), Ok(_)) if oversized => handle.block_on(frames.failure(
                "context",
                "your message and what June read for it are longer than this model can read, so June did not send them",
            )),
            (Some(turn), Some(frames), Ok(Some(_))) if waits => {
                handle.block_on(turn.wait(frames, &self.id, gate.route, &self.model))
            }
            (Some(turn), Some(frames), Ok(Some(thread))) => {
                handle.block_on(turn.finish(frames, &thread, gate.route, &self.model, gate.log.seq))
            }
            (Some(turn), _, Err(error)) => {
                handle.block_on(turn.frames.failure(turn.stage, &error.to_string()))
            }
            (_, _, Err(error)) => crate::note!("june: a task in conversation {id} stopped: {error}"),
            _ => {}
        }
    }

    /// Looks for facts of the person in what they told, if June `may`. What
    /// her closing cuts off stays for her next start.
    fn listen(&self, told: &Unheard, listening: &Listening, may: bool) {
        let (root, id) = (&self.root, &self.id);
        if may {
            let model = self.asker(listening.0.closing.subscribe());
            let heard = listen::listen(self, told, model)
                .and_then(|_| listen::ask(root, id, || listening.0.tasks().is_empty()));
            if let Err(error) = heard {
                crate::note!("june: a fact from conversation {id} was not kept: {error}");
            }
        }
        if !*listening.0.closing.borrow() {
            listen::done(self, told);
        }
    }

    /// Sums up what the conversation grows out of, until June closes or
    /// anyone wants the computer.
    fn sum_up(&self, sum: &sum::Sum, entries: &[june_agent::Entry], listening: &Listening) {
        let (closing, waiting) = (listening.0.closing.subscribe(), self.chat.load.waiting());
        let model = self.asker(sum::wanted(&self.handle, closing, waiting));
        if let Err(error) = sum.up(&self.root, &self.id, entries, model, self.log()) {
            let id = &self.id;
            crate::note!("june: conversation {id} was not summed up: {error}");
        }
    }
}

/// Whether a tool of June's saved something in the last exchange: the person
/// was told so, and need not judge the same as a fact.
fn has_saved(records: &[Record]) -> bool {
    let exchange = records.iter().rev();
    exchange
        .take_while(|record| !matches!(record, Record::Started { .. }))
        .any(|record| match record {
            Record::Run(june_agent::Entry::Result { result, .. }) => {
                let details = result.details.as_ref();
                details.is_some_and(|details| !details["undo"].is_null())
            }
            _ => false,
        })
}
