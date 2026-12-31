//! A live conversation: what the window shows of it and what the person may
//! do with it. Each call to the daemon runs on a thread of its own, so the
//! window never waits and a stop does not queue behind a slow start.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use june_protocol::{
    Cue, Endpoint, Event, EventBody, Item, ItemId, ItemKind, LeftOut, OutboxId, decided,
};
use june_screen::day::Day;
use june_screen::models::{Fetch, Offers};
use june_screen::receipts::Record;
use june_screen::{Conversation, Eye, page};
use serde_json::{Value, json};

use crate::link::background::Runs;
use crate::link::daemon::Daemon;
use crate::link::http::{self, CallError};
use crate::link::{Link, Update};
use crate::turn::Act;

mod asks;
mod background;
mod carry;
mod cover;
mod day;
mod fetch;
mod models;
mod news;
mod receipts;
mod settings;
mod tools;
mod undo;
pub use carry::{Carry, Looked, Mine, Parts, Phrase, Private, Shut, Skill, Talks, Wish};
pub use cover::{Behind, Cover};
pub use day::Page as DayPage;
pub use models::{Change, Models};
pub use receipts::Receipts;
pub use tools::{New as NewTool, Tools};
pub use undo::Undo;

/// How long a call waits for the task before it to let go of the
/// conversation, which it holds a moment past its last event.
const LET_GO: Duration = Duration::from_secs(5);
const RETRY: Duration = Duration::from_millis(20);
/// Events this soon after the link opens tell what already happened.
const CATCH_UP: Duration = Duration::from_secs(1);
/// The node each message runs.
const NODE: &str = "chat";
const LOCAL: &str = "ollama";
/// The most of a first message that names its conversation, in characters.
const TITLE: usize = 60;
const UNREAD: &str = "June stopped before it read this message";

/// A model and the route to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub route: String,
    pub model: String,
}

/// The model that answers, and where it runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub choice: Choice,
    /// The provider's name.
    pub provider: String,
    pub leaves_device: bool,
}

/// How far the desk is with opening the vault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    Opening,
    /// No vault is open: June asks to use this folder.
    NeedsFolder(String),
    /// No daemon answers, for this reason.
    Stuck(String),
    /// No model is chosen and none runs on this computer.
    NeedsModel,
    /// This model cannot answer now, for this reason.
    Waits(Model, String),
    Ready(Model),
}

/// What can show in place of the conversation.
pub enum Drawer {
    Receipts(Receipts),
    Cover(Cover),
    Settings(Box<Models>),
    Carry(Box<Carry>),
    Day(DayPage),
}

/// A message that has left the field and is not in the conversation yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sent {
    pub text: String,
    /// It is for the task that runs, which reads it after its current step.
    pub waits: bool,
    /// June has it.
    taken: bool,
    /// The conversation shows it from the try before.
    again: bool,
}

/// What a call brought back.
enum Told {
    Phase(Phase),
    Checked(Checked),
    /// June refused the message to this model for want of something.
    Kept(Choice, Checked),
    /// A vault is open.
    Vault,
    /// How much of its work June shows, as it is saved.
    Settings(settings::Settings),
    /// The conversation to go on with.
    Last(String),
    /// The conversation a first message made.
    Made(String),
    Started {
        thread: String,
        left_out: LeftOut,
    },
    /// The skipped routine runs in this conversation.
    Ran(String),
    /// The task that runs has read the message.
    Read,
    NotSent(String),
    Decided(OutboxId, String, Option<String>),
    /// Whether what a call saved is taken back, or why June cannot tell.
    Undone(ItemId, Result<bool, String>),
    /// What can answer, or why it could not be read.
    Models(Result<Offers, String>),
    /// What came of a change to the key for `route`, and whether that key is
    /// gone.
    Key {
        route: String,
        said: String,
        gone: bool,
    },
    /// Ollama runs, or why it does not.
    Opened(Option<String>),
    /// How far a model is that Ollama fetches; none if it fetches none.
    Fetch(Option<Fetch>),
    /// Why June cannot tell, or did not begin.
    NotFetched(String),
    /// How June stands in the background, after a look or the `turn` that
    /// the person asked for.
    Background {
        runs: Result<Runs, String>,
        turn: Option<bool>,
    },
    /// The June in the background is of an older build.
    Older,
    /// The receipts of a conversation, or why they could not be read.
    Receipts(String, Result<Record, String>),
    /// The person's day, or why it could not be read.
    Day(Result<Day, String>),
    /// Something in the day has changed.
    DayMoved,
    /// What came of a `.june` file or a skill.
    Carry(carry::News),
    /// What came of a program the person adds.
    Tools(tools::News),
    Failed(String),
}

/// Whether June can answer with this model, or why not.
struct Checked {
    phase: Phase,
    /// What June cannot do now though it answers.
    limits: Option<String>,
    /// What one press can do about the need that stops or limits June.
    offer: Option<Act>,
}

type Wake = Arc<dyn Fn() + Send + Sync>;

/// The way to the daemon, for calls and for the link.
#[derive(Clone)]
struct Line {
    daemon: Arc<Mutex<Daemon>>,
    teller: Sender<Told>,
    wake: Wake,
}

pub struct Talk {
    line: Line,
    told: Receiver<Told>,
    /// The model asked for on the command line, before the one the settings remember.
    asked: Option<Choice>,
    phase: Phase,
    thread: Option<String>,
    /// A task has begun in the conversation, so it can be followed.
    begun: bool,
    /// What the last task did not read of it, as the person was told.
    left_out: LeftOut,
    link: Option<Link>,
    attached: Option<Instant>,
    conversation: Conversation,
    /// The message being written.
    pub draft: String,
    sent: Option<Sent>,
    deciding: BTreeSet<OutboxId>,
    undone: HashMap<ItemId, Undo>,
    settings: settings::Settings,
    drawer: Option<Drawer>,
    /// Where a `.june` file goes, and where June looks for one.
    pub downloads: PathBuf,
    /// What takes back the `.june` file opened last.
    came: Option<Value>,
    news: news::Desk,
    day: day::Desk,
    /// What came of the person's last act, where nothing else shows it.
    note: Option<String>,
    /// What June cannot do now though it answers, with the repair.
    limits: Option<String>,
    /// June has said so, and the person has gone on.
    told_limits: bool,
    offer: Option<Act>,
    kept: Option<asks::Kept>,
    /// June looks for what it needs once more.
    looking: bool,
    /// Ollama starts, because the person pressed for it.
    opening: bool,
    fetching: fetch::Fetching,
    background: background::Background,
    /// Why the daemon does not answer now.
    lost: Option<String>,
}

impl Talk {
    /// Opens the vault's last conversation. `wake` runs after each piece of
    /// news.
    pub fn new(
        daemon: Daemon,
        asked: Option<Choice>,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let (teller, told) = mpsc::channel();
        let settings = settings::saved(daemon.config());
        let line = Line {
            daemon: Arc::new(Mutex::new(daemon)),
            teller,
            wake: Arc::new(wake),
        };
        let mut talk = Self {
            line,
            told,
            asked,
            phase: Phase::Opening,
            thread: None,
            begun: false,
            left_out: LeftOut::default(),
            link: None,
            attached: None,
            conversation: Conversation::default(),
            draft: String::new(),
            sent: None,
            deciding: BTreeSet::new(),
            undone: HashMap::new(),
            settings,
            drawer: None,
            downloads: carry::downloads(),
            came: None,
            news: news::Desk::default(),
            day: day::Desk::default(),
            note: None,
            limits: None,
            told_limits: false,
            offer: None,
            kept: None,
            looking: false,
            opening: false,
            fetching: fetch::Fetching::default(),
            background: background::Background::default(),
            lost: None,
        };
        talk.open();
        talk
    }

    /// What shows in place of the conversation, if anything does.
    pub fn drawer(&self) -> Option<&Drawer> {
        self.drawer.as_ref()
    }

    pub(crate) fn drawer_mut(&mut self) -> Option<&mut Drawer> {
        self.drawer.as_mut()
    }

    pub fn close_drawer(&mut self) {
        self.drawer = None;
    }

    pub fn phase(&self) -> &Phase {
        &self.phase
    }

    pub fn conversation(&self) -> &Conversation {
        &self.conversation
    }

    /// The changes whose decision is on its way.
    pub fn deciding(&self) -> &BTreeSet<OutboxId> {
        &self.deciding
    }

    /// The message the conversation does not show yet.
    pub fn sent(&self) -> Option<&Sent> {
        self.sent.as_ref().filter(|sent| !sent.again)
    }

    /// Whether a message is on its way, so that it may yet come back.
    pub fn is_sending(&self) -> bool {
        self.sent.as_ref().is_some_and(|sent| !sent.taken)
    }

    /// One line on what the conversation itself does not show.
    pub fn note(&self) -> Option<String> {
        let lost = self.lost.as_ref();
        lost.map(|why| format!("{why}. Trying again."))
            .or_else(|| self.note.clone())
    }

    /// Whether the draft can go to June now.
    pub fn can_send(&self) -> bool {
        matches!(self.phase, Phase::Ready(_)) && !self.is_sending() && !self.draft.trim().is_empty()
    }

    /// Whether the conversation can be put away for good: it holds
    /// something, and nothing in it runs or waits for the person, unless the
    /// news brings them back to it.
    pub fn can_begin(&self) -> bool {
        let waits = |item: &Item| matches!(item.kind, ItemKind::Held { .. });
        let items = self.conversation.items();
        !items.is_empty()
            && (self.is_news() || !items.iter().any(waits))
            && !self.is_sending()
            && !page::is_running(&self.conversation)
    }

    /// Puts the conversation away. The next message begins a new one.
    pub fn begin(&mut self) {
        if self.can_begin() {
            self.put_away();
        }
    }

    fn put_away(&mut self) {
        self.link = None;
        self.thread = None;
        self.left_out = LeftOut::default();
        self.begun = false;
        self.conversation = Conversation::default();
        self.sent = None;
        self.drawer = None;
        self.note = None;
        self.lost = None;
        self.background.quiet();
        if let Some(kept) = self.kept.take() {
            self.give_back(kept.text);
        }
    }

    /// Looks for the vault, the model and the last conversation once more,
    /// one look at a time. What June said it needs stays until it knows.
    pub fn open(&mut self) {
        if std::mem::replace(&mut self.looking, true) {
            return;
        }
        if !self.is_stopped() {
            self.phase = Phase::Opening;
        }
        let (asked, thread) = (self.asked.clone(), self.thread.clone());
        let daemon = Arc::clone(&self.line.daemon);
        self.line.run(stuck, move |at, tell| {
            open(at, asked, thread.is_none(), tell)?;
            if background::is_older(&daemon) {
                tell(Told::Older);
            }
            Ok(())
        });
    }

    /// Looks whether June can still answer.
    fn check(&self) {
        if let Phase::Ready(model) = self.phase.clone() {
            self.line.run(Told::Failed, move |at, tell| {
                tell(Told::Checked(check(at, model)?));
                Ok(())
            });
        }
    }

    /// Opens `folder` as the vault, making it if missing.
    pub fn use_folder(&mut self, folder: &str) {
        self.phase = Phase::Opening;
        let (asked, body) = (self.asked.clone(), json!({ "path": folder }));
        self.line.run(stuck, move |at, tell| {
            http::call(at, "/api/vault/open", Some(&body))?;
            open(at, asked, true, tell)
        });
    }

    /// Sends the draft: to the task that runs, or as the start of the next.
    pub fn send(&mut self) {
        if self.can_send() {
            let message = std::mem::take(&mut self.draft);
            self.hand_over(message.trim().to_owned(), false);
        }
    }

    /// Hands `message` to June, `again` if the conversation shows it from a
    /// try that brought nothing. One that June refuses for want of something
    /// is kept.
    fn hand_over(&mut self, message: String, again: bool) {
        let Phase::Ready(model) = self.phase.clone() else {
            return;
        };
        let thread = self.thread.clone();
        let waits = page::is_running(&self.conversation);
        self.sent = Some(Sent {
            text: message.clone(),
            waits,
            taken: false,
            again,
        });
        // They went on: what June asked is asked no more.
        self.news.drop_asked();
        self.drawer = None;
        self.note = None;
        self.told_limits = true;
        self.background.quiet();
        let deliver = move |at: &Endpoint, model: &Model, tell: &dyn Fn(Told)| {
            if let Some(thread) = thread.as_ref().filter(|_| waits)
                && let Some(read) = steer(at, thread, &message)?
            {
                tell(if read {
                    Told::Read
                } else {
                    Told::NotSent(UNREAD.to_owned())
                });
                return Ok(());
            }
            let thread = match thread {
                Some(thread) => thread,
                None => {
                    let made = http::call(at, "/api/threads", Some(&named(&message)))?;
                    let made = text(&made, "id");
                    tell(Told::Made(made.clone()));
                    made
                }
            };
            let choice = &model.choice;
            let body = json!({
                "route": choice.route,
                "model": choice.model,
                "target": NODE,
                "request": message,
                "continue": true,
            });
            let started = when_free(at, &format!("/api/threads/{thread}/tasks"), &body)?;
            let left_out = serde_json::from_value(started).unwrap_or_default();
            tell(Told::Started { thread, left_out });
            Ok(())
        };
        self.line.run(Told::NotSent, move |at, tell| {
            let refused = match deliver(at, &model, tell) {
                Err(refused @ CallError::Refused(..)) => refused,
                done => return done,
            };
            match check(at, model.clone()) {
                Ok(checked) if !matches!(checked.phase, Phase::Ready(_)) => {
                    tell(Told::Kept(model.choice, checked));
                    Ok(())
                }
                _ => Err(refused),
            }
        });
    }

    /// Stops the task that runs now.
    pub fn stop(&mut self) {
        let Some(thread) = &self.thread else { return };
        let path = format!("/api/threads/{thread}/interrupt");
        self.line.run(Told::Failed, move |at, _| {
            match http::call(at, &path, Some(&json!({}))) {
                // A refusal means that the task has ended already.
                Ok(_) | Err(CallError::Refused(..)) => Ok(()),
                Err(lost) => Err(lost),
            }
        });
    }

    /// Gives the person's word on the held change `outbox`.
    pub fn decide(&mut self, outbox: &OutboxId, approved: bool) {
        self.send_word(outbox, json!({ "approved": approved }));
    }

    /// Approves the held change `outbox` with these arguments, as the person
    /// changed them.
    pub fn approve_as(&mut self, outbox: &OutboxId, arguments: Value) {
        self.send_word(outbox, json!({ "approved": true, "arguments": arguments }));
    }

    fn send_word(&mut self, outbox: &OutboxId, body: Value) {
        let Some(thread) = &self.thread else { return };
        if !self.deciding.insert(outbox.clone()) {
            return;
        }
        self.note = None;
        let path = format!("/api/threads/{thread}/outbox/{}", outbox.0);
        let (failed, outbox) = (outbox.clone(), outbox.clone());
        let failed = move |why| Told::Decided(failed, why, None);
        self.line.run(failed, move |at, tell| {
            let answer = when_free(at, &path, &body)?;
            let next = answer["next"].as_str().map(str::to_owned);
            tell(Told::Decided(
                outbox,
                decided(&text(&answer, "outcome")),
                next,
            ));
            Ok(())
        });
    }

    /// Takes the news since the last call; hands cues to the eye, as live
    /// while the window shows. True if there was any.
    pub fn step(&mut self, eye: &mut Eye, shown: bool) -> bool {
        let mut news = false;
        while let Ok(told) = self.told.try_recv() {
            self.hear(told);
            news = true;
        }
        while let Some(update) = self.link.as_ref().and_then(Link::next) {
            self.follow(update, eye, shown);
            news = true;
        }
        if self.hear_news() {
            self.read_day();
            news = true;
        }
        self.follow_day();
        if news {
            self.see();
        }
        eye.desk(june_screen::Desk::Stopped, self.is_stopped());
        news
    }

    fn hear(&mut self, told: Told) {
        match told {
            Told::Phase(phase) => {
                self.looking = false;
                // The person may have chosen a model meanwhile.
                if phase == Phase::NeedsModel && self.asked.is_some() {
                    return;
                }
                self.phase = phase;
                self.offer = None;
                self.note = None;
                if self.phase == Phase::NeedsModel {
                    self.open_models();
                }
            }
            Told::Checked(checked) => self.checked(checked),
            Told::Kept(choice, checked) => {
                self.kept = self.sent.take().map(|sent| asks::Kept {
                    text: sent.text,
                    choice,
                    shown: sent.again,
                });
                self.checked(checked);
            }
            Told::Models(read) => self.offered(read),
            Told::Key { route, said, gone } => self.keyed(route, said, gone),
            Told::Opened(why_not) => self.opened(why_not),
            Told::Fetch(now) => self.hear_fetch(now),
            Told::NotFetched(why) => self.not_fetched(why),
            Told::Background { runs, turn } => self.hear_background(runs, turn),
            Told::Older => self.hear_older(),
            Told::Vault => {
                self.follow_news();
                self.read_day();
            }
            Told::Day(read) => self.hear_day(read),
            Told::DayMoved => self.read_day(),
            Told::Settings(settings) => {
                let was = std::mem::replace(&mut self.settings, settings);
                if was.calendar != settings.calendar {
                    self.read_day();
                }
            }
            Told::Last(thread) => {
                // The person may have begun another meanwhile.
                if self.thread.is_none() && self.sent.is_none() {
                    self.listen(thread);
                }
            }
            Told::Made(thread) => self.thread = Some(thread),
            Told::Started { thread, left_out } => {
                self.taken();
                self.note = left_out.words(self.left_out);
                self.left_out = left_out;
                self.begun = true;
                if self.link.is_none() {
                    self.listen(thread);
                }
            }
            Told::Ran(thread) => self.open_news(&thread),
            Told::Read => self.taken(),
            Told::NotSent(why) => {
                if let Some(sent) = self.sent.take() {
                    self.give_back(sent.text);
                }
                self.note = Some(why);
            }
            Told::Decided(outbox, words, next) => {
                self.deciding.remove(&outbox);
                self.note = Some(words);
                // What June found is read at once, without another word.
                if let Some(next) = next {
                    self.hand_over(next, false);
                }
            }
            Told::Undone(item, undone) => self.hear_undone(item, undone),
            Told::Receipts(thread, read) => self.read(&thread, read),
            Told::Carry(news) => self.hear_carry(news),
            Told::Tools(news) => self.hear_tools(news),
            Told::Failed(why) => self.note = Some(why),
        }
    }

    fn checked(&mut self, checked: Checked) {
        self.looking = false;
        let Checked {
            phase,
            limits,
            offer,
        } = checked;
        if self.limits != limits {
            self.limits = limits;
            self.told_limits = false;
        }
        // The person may have chosen another model meanwhile.
        if let Phase::Ready(then) | Phase::Waits(then, _) = &phase
            && let Phase::Ready(now) = &self.phase
            && now.choice != then.choice
        {
            return;
        }
        let ready = matches!(phase, Phase::Ready(_));
        if !ready {
            self.keep_unanswered();
        }
        self.offer = offer;
        if self.phase != phase {
            self.phase = phase;
            self.note = None;
        }
        if ready {
            self.answer_kept();
        }
    }

    /// June has the message; it shows as sent until the conversation holds it.
    fn taken(&mut self) {
        if let Some(sent) = &mut self.sent {
            sent.taken = true;
        }
    }

    /// Follows `thread` from its first event.
    fn listen(&mut self, thread: String) {
        let (daemon, wake) = (Arc::clone(&self.line.daemon), Arc::clone(&self.line.wake));
        self.conversation = Conversation::default();
        self.link = Some(Link::follow(
            &thread,
            None,
            move || attach(&daemon),
            move || wake(),
        ));
        self.thread = Some(thread);
    }

    fn follow(&mut self, update: Update, eye: &mut Eye, shown: bool) {
        match update {
            Update::Attached => {
                self.lost = None;
                self.attached = Some(Instant::now());
            }
            Update::Event(event) => self.take(&event, eye, shown),
            // It has a link of its own.
            Update::News(_) => {}
            Update::Restarted => self.conversation = Conversation::default(),
            Update::Lost(why) => self.lost = Some(why),
            Update::Unbegun => {
                self.link = None;
                self.lost = None;
                // The next message begins it, or has since the link looked.
                if let Some(thread) = self.thread.clone().filter(|_| self.begun) {
                    self.listen(thread);
                }
            }
            Update::Ended(why) => {
                // The next message begins a new conversation.
                self.link = None;
                self.thread = None;
                self.begun = false;
                self.lost = None;
                self.note = Some(why);
            }
        }
    }

    fn take(&mut self, event: &Event, eye: &mut Eye, shown: bool) {
        if !self.conversation.apply(event) {
            return;
        }
        if let EventBody::Upsert { item } = &event.body {
            match &item.kind {
                ItemKind::UserText { text } => {
                    self.sent = self.sent.take().filter(|sent| sent.text != *text);
                }
                // It waits for the person, who must see it.
                ItemKind::Held { .. } => self.drawer = None,
                // Of what came before, June has spoken.
                ItemKind::ToolResult {
                    details: Some(details),
                    ..
                } if self.begun => self.need_background(details),
                _ => {}
            }
        }
        if let EventBody::Cue { cue } = &event.body {
            self.read_again();
            let past = self.attached.is_none_or(|at| at.elapsed() < CATCH_UP);
            // An older failure was looked into as the window opened.
            if self.begun && matches!(cue, Cue::Error { .. }) {
                self.check();
            }
            if shown && !past {
                eye.cue(cue);
            } else {
                eye.replay(cue);
            }
        }
    }
}

impl std::fmt::Debug for Talk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Talk")
            .field("phase", &self.phase)
            .field("thread", &self.thread)
            .field("sent", &self.sent)
            .field("deciding", &self.deciding)
            .field("note", &self.note)
            .field("lost", &self.lost)
            .finish_non_exhaustive()
    }
}

impl Line {
    /// Runs `job` on a thread of its own. Its error comes back as `failed`.
    fn run(
        &self,
        failed: impl FnOnce(String) -> Told + Send + 'static,
        job: impl FnOnce(&Endpoint, &dyn Fn(Told)) -> Result<(), CallError> + Send + 'static,
    ) {
        let Self {
            daemon,
            teller,
            wake,
        } = self.clone();
        std::thread::spawn(move || {
            let tell = |told| {
                // Without a window nobody wants the news.
                let _ = teller.send(told);
                wake();
            };
            let done =
                attach(&daemon).and_then(|at| job(&at, &tell).map_err(|error| error.to_string()));
            if let Err(why) = done {
                tell(failed(why));
            }
        });
    }
}

fn stuck(why: String) -> Told {
    Told::Phase(Phase::Stuck(why))
}

fn attach(daemon: &Mutex<Daemon>) -> Result<Endpoint, String> {
    let mut daemon = daemon.lock().unwrap_or_else(PoisonError::into_inner);
    daemon.attach()
}

/// Finds the vault, the model that will answer, and with `last` the
/// conversation that changed last. What a routine ended with is not that
/// one: June tells of it when it may.
fn open(
    at: &Endpoint,
    asked: Option<Choice>,
    last: bool,
    tell: &dyn Fn(Told),
) -> Result<(), CallError> {
    let vault = http::call(at, "/api/vault", None)?;
    if vault["path"].is_null() {
        tell(Told::Phase(Phase::NeedsFolder(text(&vault, "defaultPath"))));
        return Ok(());
    }
    tell(Told::Vault);
    tell(Told::Settings(settings::read(at)?));
    if last {
        let ids = |listed: &Value| -> Vec<String> {
            let listed = listed.as_array().into_iter().flatten();
            listed.map(|item| text(item, "id")).collect()
        };
        let news = ids(&http::call(at, "/api/news", None)?);
        let path = format!("/api/threads?limit={}", news.len() + 1);
        let mut threads = ids(&http::call(at, &path, None)?).into_iter();
        if let Some(last) = threads.find(|id| !news.contains(id)) {
            tell(Told::Last(last));
        }
    }
    let phase = match choose(at, asked) {
        Ok(Some(model)) => {
            tell(Told::Checked(check(at, model)?));
            return Ok(());
        }
        Ok(None) => Phase::NeedsModel,
        Err(CallError::Refused(_, why)) => Phase::Stuck(why),
        Err(lost) => return Err(lost),
    };
    tell(Told::Phase(phase));
    Ok(())
}

/// Asks June whether it has all it needs to answer with `model`. The first
/// need that stops it decides what the window shows.
fn check(at: &Endpoint, model: Model) -> Result<Checked, CallError> {
    let choice = json!({ "route": model.choice.route, "model": model.choice.model });
    let needs = http::call(at, "/api/readiness", Some(&choice))?;
    let (mut limits, mut offer) = (Vec::new(), None);
    for need in needs.as_array().into_iter().flatten() {
        let words = format!("{} {}", text(need, "wrong"), text(need, "repair"));
        match need["level"].as_str() {
            Some("ready") => {}
            Some("limited") => {
                offer = offer.or_else(|| offered(need));
                limits.push(words);
            }
            _ => {
                let phase = if need["id"] == "model" {
                    Phase::Waits(model, words)
                } else {
                    Phase::Stuck(words)
                };
                return Ok(Checked {
                    phase,
                    limits: None,
                    offer: offered(need),
                });
            }
        }
    }
    Ok(Checked {
        phase: Phase::Ready(model),
        limits: (!limits.is_empty()).then(|| limits.join(" ")),
        offer,
    })
}

/// What one press can do about a need.
fn offered(need: &Value) -> Option<Act> {
    match need["offer"].as_str()? {
        "model" => Some(Act::ChooseModel),
        "key" => Some(Act::AddKey),
        "open" => Some(Act::OpenOllama),
        "close" => Some(Act::CloseFolders),
        _ => None,
    }
}

/// The model asked for, the one the settings remember while June has its key,
/// or one that runs on this computer. A remote one the person has to choose.
fn choose(at: &Endpoint, asked: Option<Choice>) -> Result<Option<Model>, CallError> {
    let info = |route: &str| http::call(at, &format!("/api/providers/{route}"), None);
    let known = |info: &Value, choice| Model {
        choice,
        provider: text(&info["route"], "name"),
        // Unknown is said as the graver of the two.
        leaves_device: info["route"]["leavesDevice"].as_bool().unwrap_or(true),
    };
    if let Some(choice) = asked {
        return Ok(Some(known(&info(&choice.route)?, choice)));
    }
    let last = &http::call(at, "/api/settings", None)?["lastChoice"];
    if last.is_object() {
        let choice = Choice {
            route: text(last, "route"),
            model: text(last, "model"),
        };
        let info = info(&choice.route)?;
        let keyless = info["needsKey"] == true && info["ready"] == false;
        return Ok((!keyless).then(|| known(&info, choice)));
    }
    let local = info(LOCAL)?;
    if local["running"].is_null() {
        let why = "June could not write a receipt, so it looked for no model.";
        return Err(CallError::Refused(503, why.to_owned()));
    }
    let model = local["best"].as_str().or(local["models"][0]["id"].as_str());
    Ok(model.map(|model| {
        let choice = Choice {
            route: LOCAL.to_owned(),
            model: model.to_owned(),
        };
        known(&local, choice)
    }))
}

/// The body that makes a conversation named by its first message.
fn named(message: &str) -> Value {
    let line = message.lines().next().unwrap_or_default();
    json!({ "title": line.chars().take(TITLE).collect::<String>() })
}

/// Says `text` to the task that runs in `thread`: whether it read it, or
/// none if no task runs any more.
fn steer(at: &Endpoint, thread: &str, text: &str) -> Result<Option<bool>, CallError> {
    let path = format!("/api/threads/{thread}/steer");
    match http::wait(at, &path, &json!({ "text": text })) {
        Ok(answer) => Ok(Some(answer["read"].as_bool().unwrap_or(false))),
        Err(CallError::Refused(409, _)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Posts `body`, again while the task before it holds the conversation. A task
/// in another one may have to end first, however long that takes.
fn when_free(at: &Endpoint, path: &str, body: &Value) -> Result<Value, CallError> {
    let began = Instant::now();
    loop {
        match http::wait(at, path, body) {
            Err(CallError::Refused(409, _)) if began.elapsed() < LET_GO => {
                std::thread::sleep(RETRY);
            }
            answer => return answer,
        }
    }
}

fn text(value: &Value, key: &str) -> String {
    value[key].as_str().unwrap_or_default().to_owned()
}
