//! The desk's links to the daemon. A thread attaches, follows one stream,
//! a conversation's events or the news, and attaches again when it is cut.
//! A conversation resumes after the last event passed on, so the window sees
//! each event once and in order; the news comes whole each time.

use std::io::{self, BufRead, BufReader};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use june_protocol::{Endpoint, Event, Seq};
use serde_json::Value;

pub mod background;
pub mod daemon;
pub mod http;
pub mod key;

use http::CallError;

/// The first wait before another try; each further one doubles it.
const FIRST_WAIT: Duration = Duration::from_millis(50);
const LONGEST_WAIT: Duration = Duration::from_secs(2);

/// What the link tells the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Update {
    /// The daemon answers and the conversation's events follow.
    Attached,
    Event(Event),
    /// All that June has told and the person has not seen, newest first.
    News(Vec<News>),
    /// The conversation is not the one shown: drop its items, all of it
    /// comes again.
    Restarted,
    /// The link was cut, or never made, for this reason; it is trying again.
    Lost(String),
    /// The conversation has no events yet: follow it again once it has. The
    /// link ends.
    Unbegun,
    /// The conversation cannot be followed any more. The link ends.
    Ended(String),
}

/// One thing June tells first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct News {
    /// Its conversation, what names a reminder or a fact to June, or how an
    /// answer to a question begins.
    pub thread: String,
    pub title: String,
    pub kind: Kind,
    /// A fact as June noted it; empty for the rest.
    pub fact: String,
}

/// What kind of news it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// What a routine ended with.
    Ended,
    /// A reminder whose time has come.
    Reminder,
    /// A routine that found no calm moment; its conversation is not begun.
    Skipped,
    /// What June heard of the person: it `waits` for their word, or is filed.
    Fact { waits: bool },
    /// June's one hello, which asks for a name and a first wish.
    Hello,
    /// What June asks about something the person said.
    Question,
    /// Another program that is in now, which shows as a sign of its own.
    Visitor,
}

/// A followed stream. Dropping it ends its thread.
#[derive(Debug)]
pub struct Link {
    updates: Receiver<Update>,
    line: Arc<Line>,
}

/// What the window's side and the thread share.
#[derive(Debug, Default)]
struct Line {
    state: Mutex<State>,
    closed: Condvar,
}

#[derive(Debug, Default)]
struct State {
    closed: bool,
    /// The open stream, so closing the link ends a read that waits on it.
    stream: Option<TcpStream>,
}

impl Link {
    /// Follows `thread` after the event `last`. `attach` gives the daemon's
    /// endpoint on every try, and `wake` runs after each update.
    pub fn follow(
        thread: &str,
        last: Option<Seq>,
        attach: impl FnMut() -> Result<Endpoint, String> + Send + 'static,
        wake: impl Fn() + Send + 'static,
    ) -> Self {
        let path = format!("/api/threads/{thread}/events");
        let event = |data: &str| serde_json::from_str(data).map(Update::Event);
        Self::open(path, last, event, attach, wake)
    }

    /// Follows the news, with `attach` and `wake` as for a conversation.
    pub fn news(
        attach: impl FnMut() -> Result<Endpoint, String> + Send + 'static,
        wake: impl Fn() + Send + 'static,
    ) -> Self {
        let path = "/api/news/events".to_owned();
        Self::open(path, None, read_news, attach, wake)
    }

    fn open(
        path: String,
        last: Option<Seq>,
        read: fn(&str) -> serde_json::Result<Update>,
        attach: impl FnMut() -> Result<Endpoint, String> + Send + 'static,
        wake: impl Fn() + Send + 'static,
    ) -> Self {
        let (sender, updates) = mpsc::channel();
        let line = Arc::new(Line::default());
        let follower = Follower {
            path,
            last,
            read,
            heard: false,
            line: Arc::clone(&line),
            sender,
            wake,
        };
        std::thread::spawn(move || follower.run(attach));
        Self { updates, line }
    }

    /// The next update, if one has come.
    pub fn next(&self) -> Option<Update> {
        self.updates.try_recv().ok()
    }

    /// The next update, waiting for it at most `limit`.
    pub fn wait(&self, limit: Duration) -> Option<Update> {
        self.updates.recv_timeout(limit).ok()
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        let mut state = self.line.lock();
        state.closed = true;
        if let Some(stream) = state.stream.take() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        self.line.closed.notify_all();
    }
}

impl Line {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps a handle on `stream` for the window's side; false once closed.
    fn open(&self, stream: &TcpStream) -> io::Result<bool> {
        let handle = stream.try_clone()?;
        let mut state = self.lock();
        state.stream = Some(handle);
        Ok(!state.closed)
    }

    /// Waits for `time`; false once the link is closed.
    fn pause(&self, time: Duration) -> bool {
        let state = self.lock();
        let waited = self
            .closed
            .wait_timeout_while(state, time, |state| !state.closed);
        !waited.unwrap_or_else(PoisonError::into_inner).0.closed
    }
}

/// The window's side has gone.
struct Closed;

struct Follower<W> {
    path: String,
    /// The last event passed on, where the stream numbers them.
    last: Option<Seq>,
    read: fn(&str) -> serde_json::Result<Update>,
    /// Something has come since the last cut.
    heard: bool,
    line: Arc<Line>,
    sender: Sender<Update>,
    wake: W,
}

impl<W: Fn()> Follower<W> {
    fn tell(&self, update: Update) -> Result<(), Closed> {
        self.sender.send(update).map_err(|_| Closed)?;
        (self.wake)();
        Ok(())
    }

    fn run(mut self, mut attach: impl FnMut() -> Result<Endpoint, String>) {
        let mut wait = FIRST_WAIT;
        let mut lost = None;
        loop {
            self.heard = false;
            let cut = match attach() {
                Ok(at) => self.follow(&at),
                Err(why) => Ok(why),
            };
            let Ok(why) = cut else { return };
            if self.heard {
                (wait, lost) = (FIRST_WAIT, None);
            }
            // The same reason twice in a row is news only once.
            if lost.as_ref() != Some(&why) {
                if self.tell(Update::Lost(why.clone())).is_err() {
                    return;
                }
                lost = Some(why);
            }
            if !self.line.pause(wait) {
                return;
            }
            wait = (wait * 2).min(LONGEST_WAIT);
        }
    }

    /// Follows one stream until it is cut, and says why it was.
    fn follow(&mut self, at: &Endpoint) -> Result<String, Closed> {
        let stream = match http::events(at, &self.path, self.last) {
            Ok(stream) => stream,
            // The journal ends before the last event seen: it is another one.
            Err(CallError::Refused(409, why)) if why == Endpoint::PAST_END => {
                (self.last, self.heard) = (None, true);
                self.tell(Update::Restarted)?;
                return Ok(why);
            }
            Err(CallError::Refused(404, _)) => {
                self.tell(Update::Unbegun)?;
                return Err(Closed);
            }
            Err(CallError::Refused(410, why)) => {
                self.tell(Update::Ended(why))?;
                return Err(Closed);
            }
            Err(error) => return Ok(error.to_string()),
        };
        match self.line.open(stream.get_ref()) {
            Ok(true) => self.tell(Update::Attached)?,
            Ok(false) => return Err(Closed),
            Err(error) => return Ok(error.to_string()),
        }
        match self.pass_on(stream) {
            Ok(()) => Ok("the event stream ended".to_owned()),
            Err(ReadError::Cut(error)) => Ok(format!("the event stream broke: {error}")),
            Err(ReadError::Unreadable(error)) => {
                // Asking again would bring the same event.
                self.tell(Update::Ended(format!(
                    "June sent an event this window cannot read: {error}"
                )))?;
                Err(Closed)
            }
            Err(ReadError::Closed) => Err(Closed),
        }
    }

    /// Passes on each event, which the daemon writes as one `data` line.
    /// Other lines number it or keep the stream alive.
    fn pass_on(&mut self, mut stream: BufReader<TcpStream>) -> Result<(), ReadError> {
        let mut line = String::new();
        loop {
            line.clear();
            stream.read_line(&mut line).map_err(ReadError::Cut)?;
            // An event cut short comes again whole after the resume.
            let Some(whole) = line.strip_suffix('\n') else {
                return Ok(());
            };
            let Some(data) = whole.strip_prefix("data: ") else {
                continue;
            };
            let update = (self.read)(data).map_err(ReadError::Unreadable)?;
            if let Update::Event(event) = &update {
                if self.last.is_some_and(|last| event.seq <= last) {
                    continue;
                }
                self.last = Some(event.seq);
            }
            self.heard = true;
            self.tell(update).map_err(|Closed| ReadError::Closed)?;
        }
    }
}

enum ReadError {
    Cut(io::Error),
    Unreadable(serde_json::Error),
    Closed,
}

fn read_news(data: &str) -> serde_json::Result<Update> {
    let listed: Vec<Value> = serde_json::from_str(data)?;
    let text = |item: &Value, key: &str| item[key].as_str().unwrap_or_default().to_owned();
    let news = listed.iter().map(|item| {
        let title = text(item, "title");
        let (kind, key, title) = if item["reminder"].is_string() {
            (Kind::Reminder, "reminder", title)
        } else if item["skipped"].is_string() {
            let words = format!("I skipped “{title}”: {}.", text(item, "why"));
            (Kind::Skipped, "skipped", words)
        } else if item["heard"].is_string() {
            let (waits, words) = (item["waits"] == true, text(item, "words"));
            let title = match waits {
                true => format!("May I remember “{words}”?"),
                false => format!("I noted “{words}”."),
            };
            let thread = format!("{} {}", text(item, "heard"), text(item, "line"));
            let kind = Kind::Fact { waits };
            return News {
                thread,
                title,
                kind,
                fact: text(item, "fact"),
            };
        } else if item["hello"] == true {
            (Kind::Hello, "begin", String::new())
        } else if item["question"].is_string() {
            (Kind::Question, "begin", text(item, "question"))
        } else if item["visitor"].is_string() {
            (Kind::Visitor, "visitor", text(item, "visitor"))
        } else {
            (Kind::Ended, "id", title)
        };
        News {
            thread: text(item, key),
            title,
            kind,
            fact: String::new(),
        }
    });
    Ok(Update::News(news.collect()))
}
