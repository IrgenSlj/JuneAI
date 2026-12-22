//! The desk's link to the daemon. A thread attaches, follows one
//! conversation's events and, when the stream is cut, attaches again and
//! resumes after the last event it passed on, so the window sees each event
//! once and in order.

use std::io::{self, BufRead, BufReader};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use june_protocol::{Endpoint, Event, Seq};

pub mod daemon;
pub mod http;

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

/// A followed conversation. Dropping it ends its thread.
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
        thread: String,
        last: Option<Seq>,
        attach: impl FnMut() -> Result<Endpoint, String> + Send + 'static,
        wake: impl Fn() + Send + 'static,
    ) -> Self {
        let (sender, updates) = mpsc::channel();
        let line = Arc::new(Line::default());
        let follower = Follower {
            thread,
            last,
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
    thread: String,
    last: Option<Seq>,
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
            let before = self.last;
            let cut = match attach() {
                Ok(at) => self.follow(&at),
                Err(why) => Ok(why),
            };
            let Ok(why) = cut else { return };
            if self.last != before {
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
        let stream = match http::events(at, &self.thread, self.last) {
            Ok(stream) => stream,
            // The journal ends before the last event seen: it is another one.
            Err(CallError::Refused(409, why)) if why == Endpoint::PAST_END => {
                self.last = None;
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
        match self.read(stream) {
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

    /// Passes on each event. The daemon writes one as an `id` line and one
    /// `data` line; other lines keep the stream alive.
    fn read(&mut self, mut stream: BufReader<TcpStream>) -> Result<(), ReadError> {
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
            let event: Event = serde_json::from_str(data).map_err(ReadError::Unreadable)?;
            if self.last.is_some_and(|last| event.seq <= last) {
                continue;
            }
            self.last = Some(event.seq);
            self.tell(Update::Event(event))
                .map_err(|Closed| ReadError::Closed)?;
        }
    }
}

enum ReadError {
    Cut(io::Error),
    Unreadable(serde_json::Error),
    Closed,
}
