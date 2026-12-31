//! The person's day, for the bar and its page: read from the daemon when the
//! vault opens and each time something in it may have changed.

use std::time::{Duration, Instant};

use june_protocol::ItemKind;
use june_screen::day::{Act, Day, Part};
use june_screen::page;

use super::{Drawer, Talk, Told};
use crate::link::http;

/// After this the day is read again: a visitor comes and the hour passes
/// without a word.
const OLD: Duration = Duration::from_secs(60);
/// The time to the next look, while the calendar is still being read.
const SOON: Duration = Duration::from_secs(1);
const BUSY: &str = "June is still at work here. Open the other once it is done.";

/// The page of the day, while it shows in place of the conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Page {
    /// The part at its top.
    pub part: Part,
    /// The person pressed for that part, and the page has not gone there yet.
    pub goes: bool,
}

/// What the window knows of the day.
#[derive(Debug, Default)]
pub(super) struct Desk {
    day: Option<Day>,
    /// Why the last reading gave nothing.
    why: Option<String>,
    reading: bool,
    /// More has happened since the reading began.
    stale: bool,
    began: Option<Instant>,
    /// What stood in the conversation at the last reading.
    mark: Mark,
}

/// What changes in the open conversation when the day may have.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mark {
    runs: bool,
    held: usize,
    undone: usize,
}

impl Talk {
    /// The day, once a vault is open and it has been read.
    pub fn day(&self) -> Option<&Day> {
        self.day.day.as_ref().filter(|_| self.can_open_settings())
    }

    /// Why the day could not be read the last time.
    pub fn day_failed(&self) -> Option<&str> {
        self.day.why.as_deref()
    }

    pub fn day_page(&self) -> Option<Page> {
        match self.drawer {
            Some(Drawer::Day(page)) => Some(page),
            _ => None,
        }
    }

    /// The conversation that is open.
    pub fn thread(&self) -> Option<&str> {
        self.thread.as_deref()
    }

    /// Opens the page at `part`, goes to it there, or closes the page when
    /// it stands at it already.
    pub fn press_part(&mut self, part: Part) {
        let stands = self.day_page().is_some_and(|page| page.part == part);
        self.drawer = (!stands).then_some(Drawer::Day(Page { part, goes: true }));
        self.read_day();
    }

    /// The page has `part` at its top now.
    pub(crate) fn stands_at(&mut self, part: Part) {
        if let Some(Drawer::Day(page)) = &mut self.drawer {
            *page = Page { part, goes: false };
        }
    }

    pub(crate) fn act_on_day(&mut self, act: Act) {
        match act {
            Act::Done(key) => self.tick(&key),
            Act::Open(thread) if self.thread.as_ref() == Some(&thread) => self.close_drawer(),
            Act::Open(_) if !self.can_turn() => self.note = Some(BUSY.to_owned()),
            Act::Open(thread) => self.open_news(&thread),
        }
    }

    /// Reads the day again if something in the conversation may have changed
    /// it, or if it was read long ago.
    pub(super) fn follow_day(&mut self) {
        let items = self.conversation.items().iter();
        let mark = Mark {
            runs: page::is_running(&self.conversation),
            held: items
                .filter(|item| matches!(item.kind, ItemKind::Held { .. }))
                .count(),
            undone: self.undone.len(),
        };
        let old = self.day.began.is_some_and(|began| began.elapsed() > OLD);
        if self.day.began.is_some() && (old || mark != self.day.mark) {
            self.day.mark = mark;
            self.read_day();
        }
    }

    /// Reads the day once more, one reading at a time.
    pub(super) fn read_day(&mut self) {
        self.day.stale = self.day.reading;
        if self.day.reading {
            return;
        }
        self.day.reading = true;
        self.day.began = Some(Instant::now());
        self.line.run(
            |why| Told::Day(Err(why)),
            |at, tell| {
                let day = Day::read(&http::call(at, "/api/today", None)?);
                let coming = day.coming;
                tell(Told::Day(Ok(day)));
                if coming {
                    std::thread::sleep(SOON);
                    tell(Told::DayMoved);
                }
                Ok(())
            },
        );
    }

    pub(super) fn hear_day(&mut self, read: Result<Day, String>) {
        self.day.reading = false;
        match read {
            Ok(day) => (self.day.day, self.day.why) = (Some(day), None),
            Err(why) => self.day.why = Some(why),
        }
        if self.day.stale {
            self.read_day();
        }
    }
}
