//! What June's routines ended with, once June may speak: the person opens it
//! in place of the conversation and comes back to that one after. A reminder
//! stays until they say that it is done, and a skipped routine until they
//! run it or leave it. A fact June heard stays until they keep or forget it.

use june_protocol::ItemKind;
use june_screen::page;
use serde_json::json;

use super::{Phase, Talk, Told, attach};
use crate::link::http;
use crate::link::{Kind, Link, News, Update};

/// The news, and the way back from it.
#[derive(Debug, Default)]
pub(super) struct Desk {
    link: Option<Link>,
    /// Newest first.
    told: Vec<News>,
    /// The conversation that June knows the person has seen.
    seen: Option<String>,
    /// The conversations the person left for the news, the last one last.
    left: Vec<String>,
}

impl Desk {
    pub(super) fn drop_asked(&mut self) {
        self.told
            .retain(|news| !matches!(news.kind, Kind::Hello | Kind::Question));
    }
}

impl Talk {
    /// What June has told and the person has not opened, newest first. What
    /// they have seen is gone at once, before June's next list says so. June
    /// asks nothing where they cannot answer, nor beside a task or while
    /// anything else waits for them.
    pub fn news(&self) -> impl Iterator<Item = &News> {
        let asks = |news: &News| matches!(news.kind, Kind::Hello | Kind::Question);
        let gone = [self.thread.as_deref(), self.news.seen.as_deref()];
        let waits = move |news: &&News| !gone.contains(&Some(&news.thread[..]));
        let told = self.news.told.iter().filter(waits);
        let told = told.filter(|news| news.kind != Kind::Visitor);
        let free = matches!(self.phase, Phase::Ready(_))
            && self.sent.is_none()
            && !page::is_running(&self.conversation)
            && told.clone().all(asks);
        told.filter(move |news| free || !asks(news))
    }

    /// What to say of the other programs that are in now, if any.
    pub fn visitors(&self) -> Option<String> {
        let told = self.news.told.iter();
        let mut names = told.filter(|news| news.kind == Kind::Visitor);
        let first = &names.next()?.title;
        Some(match names.count() {
            0 => format!("“{first}” is visiting, and may do what June may."),
            more => format!("“{first}” and {more} more are visiting, and may do what June may."),
        })
    }

    /// Whether the person can turn to another conversation: nothing they
    /// said is still on its way in this one. A task in it goes on.
    pub fn can_turn(&self) -> bool {
        !self.is_sending() && self.deciding.is_empty()
    }

    /// Whether there is a conversation to go back to.
    pub fn has_left(&self) -> bool {
        !self.news.left.is_empty()
    }

    /// Opens the conversation `thread` that a routine ended.
    pub fn open_news(&mut self, thread: &str) {
        if self.can_turn() {
            self.news.left.extend(self.thread.take());
            self.put_away();
            self.listen(thread.to_owned());
        }
    }

    /// Tells June that the reminder it names `key` is done.
    pub fn tick(&mut self, key: &str) {
        self.news.told.retain(|news| news.thread != key);
        let asked = json!({ "reminder": key });
        self.line.run(Told::Failed, move |at, tell| {
            http::call(at, "/api/reminders/done", Some(&asked))?;
            tell(Told::DayMoved);
            Ok(())
        });
    }

    /// Runs the routine that was skipped in the conversation `thread`, which
    /// opens once it has begun.
    pub fn run_skipped(&mut self, thread: &str) {
        self.news.told.retain(|news| news.thread != thread);
        let thread = thread.to_owned();
        self.line.run(Told::Failed, move |at, tell| {
            http::call(at, &format!("/api/threads/{thread}/run"), Some(&json!({})))?;
            tell(Told::Ran(thread));
            Ok(())
        });
    }

    /// Tells June that the news of the conversation `thread` can go.
    pub fn leave(&mut self, thread: &str) {
        self.news.told.retain(|news| news.thread != thread);
        self.tell_seen(thread.to_owned());
    }

    /// Tells June whether to `keep` the fact it names `key`: the conversation
    /// it was heard in and its line; or to keep it as they `fixed` it.
    pub fn answer_fact(&mut self, key: &str, keep: bool, fixed: Option<&str>) {
        self.news.told.retain(|news| news.thread != key);
        let (heard, line) = key.split_once(' ').unwrap_or_default();
        let asked = json!({ "heard": heard, "line": line, "keep": keep, "fact": fixed });
        self.line.run(Told::Failed, move |at, _| {
            http::call(at, "/api/facts", Some(&asked))?;
            Ok(())
        });
    }

    /// Begins the person's answer to what June asks with the words `begin`, or
    /// leaves it, at none. June asks it no more.
    pub fn answer_question(&mut self, begin: Option<&str>) {
        self.news.drop_asked();
        if let Some(begin) = begin {
            begin.clone_into(&mut self.draft);
        }
        self.line.run(Told::Failed, |at, _| {
            http::call(at, "/api/asked/done", Some(&json!({})))?;
            Ok(())
        });
    }

    /// Goes back to the conversation the person last left for the news.
    pub fn go_back(&mut self) {
        if self.can_turn()
            && let Some(left) = self.news.left.pop()
        {
            self.put_away();
            self.listen(left);
        }
    }

    /// Whether the open conversation is news still, so that it can be
    /// opened again.
    pub(super) fn is_news(&self) -> bool {
        let told = &self.news.told;
        self.thread
            .as_ref()
            .is_some_and(|open| told.iter().any(|news| news.thread == *open))
    }

    /// Follows the news of the vault that is open.
    pub(super) fn follow_news(&mut self) {
        let line = self.line.clone();
        let wake = line.wake;
        let attach = move || attach(&line.daemon);
        self.news
            .link
            .get_or_insert_with(|| Link::news(attach, move || wake()));
    }

    /// Takes the news that has come since the last call. True if any did.
    pub(super) fn hear_news(&mut self) -> bool {
        let mut any = false;
        while let Some(update) = self.news.link.as_ref().and_then(Link::next) {
            // A lost daemon is told of once, by the conversation's link.
            if let Update::News(told) = update {
                (self.news.told, self.news.seen) = (told, None);
                any = true;
            }
        }
        any
    }

    /// Tells June that the person has seen the open news, once its last task
    /// is shown to have ended. While something in it waits for the person it
    /// stays news.
    pub(super) fn see(&mut self) {
        let items = self.conversation.items();
        let waits = items
            .iter()
            .any(|item| matches!(item.kind, ItemKind::Held { .. }));
        if !self.is_news()
            || self.news.seen == self.thread
            || self.conversation.cue().is_none()
            || waits
            || page::is_running(&self.conversation)
        {
            return;
        }
        self.news.seen.clone_from(&self.thread);
        if let Some(open) = self.thread.clone() {
            self.tell_seen(open);
        }
    }

    fn tell_seen(&self, thread: String) {
        self.line.run(Told::Failed, move |at, _| {
            http::call(at, &format!("/api/threads/{thread}/seen"), Some(&json!({})))?;
            Ok(())
        });
    }
}
