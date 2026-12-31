//! The person's day as the bar tells it: four parts, each with one line that
//! stays quiet while it has nothing to say, and what each part's page lists.
//! The daemon reads the day (`GET /api/today`); the words are chosen here.

use serde_json::Value;

/// A cell of the bar, and the part of the day's page it leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// The reminders, to come and passed.
    Today,
    /// What the person did, by day.
    Health,
    /// Who works for them.
    Agents,
    /// The changes that wait for their word.
    Waiting,
}

impl Part {
    /// In the order of the bar and of the page.
    pub const ALL: [Part; 4] = [Part::Today, Part::Health, Part::Agents, Part::Waiting];

    pub fn name(self) -> &'static str {
        match self {
            Part::Today => "Today",
            Part::Health => "Health",
            Part::Agents => "Agents",
            Part::Waiting => "Waiting for you",
        }
    }

    /// What its page says while it has nothing to show, and how to fill it.
    pub fn when_empty(self) -> &'static str {
        match self {
            Part::Today => {
                "No reminder this week. Say it in the conversation: “Remind me tomorrow at 9 to \
                 call the dentist.”"
            }
            Part::Health => {
                "Nothing noted in the last seven days. Say it in the conversation: “I went for a \
                 run, 5 km.”"
            }
            Part::Agents => {
                "Nobody is at work. June shows here when it works in another conversation, and \
                 when a program you let in is visiting."
            }
            Part::Waiting => {
                "Nothing waits. A change that needs your yes stands here until you decide."
            }
        }
    }
}

/// How loud a cell is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    /// It has nothing to say.
    Quiet,
    Plain,
    /// It has something for the person.
    Wants,
}

/// A line of a page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// The day it belongs to, as the person says it; empty where none does.
    pub day: String,
    pub words: String,
    /// What the person can do about it.
    pub act: Option<Act>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// Ticks the reminder that June names so.
    Done(String),
    /// Opens this conversation.
    Open(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Reminder {
    day: String,
    is_today: bool,
    /// Empty for what lasts all day.
    time: String,
    /// When an appointment of the computer's own calendar ends; none for a
    /// reminder.
    until: Option<String>,
    text: String,
    passed: bool,
    key: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Done {
    day: String,
    is_today: bool,
    text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Agent {
    /// Another program is in.
    Visitor(String),
    /// June works in this conversation.
    Works(String),
    /// A routine, and when it comes next.
    Routine(String, String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Waits {
    thread: String,
    title: String,
    count: u64,
}

/// The day, as the daemon read it last.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Day {
    ahead: Vec<Reminder>,
    done: Vec<Done>,
    agents: Vec<Agent>,
    waiting: Vec<Waits>,
    /// Why the computer's own calendar, which the person wants to see, is
    /// not among what is ahead.
    closed: Option<String>,
    /// The calendar is being read, and the day is worth another look soon.
    pub coming: bool,
}

impl Day {
    pub fn read(told: &Value) -> Self {
        let list = |name: &str| told[name].as_array().into_iter().flatten();
        let text = |of: &Value, name: &str| of[name].as_str().unwrap_or_default().to_owned();
        let ahead = list("ahead").map(|of| Reminder {
            day: text(of, "name"),
            is_today: of["in"] == 0,
            time: text(of, "time"),
            text: text(of, "text"),
            until: (of["calendar"] == true).then(|| text(of, "until")),
            passed: of["passed"] == true,
            key: format!(
                "{} {} {}",
                text(of, "day"),
                text(of, "time"),
                text(of, "text")
            ),
        });
        let done = list("done").map(|of| Done {
            day: text(of, "name"),
            is_today: of["in"] == 0,
            text: text(of, "text"),
        });
        let agents = list("agents").filter_map(|of| {
            if let Some(who) = of["visitor"].as_str() {
                return Some(Agent::Visitor(who.to_owned()));
            }
            if let Some(thread) = of["running"].as_str() {
                return Some(Agent::Works(thread.to_owned()));
            }
            let title = of["routine"].as_str()?.to_owned();
            let next = format!("{} {}", text(of, "name"), text(of, "time"));
            Some(Agent::Routine(title, next.trim().to_owned()))
        });
        let waiting = list("waiting").map(|of| Waits {
            thread: text(of, "thread"),
            title: text(of, "title"),
            count: of["count"].as_u64().unwrap_or(1),
        });
        Self {
            ahead: ahead.collect(),
            done: done.collect(),
            agents: agents.collect(),
            waiting: waiting.collect(),
            coming: told["coming"] == true,
            closed: told["calendar"].as_str().map(str::to_owned),
        }
    }

    /// The one line of `part`'s cell, and how loud it is. `open` is the
    /// conversation the window shows: June's work there needs no sign.
    pub fn cell(&self, part: Part, open: Option<&str>) -> (String, Tone) {
        let quiet = |words: &str| (words.to_owned(), Tone::Quiet);
        match part {
            Part::Today => {
                let passed = self.ahead.iter().filter(|one| one.passed).count();
                if passed > 0 {
                    return (format!("{passed} to tick"), Tone::Wants);
                }
                // What lasts all day gives way to what has an hour today.
                let hour = |one: &&Reminder| one.is_today && !one.time.is_empty();
                match self.ahead.iter().find(hour).or(self.ahead.first()) {
                    Some(next) if hour(&next) => {
                        (format!("{} {}", next.time, next.text), Tone::Plain)
                    }
                    Some(next) => (format!("{} {}", next.day, next.text), Tone::Plain),
                    None => quiet("Nothing planned"),
                }
            }
            Part::Health => {
                let today: Vec<_> = self.done.iter().filter(|one| one.is_today).collect();
                match &today[..] {
                    [] => quiet("Nothing yet today"),
                    [one] => (one.text.clone(), Tone::Plain),
                    [one, more @ ..] => (format!("{} +{}", one.text, more.len()), Tone::Plain),
                }
            }
            Part::Agents => {
                let visitor = self.agents.iter().find_map(|agent| match agent {
                    Agent::Visitor(who) => Some(format!("{who} is in")),
                    _ => None,
                });
                let works = self.agents.iter().any(
                    |agent| matches!(agent, Agent::Works(thread) if Some(&thread[..]) != open),
                );
                let next = self.agents.iter().find_map(|agent| match agent {
                    Agent::Routine(title, next) => Some(format!("{next} {title}")),
                    _ => None,
                });
                if let Some(visitor) = visitor {
                    (visitor, Tone::Wants)
                } else if works {
                    ("June is at work".to_owned(), Tone::Plain)
                } else if let Some(next) = next {
                    (next.trim().to_owned(), Tone::Plain)
                } else {
                    quiet("Nobody at work")
                }
            }
            Part::Waiting => match self.waiting.iter().map(|one| one.count).sum::<u64>() {
                0 => quiet("Nothing waits"),
                1 => ("1 change to decide".to_owned(), Tone::Wants),
                more => (format!("{more} changes to decide"), Tone::Wants),
            },
        }
    }

    /// What the page lists under `part`.
    pub fn lines(&self, part: Part) -> Vec<Line> {
        let line = |day: &str, words: String, act| Line {
            day: day.to_owned(),
            words,
            act,
        };
        match part {
            Part::Today => {
                let one = |one: &Reminder| {
                    let act = one.passed.then(|| Act::Done(one.key.clone()));
                    let words = match &one.until {
                        None => format!("{} {}", one.time, one.text),
                        Some(until) if until.is_empty() => {
                            format!("All day: {} (calendar)", one.text)
                        }
                        Some(until) => {
                            format!("{} to {until} {} (calendar)", one.time, one.text)
                        }
                    };
                    line(&one.day, words, act)
                };
                let closed = self.closed.iter().map(|why| line("", why.clone(), None));
                closed.chain(self.ahead.iter().map(one)).collect()
            }
            Part::Health => {
                let one = |one: &Done| line(&one.day, one.text.clone(), None);
                self.done.iter().map(one).collect()
            }
            Part::Agents => {
                let one = |agent: &Agent| match agent {
                    Agent::Visitor(who) => {
                        let words = format!("{who} is visiting, and may do what June may");
                        line("", words, None)
                    }
                    Agent::Works(thread) => {
                        let act = Some(Act::Open(thread.clone()));
                        line("", "June works in a conversation".to_owned(), act)
                    }
                    Agent::Routine(title, next) => line("", format!("{title}: next {next}"), None),
                };
                self.agents.iter().map(one).collect()
            }
            Part::Waiting => {
                let one = |one: &Waits| {
                    let words = match one.count {
                        1 => one.title.clone(),
                        more => format!("{} ({more} changes)", one.title),
                    };
                    line("", words, Some(Act::Open(one.thread.clone())))
                };
                self.waiting.iter().map(one).collect()
            }
        }
    }
}
