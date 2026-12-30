//! The works behind the cover: what June did for one request of the person,
//! step by step, what the model could choose from, and which rule stopped
//! what. It reads the conversation alone, so it can show only what happened.

use june_protocol::{Cue, Item, ItemKind, ItemStatus};
use serde_json::Value;

use crate::{Conversation, page};

/// The most of one text that a step shows, in characters.
const SHOWN: usize = 400;
/// What stands where a key was.
const HIDDEN: &str = "[hidden: it looks like a key]";

/// One request and what June did for it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Run {
    /// The person's words; none when June began by itself.
    pub asked: Option<String>,
    pub steps: Vec<Step>,
    /// The tools the model could choose from; none when June did not write
    /// it down.
    pub offered: Option<Vec<String>>,
    /// The tools the model asked for, each once.
    pub picked: Vec<String>,
    /// The calls a rule stopped.
    pub refused: Vec<Refusal>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub what: What,
    pub words: String,
    pub state: State,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Rules,
    Asked,
    Thought,
    Call,
    /// June looked by itself, before it asked the model.
    Look,
    Result,
    Refused,
    Held,
    /// The person said more while June worked.
    Said,
    Answer,
    Note,
    Ended,
}

impl What {
    /// What the step is called. The model's thoughts are its own words, and
    /// no proof of why it did anything.
    pub fn name(self) -> &'static str {
        match self {
            What::Rules => "Rules loaded",
            What::Asked => "Model asked",
            What::Thought => "The model wrote",
            What::Call => "Tool called",
            What::Look => "June looked",
            What::Result => "Result",
            What::Refused => "Refused",
            What::Held => "Held for you",
            What::Said => "You added",
            What::Answer => "Answer",
            What::Note => "Note",
            What::Ended => "Ended",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Now,
    Done,
    /// It waits for the person.
    Waits,
    /// It went wrong, was stopped or was refused.
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub tool: String,
    /// The rule, in words.
    pub rule: String,
}

/// How many requests `conversation` holds.
pub fn count(conversation: &Conversation) -> usize {
    let mut turns = conversation.items().iter().map(|item| &item.turn);
    let Some(mut last) = turns.next() else {
        return 0;
    };
    1 + turns
        .filter(|turn| std::mem::replace(&mut last, turn) != *turn)
        .count()
}

/// The request that `back` others follow: 0 is the newest.
pub fn read(conversation: &Conversation, back: usize) -> Option<Run> {
    let mut turns = conversation.items().chunk_by(|a, b| a.turn == b.turn);
    let items = turns.nth_back(back)?;
    let cue = conversation.cue().filter(|_| back == 0);
    let mut run = Run::default();
    // The record of the last step that was the model's, by its number.
    let mut reply = None;
    for item in items {
        let record = item.id.0.split('.').next();
        if is_reply(item) && record != reply.replace(record.unwrap_or_default()) {
            run.add(What::Asked, String::new(), State::Done);
        }
        run.item(item, items);
    }
    match cue {
        Some(Cue::Thinking) if !items.last().is_some_and(is_reply) => {
            run.add(What::Asked, String::new(), State::Now);
        }
        Some(Cue::Error { code }) => {
            run.add(What::Ended, june_protocol::ended(code), State::Failed)
        }
        _ => {}
    }
    Some(run)
}

/// Whether the model made `item`.
fn is_reply(item: &Item) -> bool {
    match &item.kind {
        ItemKind::AssistantText { .. } | ItemKind::Thinking { .. } => true,
        ItemKind::ToolCall { own, .. } => !own,
        _ => false,
    }
}

impl Run {
    fn add(&mut self, what: What, words: String, state: State) {
        self.steps.push(Step { what, words, state });
    }

    fn item(&mut self, item: &Item, all: &[Item]) {
        let state = match item.status {
            ItemStatus::Streaming => State::Now,
            ItemStatus::Waiting => State::Waits,
            ItemStatus::Failed | ItemStatus::Interrupted | ItemStatus::Dropped => State::Failed,
            ItemStatus::Done | ItemStatus::Unknown => State::Done,
        };
        match &item.kind {
            ItemKind::UserText { text } if self.asked.is_none() && self.steps.is_empty() => {
                self.asked = Some(shown(text));
            }
            ItemKind::UserText { text } => self.add(What::Said, shown(text), state),
            ItemKind::RunSpec { nodes, eager, .. } => {
                let tools = match eager.len() {
                    0 => "no tools offered".to_owned(),
                    1 => "1 tool offered".to_owned(),
                    n => format!("{n} tools offered"),
                };
                let words = format!("{} · {tools}", nodes.join(", "));
                self.offered = Some(eager.clone());
                self.add(What::Rules, words, state);
            }
            ItemKind::Thinking { text } => {
                let words = match text {
                    Some(text) => shown(text),
                    None => "it thought, and did not say what".to_owned(),
                };
                self.add(What::Thought, words, state);
            }
            ItemKind::AssistantText { text } if text.is_empty() => {}
            ItemKind::AssistantText { text } => self.add(What::Answer, shown(text), state),
            ItemKind::ToolCall {
                name,
                arguments,
                own,
                ..
            } => {
                if !own && !self.picked.contains(name) {
                    self.picked.push(name.clone());
                }
                let words = match page::one_line(arguments) {
                    asked if asked.is_empty() => name.clone(),
                    asked => format!("{name} · {}", shown(&asked)),
                };
                let what = if *own { What::Look } else { What::Call };
                self.add(what, words, State::Done);
            }
            ItemKind::ToolResult {
                call,
                text,
                is_error,
                details,
            } => {
                let tool = all.iter().find_map(|item| match &item.kind {
                    ItemKind::ToolCall { call: id, name, .. } if id == call => Some(name.clone()),
                    _ => None,
                });
                let tool = tool.unwrap_or_default();
                let rule = details
                    .as_ref()
                    .and_then(|details| details["rule"].as_str());
                if let Some(rule) = rule {
                    let rule = in_words(rule);
                    self.add(What::Refused, format!("{tool} · {rule}"), State::Failed);
                    self.refused.push(Refusal { tool, rule });
                    return;
                }
                let words = match item.status {
                    // The held change says it in a step of its own.
                    ItemStatus::Waiting => return,
                    ItemStatus::Dropped => "it was not done".to_owned(),
                    ItemStatus::Interrupted => "it was stopped".to_owned(),
                    _ => shown(&came(text, details.as_ref())),
                };
                let state = if *is_error { State::Failed } else { state };
                self.add(What::Result, format!("{tool} · {words}"), state);
            }
            ItemKind::Held { summary, .. } => {
                self.add(What::Held, shown(summary), State::Waits);
            }
            ItemKind::Notice { text, .. } => self.add(What::Note, shown(text), state),
            ItemKind::Receipt { .. } | ItemKind::Layout { .. } | ItemKind::Unknown => {}
        }
    }
}

/// What came back, and from which server when it was another program's tool.
fn came(text: &str, details: Option<&Value>) -> String {
    match details.and_then(|details| details["server"].as_str()) {
        Some(server) => format!("from {server}: {text}"),
        None => text.to_owned(),
    }
}

/// A rule of June's in words, from the name it is recorded under.
fn in_words(rule: &str) -> String {
    let words = match rule {
        "offered" => "only a tool that June offers can run",
        "values" => "a tool runs only with the values it asks for",
        "allowed" => "only a tool that you allow can run",
        "one_waits" => "only one change at a time waits for you",
        other => return format!("the rule \"{other}\""),
    };
    words.to_owned()
}

/// `text` on one line, cut to what a step shows, with no key in it.
fn shown(text: &str) -> String {
    let mut line = String::new();
    for word in text.split_whitespace() {
        if line.chars().count() > SHOWN {
            line.push('…');
            break;
        }
        if !line.is_empty() {
            line.push(' ');
        }
        without_key(word, &mut line);
    }
    match line.char_indices().nth(SHOWN) {
        Some((at, _)) => format!("{}…", &line[..at]),
        None => line,
    }
}

/// Adds `word` to `line`, with [`HIDDEN`] in place of what looks like a key.
fn without_key(word: &str, line: &mut String) {
    let part = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    for piece in word.split_inclusive(|c| !part(c)) {
        let body = piece.trim_end_matches(|c| !part(c));
        if is_key(body) {
            line.push_str(HIDDEN);
            line.push_str(&piece[body.len()..]);
        } else {
            line.push_str(piece);
        }
    }
}

/// Whether `word` looks like a key: long, and mixed as no word or date is.
/// A name taken for one is hidden for nothing, which harms nobody.
fn is_key(word: &str) -> bool {
    let has = |word: &str, is: fn(&char) -> bool| word.chars().any(|c| is(&c));
    let digit = |word: &str| has(word, char::is_ascii_digit);
    let mixed = |word: &str| digit(word) && has(word, char::is_ascii_alphabetic);
    let block = |piece: &str| piece.len() >= 16 && mixed(piece);
    word.split(['-', '_']).any(block)
        || word.len() >= 20
            && digit(word)
            && has(word, char::is_ascii_uppercase)
            && has(word, char::is_ascii_lowercase)
}
