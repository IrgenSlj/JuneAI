//! The run state machine.

use std::collections::VecDeque;
use std::ops::Range;

use june_llm::{Failure, Message, Part, Request, StopReason, Usage};
use serde_json::Value;

use crate::entry::{Entry, Origin, Outcome, Reason, Rule, ToolResult};
use crate::request::{
    Config, build_request, bytes, calls, cleared, cut, estimate, kept, summary_request, tokens,
};
use crate::text;

/// What the host tells the loop.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Prompt(String),
    Steer(String),
    FollowUp(String),
    ModelDone(Message),
    ToolDone {
        call_id: String,
        result: ToolResult,
    },
    Abort,
    /// The host's abort grace window closed.
    GraceOver,
    /// The host's budget allows no further model request. The run goes on
    /// until it would send one, and ends `Budget` there instead.
    Exhausted,
}

/// What the loop asks the host to do, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Append(Entry),
    CallModel(Request),
    /// A request whose reply is June's own note, not an answer: gate and
    /// charge it like `CallModel`, keep its deltas from clients, and answer
    /// with `ModelDone`.
    Summarise(Request),
    CancelModel,
    RunTools(Vec<Call>),
    CancelTools(Vec<String>),
    Done(End),
}

/// One tool call to run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// The end of a run, with what was queued and never delivered.
#[derive(Clone, Debug, PartialEq)]
pub struct End {
    pub outcome: Outcome,
    pub pending: Vec<Pending>,
}

/// A message that arrived during the run and was not delivered, in arrival
/// order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Pending {
    Steer(String),
    FollowUp(String),
}

enum State {
    Idle,
    Model {
        aborting: bool,
    },
    Summary {
        aborting: bool,
        call_ids: Vec<String>,
    },
    Tools(Tools),
    Done,
}

struct Tools {
    waiting: VecDeque<Vec<Call>>,
    running: Vec<Call>,
    aborting: bool,
}

/// Why a host will not have a reply stand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Doubt {
    /// It is not true; the person reads this text under it.
    Untrue(String),
    /// It refuses what may need no tool.
    Refused,
    /// It has no words. Some model servers drop a call to a tool that was not
    /// offered, and what is left is empty.
    Silent,
}

/// Looks at a run's own entries, a reply without calls last.
pub type Refute = Box<dyn Fn(&[Entry]) -> Option<Doubt> + Send>;

/// One run of the loop, from the first user message to its end.
pub struct Run {
    config: Config,
    entries: Vec<Entry>,
    state: State,
    model_calls: u32,
    exhausted: bool,
    queue: Vec<Pending>,
    batch_results: usize,
    batch_terminate: bool,
    opening: Vec<Call>,
    /// Where this run's own entries begin.
    began: usize,
    refute: Option<Refute>,
    refuted: bool,
    /// The system text for a request without tools.
    bare: Option<String>,
}

impl Run {
    /// `history`: the conversation's earlier, closed entries (call `resume`
    /// first).
    pub fn new(config: Config, history: Vec<Entry>) -> Self {
        Self {
            config,
            began: history.len(),
            entries: history,
            state: State::Idle,
            model_calls: 0,
            exhausted: false,
            queue: Vec::new(),
            batch_results: 0,
            batch_terminate: true,
            opening: Vec::new(),
            refute: None,
            refuted: false,
            bare: None,
        }
    }

    /// Makes the host's own `calls` right after the first message, so the
    /// first request already carries their results. They are recorded as a
    /// reply that used no tokens, since no model wrote it; the run mints an
    /// id for a call that has none.
    pub fn opening(mut self, calls: Vec<Call>) -> Self {
        self.opening = calls;
        self
    }

    /// Has `refute` look at each reply that would end the run. The first one
    /// it doubts is asked for again; a second one ends the run.
    pub fn refute(mut self, refute: Refute) -> Self {
        self.refute = Some(refute);
        self
    }

    /// Lets the run withdraw a refusal or an empty reply and ask once more
    /// with no tools, `system` in place of the system text. A small model
    /// that is offered tools takes a question for a task that lacks one.
    pub fn bare(mut self, system: String) -> Self {
        self.bare = Some(system);
        self
    }

    /// History plus every entry this run appended, in append order.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// True once the run has ended.
    pub fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Feeds one input and pushes the effects it causes onto `out`.
    pub fn step(&mut self, input: Input, out: &mut Vec<Effect>) {
        match input {
            Input::Prompt(text) => match self.state {
                State::Idle => self.start(text, Origin::Prompt, out),
                State::Done => {}
                _ => self.queue.push(Pending::FollowUp(text)),
            },
            Input::Steer(text) => match self.state {
                State::Idle => self.start(text, Origin::Steer, out),
                State::Done => {}
                _ => self.queue.push(Pending::Steer(text)),
            },
            Input::FollowUp(text) => match self.state {
                State::Idle => self.start(text, Origin::FollowUp, out),
                State::Done => {}
                _ => self.queue.push(Pending::FollowUp(text)),
            },
            Input::ModelDone(message) => match self.state {
                State::Model { aborting } => self.model_done(message, aborting, out),
                State::Summary { .. } => self.summary_done(&message, out),
                _ => {}
            },
            Input::ToolDone { call_id, result } => self.tool_done(&call_id, result, out),
            Input::Abort => self.abort(out),
            Input::Exhausted => self.exhausted = true,
            Input::GraceOver => {
                if matches!(&self.state, State::Tools(tools) if tools.aborting) {
                    self.finish_abort(out);
                }
            }
        }
    }

    fn append(&mut self, entry: Entry, out: &mut Vec<Effect>) {
        self.entries.push(entry.clone());
        out.push(Effect::Append(entry));
    }

    fn start(&mut self, text: String, origin: Origin, out: &mut Vec<Effect>) {
        self.append(Entry::User { text, origin }, out);
        let calls = std::mem::take(&mut self.opening);
        if calls.is_empty() {
            return self.next_request(out);
        }
        let part = |call: Call| Part::ToolCall {
            id: call.id,
            name: call.name,
            arguments: call.arguments,
            malformed: None,
        };
        let reply = Message {
            parts: calls.into_iter().map(part).collect(),
            stop: StopReason::ToolUse,
            usage: Usage::default(),
            failure: None,
        };
        self.model_done(reply, false, out);
    }

    fn call_model(&mut self, out: &mut Vec<Effect>) {
        self.model_calls += 1;
        self.state = State::Model { aborting: false };
        self.clear_to_fit(out);
        if let Some((call_ids, request)) = self.summary() {
            let aborting = false;
            self.state = State::Summary { aborting, call_ids };
            out.push(Effect::Summarise(request));
            return;
        }
        self.send(out);
    }

    /// Sends the next request, or ends the run when it is past the context
    /// limit.
    fn send(&mut self, out: &mut Vec<Effect>) {
        let request = build_request(&self.config, &self.entries);
        if self
            .config
            .context
            .is_none_or(|limit| estimate(&request) <= limit)
        {
            out.push(Effect::CallModel(request));
        } else {
            self.end(Outcome::Oversized, out);
        }
    }

    /// Still over the context limit after clearing, asks for a summary of
    /// the oldest replies of this run that are not the latest, with their
    /// results, up to the first user message among them: enough to bring
    /// the request to three quarters of the limit with the summary in it.
    fn summary(&self) -> Option<(Vec<String>, Request)> {
        let limit = self.config.context?;
        let note = limit / 8;
        let mut size = estimate(&build_request(&self.config, &self.entries));
        if size <= limit || note == 0 {
            return None;
        }
        let target = limit / 4 * 3;
        let start = self
            .entries
            .iter()
            .rposition(|entry| matches!(entry, Entry::End(_)))
            .map_or(0, |end| end + 1);
        let latest = self
            .entries
            .iter()
            .rposition(|entry| matches!(entry, Entry::Assistant { .. }))?;
        let covered: Vec<&str> = self
            .entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::Summary { call_ids, .. } => Some(call_ids),
                _ => None,
            })
            .flatten()
            .map(String::as_str)
            .collect();
        let messages = kept(&self.config, &self.entries);
        let mut call_ids: Vec<String> = Vec::new();
        size = size.saturating_add(note);
        for (index, entry) in self.entries.iter().enumerate().take(latest).skip(start) {
            if size <= target {
                break;
            }
            match entry {
                Entry::User { .. } if !call_ids.is_empty() => break,
                Entry::Assistant { .. } => {
                    let ids: Vec<&str> = calls(entry).collect();
                    if ids.is_empty() || ids.iter().any(|id| covered.contains(id)) {
                        continue;
                    }
                    let saved: usize = messages
                        .iter()
                        .filter(|(at, _)| *at == index)
                        .map(|(_, message)| bytes(message))
                        .sum();
                    size = size.saturating_sub(tokens(saved));
                    call_ids.extend(ids.into_iter().map(str::to_owned));
                }
                _ => {}
            }
        }
        if call_ids.is_empty() {
            return None;
        }
        let request = summary_request(&self.config, &self.entries, &call_ids, note);
        Some((call_ids, request))
    }

    /// Records a usable summary, then makes the request it was for unless
    /// the budget is spent or it is still past the limit. A failed, refused
    /// or cut summary records nothing.
    fn summary_done(&mut self, message: &Message, out: &mut Vec<Effect>) {
        let State::Summary { aborting, call_ids } =
            std::mem::replace(&mut self.state, State::Model { aborting: false })
        else {
            return;
        };
        if aborting {
            self.end(Outcome::Aborted, out);
            return;
        }
        let text: String = message
            .parts
            .iter()
            .filter_map(|part| match part {
                Part::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let text = text.trim();
        let usable = failure_of(message).is_none()
            && !matches!(message.stop, StopReason::Refusal | StopReason::Length);
        if usable && !text.is_empty() {
            let text = text.to_owned();
            self.append(Entry::Summary { text, call_ids }, out);
        }
        if self.exhausted {
            self.end(Outcome::Budget, out);
            return;
        }
        self.send(out);
    }

    /// Over the context limit, clears the oldest result bodies until the
    /// request takes three quarters of the limit, so the next requests keep
    /// a stable prefix: first those of earlier exchanges, before any
    /// exchange is left out, and those of this run only when it is too long
    /// by itself. The results of the latest reply stay.
    fn clear_to_fit(&mut self, out: &mut Vec<Effect>) {
        let Some(limit) = self.config.context else {
            return;
        };
        let whole = Config {
            context: None,
            ..self.config.clone()
        };
        // What the last request before this run showed.
        let asked = self.entries[..self.began]
            .iter()
            .rposition(|entry| matches!(entry, Entry::Assistant { .. }))
            .unwrap_or(0);
        let shown = cut(&self.config, &self.entries[..asked]);
        let size = estimate(&build_request(&whole, &self.entries[shown..]));
        self.clear(shown..self.began, size, limit, out);
        let size = estimate(&build_request(&self.config, &self.entries));
        self.clear(self.began..self.entries.len(), size, limit, out);
    }

    /// Clears the oldest results `among` the entries, if a request of `size`
    /// is past the `limit`.
    fn clear(&mut self, among: Range<usize>, mut size: u32, limit: u32, out: &mut Vec<Effect>) {
        if size <= limit {
            return;
        }
        let target = limit / 4 * 3;
        let latest = self
            .entries
            .iter()
            .rposition(|entry| matches!(entry, Entry::Assistant { .. }))
            .unwrap_or(0);
        let done = cleared(&self.entries);
        let mut call_ids = Vec::new();
        for entry in self.entries[..latest.min(among.end)]
            .iter()
            .skip(among.start)
        {
            if size <= target {
                break;
            }
            let Entry::Result {
                call_id, result, ..
            } = entry
            else {
                continue;
            };
            let saved = tokens(result.content.len()).saturating_sub(tokens(text::CLEARED.len()));
            if saved > 0 && !done.contains(call_id.as_str()) {
                size = size.saturating_sub(saved);
                call_ids.push(call_id.clone());
            }
        }
        if !call_ids.is_empty() {
            self.append(Entry::Cleared { call_ids }, out);
        }
    }

    fn end(&mut self, outcome: Outcome, out: &mut Vec<Effect>) {
        self.append(Entry::End(outcome.clone()), out);
        self.state = State::Done;
        out.push(Effect::Done(End {
            outcome,
            pending: std::mem::take(&mut self.queue),
        }));
    }

    /// Whether the run may send no further request.
    fn is_spent(&self) -> bool {
        let limit = self.config.turn_limit;
        self.exhausted || limit.is_some_and(|limit| self.model_calls >= limit)
    }

    fn steering_queued(&self) -> bool {
        self.queue
            .iter()
            .any(|pending| matches!(pending, Pending::Steer(_)))
    }

    fn model_done(&mut self, message: Message, aborting: bool, out: &mut Vec<Effect>) {
        if aborting {
            self.stopped(message, out);
            return;
        }
        if let Some(failure) = failure_of(&message) {
            self.end(Outcome::Failed(failure), out);
            return;
        }
        if message.stop == StopReason::Refusal {
            self.end(Outcome::Refused, out);
            return;
        }
        let parts = self.normalise(message.parts);
        let calls: Vec<Call> = parts
            .iter()
            .filter_map(|part| match part {
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } => Some(Call {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                }),
                _ => None,
            })
            .collect();
        self.append(
            Entry::Assistant {
                parts: parts.clone(),
                stop: message.stop,
                usage: message.usage,
            },
            out,
        );
        self.batch_results = 0;
        self.batch_terminate = true;
        if message.stop == StopReason::Length {
            if calls.is_empty() {
                self.end(Outcome::Cut, out);
                return;
            }
            for call in &calls {
                let result = ToolResult::error(text::NOT_RUN_CUT);
                self.june_result(call, result, Reason::NotRun, out);
            }
            self.after_batch(out);
            return;
        }
        if calls.is_empty() {
            self.replied(out);
            return;
        }
        let waiting = self.grouped(&parts, out);
        self.state = State::Tools(Tools {
            waiting,
            running: Vec::new(),
            aborting: false,
        });
        self.next_group(out);
    }

    /// Keeps the words of a reply that was stopped, and ends.
    fn stopped(&mut self, message: Message, out: &mut Vec<Effect>) {
        let usage = message.usage;
        let parts: Vec<Part> = message
            .parts
            .into_iter()
            .filter(|part| matches!(part, Part::Text(_)))
            .collect();
        let has_text = parts
            .iter()
            .any(|part| matches!(part, Part::Text(text) if !text.is_empty()));
        if has_text {
            let entry = Entry::Assistant {
                parts,
                stop: StopReason::Aborted,
                usage,
            };
            self.append(entry, out);
        }
        self.end(Outcome::Aborted, out);
    }

    /// Ends with a reply that calls no tool, unless the host doubts it or the
    /// person has said more.
    fn replied(&mut self, out: &mut Vec<Effect>) {
        let own = &self.entries[self.began..];
        let doubt = self.refute.as_ref().and_then(|refute| refute(own));
        let may_ask = !self.refuted && !self.is_spent();
        let mut again = false;
        match doubt.clone() {
            Some(Doubt::Untrue(text)) => {
                again = may_ask;
                self.refuted = true;
                self.append(Entry::Refuted { text }, out);
            }
            Some(Doubt::Refused | Doubt::Silent) if may_ask && !self.steering_queued() => {
                if let Some(system) = self.bare.take() {
                    self.refuted = true;
                    self.append(Entry::Withdrawn, out);
                    self.ask_bare(system, out);
                    return;
                }
                if doubt == Some(Doubt::Silent) {
                    again = true;
                    self.refuted = true;
                    self.append(Entry::Withdrawn, out);
                }
            }
            Some(Doubt::Silent) if !self.steering_queued() => {
                self.end(Outcome::Failed(Failure::Empty), out);
                return;
            }
            _ => {}
        }
        if again || self.steering_queued() {
            self.next_request(out);
        } else {
            self.end(Outcome::Answered, out);
        }
    }

    /// The calls in `parts` that can run, in groups that run together: reads
    /// side by side, a write alone. Each of the others gets its result here.
    fn grouped(&mut self, parts: &[Part], out: &mut Vec<Effect>) -> VecDeque<Vec<Call>> {
        let mut groups: VecDeque<Vec<Call>> = VecDeque::new();
        let mut last_read_only = false;
        for part in parts {
            let Part::ToolCall {
                id,
                name,
                arguments,
                malformed,
            } = part
            else {
                continue;
            };
            let call = Call {
                id: id.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
            };
            let Some(tool) = self
                .config
                .tools
                .iter()
                .find(|tool| tool.spec().name == *name)
            else {
                let offered: Vec<&str> = self
                    .config
                    .tools
                    .iter()
                    .map(|tool| tool.spec().name.as_str())
                    .collect();
                let result =
                    ToolResult::refused(Rule::Offered, &text::unknown_tool(name, &offered));
                self.june_result(&call, result, Reason::Rejected, out);
                continue;
            };
            let rejection = if let Some(raw) = malformed {
                Some(text::malformed_arguments(name, raw))
            } else {
                let problems = tool.schema().check(arguments);
                if problems.is_empty() {
                    None
                } else {
                    Some(text::invalid_arguments(name, &problems, arguments))
                }
            };
            let read_only = tool.read_only();
            if let Some(content) = rejection {
                let result = ToolResult::refused(Rule::Values, &content);
                self.june_result(&call, result, Reason::Rejected, out);
                continue;
            }
            match groups.back_mut() {
                Some(group) if read_only && last_read_only => group.push(call),
                _ => groups.push_back(vec![call]),
            }
            last_read_only = read_only;
        }
        groups
    }

    /// Keeps a provider id that is well formed and unused; mints one
    /// otherwise.
    fn normalise(&self, parts: Vec<Part>) -> Vec<Part> {
        let mut used: Vec<String> = Vec::new();
        for entry in &self.entries {
            if let Entry::Assistant { parts, .. } = entry {
                for part in parts {
                    if let Part::ToolCall { id, .. } = part {
                        used.push(id.clone());
                    }
                }
            }
        }
        parts
            .into_iter()
            .map(|part| match part {
                Part::ToolCall {
                    id,
                    name,
                    arguments,
                    malformed,
                } => {
                    let valid = !id.is_empty()
                        && id
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                        && !used.contains(&id);
                    let id = if valid {
                        id
                    } else {
                        let mut n = 1;
                        loop {
                            let minted = format!("june_{n}");
                            if !used.contains(&minted) {
                                break minted;
                            }
                            n += 1;
                        }
                    };
                    used.push(id.clone());
                    Part::ToolCall {
                        id,
                        name,
                        arguments,
                        malformed,
                    }
                }
                other => other,
            })
            .collect()
    }

    fn june_result(
        &mut self,
        call: &Call,
        result: ToolResult,
        reason: Reason,
        out: &mut Vec<Effect>,
    ) {
        self.batch_results += 1;
        self.batch_terminate = false;
        self.append(
            Entry::Result {
                call_id: call.id.clone(),
                name: call.name.clone(),
                result,
                reason: Some(reason),
            },
            out,
        );
    }

    fn next_group(&mut self, out: &mut Vec<Effect>) {
        let group = match &mut self.state {
            State::Tools(tools) => tools.waiting.pop_front(),
            _ => return,
        };
        let Some(group) = group else {
            self.after_batch(out);
            return;
        };
        let call_ids = group.iter().map(|call| call.id.clone()).collect();
        self.append(Entry::Dispatched { call_ids }, out);
        if let State::Tools(tools) = &mut self.state {
            tools.running = group.clone();
        }
        out.push(Effect::RunTools(group));
    }

    fn tool_done(&mut self, call_id: &str, result: ToolResult, out: &mut Vec<Effect>) {
        let State::Tools(tools) = &mut self.state else {
            return;
        };
        let Some(position) = tools.running.iter().position(|call| call.id == call_id) else {
            return;
        };
        let call = tools.running.remove(position);
        let group_empty = tools.running.is_empty();
        let aborting = tools.aborting;
        self.batch_results += 1;
        self.batch_terminate &= result.terminate;
        self.append(
            Entry::Result {
                call_id: call.id,
                name: call.name,
                result,
                reason: None,
            },
            out,
        );
        if !group_empty {
            return;
        }
        if aborting {
            self.finish_abort(out);
        } else {
            self.next_group(out);
        }
    }

    fn after_batch(&mut self, out: &mut Vec<Effect>) {
        if self.batch_results > 0 && self.batch_terminate && !self.steering_queued() {
            self.end(Outcome::Terminated, out);
        } else {
            self.next_request(out);
        }
    }

    fn next_request(&mut self, out: &mut Vec<Effect>) {
        if self.is_spent() {
            self.end(Outcome::Budget, out);
            return;
        }
        let queue = std::mem::take(&mut self.queue);
        for pending in queue {
            match pending {
                Pending::Steer(text) => {
                    let entry = Entry::User {
                        text,
                        origin: Origin::Steer,
                    };
                    self.append(entry, out);
                }
                other => self.queue.push(other),
            }
        }
        self.call_model(out);
    }

    /// Asks again with `system` and no tools. It takes less room than the
    /// request before it, which fitted.
    fn ask_bare(&mut self, system: String, out: &mut Vec<Effect>) {
        let config = Config {
            system: Some(system),
            tools: Vec::new(),
            ..self.config.clone()
        };
        self.model_calls += 1;
        self.state = State::Model { aborting: false };
        out.push(Effect::CallModel(build_request(&config, &self.entries)));
    }

    fn abort(&mut self, out: &mut Vec<Effect>) {
        match &mut self.state {
            State::Model { aborting } | State::Summary { aborting, .. } if !*aborting => {
                *aborting = true;
                out.push(Effect::CancelModel);
            }
            State::Tools(tools) if !tools.aborting => {
                tools.aborting = true;
                let ids = tools.running.iter().map(|call| call.id.clone()).collect();
                out.push(Effect::CancelTools(ids));
            }
            _ => {}
        }
    }

    fn finish_abort(&mut self, out: &mut Vec<Effect>) {
        let State::Tools(tools) = std::mem::replace(&mut self.state, State::Done) else {
            return;
        };
        for call in &tools.running {
            let result = ToolResult::error(text::ABORTED);
            self.june_result(call, result, Reason::Aborted, out);
        }
        for call in tools.waiting.iter().flatten() {
            let result = ToolResult::error(text::NOT_RUN_ABORT);
            self.june_result(call, result, Reason::NotRun, out);
        }
        self.end(Outcome::Aborted, out);
    }
}

fn failure_of(message: &Message) -> Option<Failure> {
    if let Some(failure) = &message.failure {
        return Some(failure.clone());
    }
    match message.stop {
        StopReason::Error => Some(Failure::Provider(
            "the provider stopped with an error".to_owned(),
        )),
        StopReason::Aborted => Some(Failure::Incomplete),
        _ => None,
    }
}
