/// The calls a client makes. Wire names are dotted, as in `turn.send`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    ThreadStart,
    ThreadFork,
    ThreadCompact,
    /// Appends the person's text to the thread without starting a run.
    ThreadNote,
    /// Starts a run, or queues the text as a follow-up while one runs.
    TurnSend,
    /// Text for the running turn, read after its current tool batch.
    TurnSteer,
    TurnInterrupt,
    /// The only call that acts on the world, and only on a held item.
    OutboxRelease,
    LayoutAdjust,
    ConfigSet,
    /// Events after a given `seq`; a reconnect resumes here.
    EventsSubscribe,
}

impl Method {
    pub const ALL: [Method; 11] = [
        Method::ThreadStart,
        Method::ThreadFork,
        Method::ThreadCompact,
        Method::ThreadNote,
        Method::TurnSend,
        Method::TurnSteer,
        Method::TurnInterrupt,
        Method::OutboxRelease,
        Method::LayoutAdjust,
        Method::ConfigSet,
        Method::EventsSubscribe,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Method::ThreadStart => "thread.start",
            Method::ThreadFork => "thread.fork",
            Method::ThreadCompact => "thread.compact",
            Method::ThreadNote => "thread.note",
            Method::TurnSend => "turn.send",
            Method::TurnSteer => "turn.steer",
            Method::TurnInterrupt => "turn.interrupt",
            Method::OutboxRelease => "outbox.release",
            Method::LayoutAdjust => "layout.adjust",
            Method::ConfigSet => "config.set",
            Method::EventsSubscribe => "events.subscribe",
        }
    }

    /// `None` for a name this version does not know.
    pub fn parse(name: &str) -> Option<Method> {
        Method::ALL.into_iter().find(|m| m.name() == name)
    }
}
