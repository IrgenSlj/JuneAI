//! One conversation as a client holds it: the items the engine's events
//! have built so far, in order. The same events give the same items however
//! the stream that brought them was cut and resumed.

use june_protocol::{Cue, Event, EventBody, Item, ItemKind, Seq};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    items: Vec<Item>,
    last: Option<Seq>,
    cue: Option<Cue>,
}

impl Conversation {
    /// Applies `event`; false, with nothing changed, for one already seen.
    pub fn apply(&mut self, event: &Event) -> bool {
        if self.last.is_some_and(|last| event.seq <= last) {
            return false;
        }
        self.last = Some(event.seq);
        match &event.body {
            EventBody::Upsert { item } => match self.position(&item.id) {
                Some(at) => self.items[at] = item.clone(),
                None => self.items.push(item.clone()),
            },
            EventBody::Append { item, text } => {
                if let Some(at) = self.position(item) {
                    append(&mut self.items[at].kind, text);
                }
            }
            EventBody::Remove { item } => {
                if let Some(at) = self.position(item) {
                    self.items.remove(at);
                }
            }
            // A passed check is a moment: the state stays the cue before it.
            EventBody::Cue { cue: Cue::Passed } | EventBody::Unknown => {}
            EventBody::Cue { cue } => self.cue = Some(cue.clone()),
        }
        true
    }

    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// The last event applied: a stream that was cut resumes after it.
    pub fn last(&self) -> Option<Seq> {
        self.last
    }

    /// The engine's state, once it has given one.
    pub fn cue(&self) -> Option<&Cue> {
        self.cue.as_ref()
    }

    /// Where the item `id` stands. Changes come to the newest items, so the
    /// search starts there.
    fn position(&self, id: &june_protocol::ItemId) -> Option<usize> {
        self.items.iter().rposition(|item| item.id == *id)
    }
}

fn append(kind: &mut ItemKind, more: &str) {
    match kind {
        ItemKind::AssistantText { text } | ItemKind::UserText { text } => text.push_str(more),
        ItemKind::Thinking { text } => text.get_or_insert_default().push_str(more),
        _ => {}
    }
}
