use serde::{Deserialize, Serialize};

use crate::cue::Cue;
use crate::ids::{ItemId, Seq};
use crate::item::Item;

/// One message in the engine's stream. A client that applies events in
/// `seq` order holds the same items as the engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub seq: Seq,
    pub body: EventBody,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventBody {
    /// The full state of one item; replaces any earlier copy.
    Upsert {
        item: Item,
    },
    /// Text streamed onto an item that is `streaming`.
    Append {
        item: ItemId,
        text: String,
    },
    /// The item is gone. The engine removes a streaming item once the
    /// record it previewed commits.
    Remove {
        item: ItemId,
    },
    Cue {
        cue: Cue,
    },
    #[serde(other)]
    Unknown,
}
