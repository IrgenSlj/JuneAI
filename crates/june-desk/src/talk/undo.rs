//! Taking back what June saved, at the person's press.

use std::collections::HashMap;

use june_protocol::ItemId;
use serde_json::Value;

use super::{Talk, Told};
use crate::link::http;

const CHANGED: &str =
    "That is gone or reads otherwise by now, so I changed nothing. You can correct the file.";

/// How far the undo of a saved line is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Undo {
    Asked,
    TakenBack,
    /// June found it changed, and left it.
    Left,
}

impl Talk {
    /// The calls whose undo the person pressed.
    pub fn undone(&self) -> &HashMap<ItemId, Undo> {
        &self.undone
    }

    /// Takes back what the call `item` saved, which `undo` describes.
    pub fn take_back(&mut self, item: &ItemId, undo: Value) {
        if self.undone.contains_key(item) {
            return;
        }
        self.undone.insert(item.clone(), Undo::Asked);
        self.note = None;
        let (failed, item) = (item.clone(), item.clone());
        let failed = move |why| Told::Undone(failed, Err(why));
        self.line.run(failed, move |at, tell| {
            let answer = http::call(at, "/api/undo", Some(&undo))?;
            tell(Told::Undone(item, Ok(answer["undone"] == true)));
            Ok(())
        });
    }

    /// Hears what came of it. After a failure the person can press again.
    pub(super) fn hear_undone(&mut self, item: ItemId, undone: Result<bool, String>) {
        let state = match undone {
            Ok(true) => Undo::TakenBack,
            Ok(false) => {
                self.note = Some(CHANGED.to_owned());
                Undo::Left
            }
            Err(why) => {
                self.note = Some(why);
                self.undone.remove(&item);
                return;
            }
        };
        self.undone.insert(item, state);
    }
}
