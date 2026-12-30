//! The look behind the cover: the steps of one request, read from the open
//! conversation, and the receipts of what left the computer.

use june_screen::steps::{self, Run};

use super::{Drawer, Receipts, Talk};

/// What the plate behind the cover holds.
#[derive(Debug, Default)]
pub struct Cover {
    pub receipts: Receipts,
    /// How many newer requests follow the one that shows.
    pub back: usize,
}

/// One request behind the cover, and its place among the others.
#[derive(Debug)]
pub struct Behind {
    pub run: Run,
    /// Counted from 1, the oldest first.
    pub place: usize,
    pub all: usize,
}

impl Talk {
    /// Takes the cover off, over the receipts that show already.
    pub fn open_cover(&mut self) {
        let receipts = match self.drawer.take() {
            Some(Drawer::Receipts(receipts)) => receipts,
            _ => Receipts::default(),
        };
        self.drawer = Some(Drawer::Cover(Cover { receipts, back: 0 }));
        self.read_again();
    }

    /// The request that shows, while the cover is off.
    pub fn behind(&self) -> Option<Behind> {
        let Some(Drawer::Cover(cover)) = &self.drawer else {
            return None;
        };
        let all = steps::count(&self.conversation);
        let run = steps::read(&self.conversation, cover.back)?;
        Some(Behind {
            run,
            place: all - cover.back,
            all,
        })
    }
}
