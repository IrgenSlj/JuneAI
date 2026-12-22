//! Where the eye sits. Each state names a placement; the placer keeps the
//! eye still while the person types and for a while after each move, from
//! design round 5's placement rules.

use crate::panes::Tiles;
use crate::rail::Arrangement;
use crate::states::Placement;

/// The least time the eye stays in a placement, in seconds.
pub const DWELL: f64 = 3.0;
/// How long after the last key the eye may move, in seconds.
pub const KEY_HOLD: f64 = 1.5;
/// The placement spring's settle time, in seconds: the eye's box eases
/// between placements on a `motion::Spring3` this slow.
pub const SETTLE: f64 = 0.45;

impl Placement {
    /// Where a state that wants this placement puts the eye among the panes:
    /// it leaves the rail only for a place wholly over words, and takes the
    /// centre only of an undivided stage.
    pub fn among(self, tiles: &Tiles, arrangement: &Arrangement) -> Placement {
        let at = arrangement.eye_box(self);
        let over_words = tiles
            .panes
            .iter()
            .any(|(pane, tile)| pane.kind.is_words() && tile.holds(at));
        if over_words && (self == Placement::Corner || tiles.panes.len() == 1) {
            self
        } else {
            Placement::Rail
        }
    }

    /// Where a state that wants this placement puts the eye once the stage
    /// holds words: asleep in the centre it would lie over them, and in the
    /// corner too unless there is `room` beside their column.
    pub fn beside_words(self, room: bool) -> Placement {
        match self {
            Placement::Corner if room => self,
            Placement::Rail | Placement::Corner | Placement::Centre => Placement::Rail,
        }
    }
}

/// The eye's current placement and when it last moved.
#[derive(Clone, Copy, Debug)]
pub struct Placer {
    at: Placement,
    moved: f64,
    key: f64,
}

impl Placer {
    /// An eye in `at` that may move at once.
    pub fn new(at: Placement) -> Placer {
        Placer {
            at,
            moved: f64::NEG_INFINITY,
            key: f64::NEG_INFINITY,
        }
    }

    /// The person pressed a key at `now`.
    pub fn key(&mut self, now: f64) {
        self.key = now;
    }

    /// Where the eye sits at `now` while its state wants `want`: there,
    /// unless it moved under 3 s ago or a key went down under 1.5 s ago.
    pub fn place(&mut self, want: Placement, now: f64) -> Placement {
        if want != self.at && now - self.moved >= DWELL && now - self.key >= KEY_HOLD {
            self.at = want;
            self.moved = now;
        }
        self.at
    }
}
