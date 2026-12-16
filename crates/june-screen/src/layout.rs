//! June's moves of the rail and the person's pins: the guard that limits
//! June, and the history that undoes either. A `Layout` item's proposal
//! passes the same rules and guard. The timings are platform defaults
//! until the founder's UI studies.

use std::fmt;
use std::time::Duration;

use serde_json::Value;

use crate::rail::{Arrangement, Cell, Content, Edge, Screen, arrange, choose};

/// June moves the rail at most once in this long.
pub const MOVE_GAP: Duration = Duration::from_secs(120);
/// A move's cue shows on the layout cell this long; the history keeps the
/// move after it fades, so undo has no deadline.
pub const CUE: Duration = Duration::from_secs(10);
/// The proposal vocabulary this crate reads: `{"rail": "<edge>"}`.
pub const CATALOG: u32 = 1;

/// What a change and its undo restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub edge: Edge,
    /// The person pinned the edge, so June leaves it.
    pub pinned: bool,
}

/// Who made a change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    June,
    Person,
}

/// One entry in the layout history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    pub from: Layout,
    pub to: Layout,
    pub by: By,
    pub at: Duration,
    /// The content on the stage when it was made.
    pub content: Content,
}

/// Why June does not move the rail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    Catalog(u32),
    Malformed(&'static str),
    Same,
    Unchanged,
    Pinned,
    Input,
    TooSoon,
    Undone,
    Small,
    Shape,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Catalog(n) => {
                write!(f, "unknown layout catalog {n}; this desk reads {CATALOG}")
            }
            Refusal::Malformed(why) => write!(f, "malformed proposal: {why}"),
            Refusal::Same => f.write_str("the rail is already on that edge"),
            Refusal::Unchanged => f.write_str("the content has not changed"),
            Refusal::Pinned => f.write_str("the person pinned the rail's edge"),
            Refusal::Input => f.write_str("the person is typing, pointing or speaking"),
            Refusal::TooSoon => f.write_str("the rail moved less than 2 minutes ago"),
            Refusal::Undone => f.write_str("the person undid this move for this content"),
            Refusal::Small => f.write_str("that edge leaves less than the 80 x 24 stage"),
            Refusal::Shape => {
                f.write_str("a screen wider than 2:1 takes a side, a portrait one a row")
            }
        }
    }
}

/// The rail's layout over time.
#[derive(Clone, Debug)]
pub struct Arranger {
    layout: Layout,
    screen: Screen,
    content: Content,
    last_move: Option<Duration>,
    history: Vec<Change>,
    undone: Vec<(Content, Edge)>,
}

impl Arranger {
    /// Starts on June's edge for the screen, or the bottom.
    pub fn new(screen: Screen, content: Content) -> Arranger {
        Arranger {
            layout: Layout {
                edge: choose(screen, content).unwrap_or(Edge::Bottom),
                pinned: false,
            },
            screen,
            content,
            last_move: None,
            history: Vec::new(),
            undone: Vec::new(),
        }
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn history(&self) -> &[Change] {
        &self.history
    }

    /// The rail and stage now, with the person's `granted` personal cells.
    pub fn arrangement(&self, granted: &[Cell]) -> Arrangement {
        arrange(self.screen, self.layout.edge, granted)
    }

    /// June's answer to an output opening or closing, or the screen
    /// changing: a move to its edge, nothing when the rail is already there
    /// or no edge fits (the rail then folds where it is), or the reason it
    /// holds back. A refused move waits for the next change.
    pub fn changed(
        &mut self,
        screen: Screen,
        content: Content,
        now: Duration,
        input: bool,
    ) -> Result<Option<Change>, Refusal> {
        let fresh = (screen, content) != (self.screen, self.content);
        self.screen = screen;
        self.content = content;
        let Some(edge) = choose(screen, content) else {
            return Ok(None);
        };
        if edge == self.layout.edge {
            return Ok(None);
        }
        if !fresh {
            return Err(Refusal::Unchanged);
        }
        self.guard(edge, now, input)?;
        Ok(Some(self.apply(edge, now)))
    }

    /// The loop's proposal from a `Layout` item. It stands in for June's
    /// own pick, so it skips the content-changed rule and keeps the rest.
    pub fn propose(
        &mut self,
        catalog: u32,
        proposal: &Value,
        now: Duration,
        input: bool,
    ) -> Result<Change, Refusal> {
        if catalog != CATALOG {
            return Err(Refusal::Catalog(catalog));
        }
        let edge = read(proposal)?;
        if edge == self.layout.edge {
            return Err(Refusal::Same);
        }
        if !self.screen.fits(edge) {
            return Err(Refusal::Small);
        }
        if !self.screen.suits(edge) {
            return Err(Refusal::Shape);
        }
        self.guard(edge, now, input)?;
        Ok(self.apply(edge, now))
    }

    /// The person pins the rail to `edge`, or unpins it with `None`. A pin
    /// holds on any screen: where the edge is too short, the rail folds.
    pub fn pin(&mut self, edge: Option<Edge>, now: Duration) -> Option<Change> {
        let to = Layout {
            edge: edge.unwrap_or(self.layout.edge),
            pinned: edge.is_some(),
        };
        (to != self.layout).then(|| self.record(to, By::Person, now))
    }

    /// Undoes the last change, by Cmd+Z or the cue. Once a move of June's
    /// is undone, June does not make it again for that content until the
    /// person allows it.
    pub fn undo(&mut self) -> Option<Change> {
        let change = self.history.pop()?;
        self.layout = change.from;
        let key = (change.content, change.to.edge);
        if change.by == By::June && !self.undone.contains(&key) {
            self.undone.push(key);
        }
        Some(change)
    }

    /// The person lets June make undone moves again.
    pub fn allow(&mut self) {
        self.undone.clear();
    }

    /// June's last move while its cue shows.
    pub fn cue(&self, now: Duration) -> Option<Change> {
        self.history
            .last()
            .filter(|c| c.by == By::June && now.saturating_sub(c.at) < CUE)
            .copied()
    }

    fn guard(&self, edge: Edge, now: Duration, input: bool) -> Result<(), Refusal> {
        if self.layout.pinned {
            Err(Refusal::Pinned)
        } else if input {
            Err(Refusal::Input)
        } else if self
            .last_move
            .is_some_and(|t| now.saturating_sub(t) < MOVE_GAP)
        {
            Err(Refusal::TooSoon)
        } else if self.undone.contains(&(self.content, edge)) {
            Err(Refusal::Undone)
        } else {
            Ok(())
        }
    }

    fn apply(&mut self, edge: Edge, now: Duration) -> Change {
        self.last_move = Some(now);
        let to = Layout {
            edge,
            pinned: false,
        };
        self.record(to, By::June, now)
    }

    fn record(&mut self, to: Layout, by: By, now: Duration) -> Change {
        let change = Change {
            from: self.layout,
            to,
            by,
            at: now,
            content: self.content,
        };
        self.layout = to;
        self.history.push(change);
        change
    }
}

/// The edge a catalog-1 proposal names.
fn read(proposal: &Value) -> Result<Edge, Refusal> {
    let map = proposal
        .as_object()
        .ok_or(Refusal::Malformed("a proposal is an object"))?;
    if map.keys().any(|k| k != "rail") {
        return Err(Refusal::Malformed("the only field is rail"));
    }
    map.get("rail")
        .and_then(Value::as_str)
        .and_then(Edge::from_name)
        .ok_or(Refusal::Malformed("rail is bottom, top, left or right"))
}
