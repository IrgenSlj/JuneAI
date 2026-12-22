//! The stage's panes: one clean surface, split only while several outputs
//! run. [`Panes`] is the layout as it was asked for, a tree of splits;
//! [`Panes::tiles`] lays it out in whole cells on the stage there is. A pane
//! with no room there steps back and returns with the room, so a smaller
//! window changes no layout. The split rules and sizes are design round 5's.

use std::cmp::Reverse;
use std::fmt;

use crate::rail::{CELL_PX, Rect};

/// The cells between two panes; a rule runs through their middle.
pub const GUTTER: u32 = 1;
/// The id of the conversation June's stage starts with.
pub const CHAT: &str = "chat";

/// What a pane shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Text,
    Conversation,
    Calendar,
    Chart,
    Table,
    Image,
    Video,
    AsciiArt,
    Texture,
    Animation,
}

impl Kind {
    pub const ALL: [Kind; 10] = [
        Kind::Text,
        Kind::Conversation,
        Kind::Calendar,
        Kind::Chart,
        Kind::Table,
        Kind::Image,
        Kind::Video,
        Kind::AsciiArt,
        Kind::Texture,
        Kind::Animation,
    ];

    /// The least columns and rows a split leaves it.
    pub fn least(self) -> (u32, u32) {
        match self {
            Kind::Text => (40, 12),
            Kind::Conversation => (44, 14),
            Kind::Calendar => (28, 10),
            Kind::Chart => (24, 8),
            Kind::Table => (32, 8),
            Kind::Image => (24, 10),
            Kind::Video => (48, 14),
            Kind::AsciiArt => (20, 8),
            Kind::Texture => (12, 6),
            Kind::Animation => (16, 8),
        }
    }

    /// The columns and rows it is given where the pane in focus can spare
    /// them.
    pub fn preferred(self) -> (u32, u32) {
        match self {
            Kind::Text => (66, 20),
            Kind::Conversation => (60, 24),
            Kind::Calendar => (70, 20),
            Kind::Chart => (48, 14),
            Kind::Table => (56, 10),
            Kind::Image => (48, 16),
            Kind::Video => (96, 27),
            Kind::AsciiArt => (66, 24),
            Kind::Texture => (24, 12),
            Kind::Animation => (40, 16),
        }
    }

    /// Whether it holds words, which the eye may sit beside.
    pub fn is_words(self) -> bool {
        matches!(self, Kind::Text | Kind::Conversation)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pane {
    /// Unique on the stage; whoever opens the pane chooses it.
    pub id: String,
    pub kind: Kind,
}

/// The person's switch for how much the stage may hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Density {
    #[default]
    Focus,
    Pair,
    Console,
}

impl Density {
    /// The most panes at once.
    pub fn most(self) -> usize {
        match self {
            Density::Focus => 1,
            Density::Pair => 2,
            Density::Console => 6,
        }
    }
}

/// Where a new pane goes beside the one it splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Right,
    Below,
}

impl Side {
    /// The side that cuts `at` along its longer side in pixels.
    fn of_longer(at: Rect) -> Side {
        if at.cols * CELL_PX.0 >= at.rows * CELL_PX.1 {
            Side::Right
        } else {
            Side::Below
        }
    }

    /// The least columns and rows that hold two parts split on this side.
    fn least(self, first: (u32, u32), second: (u32, u32)) -> (u32, u32) {
        let (first, second) = (self.along(first), self.along(second));
        // Swapping columns and rows again puts them back in order.
        self.along((first.0 + GUTTER + second.0, first.1.max(second.1)))
    }

    /// Of columns and rows, the one this side cuts, then the other.
    fn along(self, (cols, rows): (u32, u32)) -> (u32, u32) {
        match self {
            Side::Right => (cols, rows),
            Side::Below => (rows, cols),
        }
    }
}

/// How much of its length a pane keeps when it is split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Share {
    Quarter,
    Third,
    Half,
    TwoThirds,
    ThreeQuarters,
}

impl Share {
    /// This share of `length`, to the nearest whole cell.
    fn of(self, length: u32) -> u32 {
        let (part, whole) = match self {
            Share::Quarter => (1, 4),
            Share::Third => (1, 3),
            Share::Half => (1, 2),
            Share::TwoThirds => (2, 3),
            Share::ThreeQuarters => (3, 4),
        };
        (2 * length * part + whole) / (2 * whole)
    }
}

/// The loop's own choice of which pane to split, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ask {
    pub split: String,
    pub side: Side,
    pub keeps: Share,
}

/// Why a pane does not open or close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The density allows no more than this many.
    Full(usize),
    NoRoom,
    AlreadyOpen,
    NotOpen,
    /// The stage shows one pane, and always keeps one.
    Last,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Full(1) => f.write_str("the stage is set to one pane"),
            Refusal::Full(most) => write!(f, "the stage is set to at most {most} panes"),
            Refusal::NoRoom => f.write_str("the stage has no room for another pane"),
            Refusal::AlreadyOpen => f.write_str("that pane is already on the stage"),
            Refusal::NotOpen => f.write_str("that pane is not on the stage"),
            Refusal::Last => f.write_str("the stage has only this pane"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    Pane(Pane),
    Split(Box<Split>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Split {
    /// Where `second` lies.
    side: Side,
    /// What `first` keeps.
    keeps: Share,
    first: Node,
    second: Node,
}

impl Node {
    /// The least columns and rows that leave every pane in it its own.
    fn least(&self) -> (u32, u32) {
        match self {
            Node::Pane(pane) => pane.kind.least(),
            Node::Split(split) => split.side.least(split.first.least(), split.second.least()),
        }
    }

    fn pane(&self, id: &str) -> Option<&Pane> {
        match self {
            Node::Pane(pane) => (pane.id == id).then_some(pane),
            Node::Split(split) => split.first.pane(id).or_else(|| split.second.pane(id)),
        }
    }

    /// The tree without the pane `id`, whose sibling takes its rectangle.
    fn without(self, id: &str) -> Option<Node> {
        match self {
            Node::Pane(pane) => (pane.id != id).then_some(Node::Pane(pane)),
            Node::Split(split) => {
                let (first, second) = (split.first.without(id), split.second.without(id));
                match (first, second) {
                    (Some(first), Some(second)) => Some(Node::Split(Box::new(Split {
                        first,
                        second,
                        ..*split
                    }))),
                    (first, second) => first.or(second),
                }
            }
        }
    }

    /// The tree with `new` beside the pane that `ask` names.
    fn with(self, new: &Pane, ask: &Ask) -> Node {
        match self {
            Node::Pane(pane) if pane.id == ask.split => Node::Split(Box::new(Split {
                side: ask.side,
                keeps: ask.keeps,
                first: Node::Pane(pane),
                second: Node::Pane(new.clone()),
            })),
            Node::Split(split) => Node::Split(Box::new(Split {
                first: split.first.with(new, ask),
                second: split.second.with(new, ask),
                ..*split
            })),
            pane => pane,
        }
    }

    /// Lays the tree out in `at`, which holds its [`Node::least`] or a
    /// single pane.
    fn place(&self, at: Rect, tiles: &mut Tiles) {
        match self {
            Node::Pane(pane) => tiles.panes.push((pane.clone(), at)),
            Node::Split(split) => {
                let least = (split.first.least(), split.second.least());
                let (first, gutter, second) = cut(at, split.side, split.keeps, least);
                split.first.place(first, tiles);
                tiles.gutters.push(gutter);
                split.second.place(second, tiles);
            }
        }
    }
}

/// Cuts `at` in two with a gutter between: the first keeps its share, or as
/// near to it as leaves both their `least`.
fn cut(at: Rect, side: Side, keeps: Share, least: ((u32, u32), (u32, u32))) -> (Rect, Rect, Rect) {
    let length = side.along((at.cols, at.rows)).0 - GUTTER;
    let most = length - side.along(least.1).0;
    let kept = keeps.of(length).clamp(side.along(least.0).0, most);
    let part = |from: u32, length: u32| match side {
        Side::Right => Rect {
            col: at.col + from,
            cols: length,
            ..at
        },
        Side::Below => Rect {
            row: at.row + from,
            rows: length,
            ..at
        },
    };
    (
        part(0, kept),
        part(kept, GUTTER),
        part(kept + GUTTER, length - kept),
    )
}

fn holds(at: Rect, (cols, rows): (u32, u32)) -> bool {
    at.cols >= cols && at.rows >= rows
}

/// The stage's layout as asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Panes {
    tree: Node,
    /// The ids in the order they opened.
    opened: Vec<String>,
    focus: String,
    density: Density,
}

/// The panes in whole cells. With the gutters they cover the stage exactly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tiles {
    pub panes: Vec<(Pane, Rect)>,
    pub gutters: Vec<Rect>,
    /// The panes that stepped back, oldest first.
    pub hidden: Vec<Pane>,
}

impl Default for Panes {
    /// The conversation alone.
    fn default() -> Self {
        Panes::new(Pane {
            id: CHAT.to_owned(),
            kind: Kind::Conversation,
        })
    }
}

impl Panes {
    /// One clean surface.
    pub fn new(pane: Pane) -> Panes {
        Panes {
            opened: vec![pane.id.clone()],
            focus: pane.id.clone(),
            tree: Node::Pane(pane),
            density: Density::default(),
        }
    }

    /// The pane the person works in. It never steps back, and is split only
    /// where no other has the room.
    pub fn focus(&self) -> &str {
        &self.focus
    }

    /// The person turns to the pane `id`.
    pub fn set_focus(&mut self, id: &str) -> Result<(), Refusal> {
        self.known(id)?;
        id.clone_into(&mut self.focus);
        Ok(())
    }

    pub fn set_density(&mut self, density: Density) {
        self.density = density;
    }

    /// Lays the panes out on `stage`. While the density or the room does not
    /// allow them all, the newest not in focus steps back. A single pane
    /// fills any stage.
    pub fn tiles(&self, stage: Rect) -> Tiles {
        let mut tiles = Tiles::default();
        let mut tree = self.tree.clone();
        let mut shown = self.opened.len();
        for id in self.opened.iter().rev().filter(|id| **id != self.focus) {
            if shown <= self.density.most() && holds(stage, tree.least()) {
                break;
            }
            tiles.hidden.extend(tree.pane(id).cloned());
            tree = tree.without(id).expect("the pane in focus stays");
            shown -= 1;
        }
        tiles.hidden.reverse();
        tree.place(stage, &mut tiles);
        tiles
    }

    /// Opens `pane` on `stage`: beside the pane that `ask` names, or beside
    /// the largest not in focus. Only the pane it splits changes its place.
    pub fn open(&mut self, pane: Pane, ask: Option<Ask>, stage: Rect) -> Result<(), Refusal> {
        if self.known(&pane.id).is_ok() {
            return Err(Refusal::AlreadyOpen);
        }
        if self.opened.len() >= self.density.most() {
            return Err(Refusal::Full(self.density.most()));
        }
        let tiles = self.tiles(stage);
        if !tiles.hidden.is_empty() {
            return Err(Refusal::NoRoom);
        }
        let ask = match ask {
            Some(ask) => {
                let split = tiles.panes.iter().find(|(open, _)| open.id == ask.split);
                let (open, at) = split.ok_or(Refusal::NotOpen)?;
                if !holds(*at, ask.side.least(open.kind.least(), pane.kind.least())) {
                    return Err(Refusal::NoRoom);
                }
                ask
            }
            None => self.best_split(pane.kind, &tiles).ok_or(Refusal::NoRoom)?,
        };
        self.tree = self.tree.clone().with(&pane, &ask);
        self.opened.push(pane.id);
        Ok(())
    }

    /// Closes the pane `id`; its sibling takes the whole rectangle. The
    /// focus it had goes to the oldest pane.
    pub fn close(&mut self, id: &str) -> Result<(), Refusal> {
        self.known(id)?;
        let tree = self.tree.clone().without(id).ok_or(Refusal::Last)?;
        self.tree = tree;
        self.opened.retain(|open| open != id);
        if self.focus == id {
            self.focus.clone_from(&self.opened[0]);
        }
        Ok(())
    }

    /// Folds the stage back to one surface, the pane in focus.
    pub fn fold(&mut self) -> Result<(), Refusal> {
        if self.opened.len() == 1 {
            return Err(Refusal::Last);
        }
        let focus = self.tree.pane(&self.focus).expect("it is open").clone();
        *self = Panes {
            density: self.density,
            ..Panes::new(focus)
        };
        Ok(())
    }

    /// The layout `before`, for the person as they are now: with their
    /// density, and in the pane they work in if it is there.
    pub(crate) fn back_to(&self, before: Panes) -> Panes {
        let mut back = Panes {
            density: self.density,
            ..before
        };
        // Otherwise the focus it had comes back with it.
        let _ = back.set_focus(&self.focus);
        back
    }

    fn known(&self, id: &str) -> Result<(), Refusal> {
        let open = self.opened.iter().any(|open| open == id);
        open.then_some(()).ok_or(Refusal::NotOpen)
    }

    /// Splits the largest pane not in focus in half along its longer side.
    /// Where none has the room the pane in focus is split, and keeps the
    /// most that gives a new `kind` its preferred length, at least half.
    fn best_split(&self, kind: Kind, tiles: &Tiles) -> Option<Ask> {
        let mut by_size: Vec<_> = tiles.panes.iter().collect();
        by_size.sort_by_key(|(pane, at)| (pane.id == self.focus, Reverse(at.cols * at.rows)));
        by_size.into_iter().find_map(|(open, at)| {
            let side = Side::of_longer(*at);
            let least = (open.kind.least(), kind.least());
            if !holds(*at, side.least(least.0, least.1)) {
                return None;
            }
            let gives_enough = |keeps: &Share| {
                let (_, _, new) = cut(*at, side, *keeps, least);
                side.along((new.cols, new.rows)).0 >= side.along(kind.preferred()).0
            };
            let keeps = [Share::ThreeQuarters, Share::TwoThirds]
                .into_iter()
                .find(|keeps| open.id == self.focus && gives_enough(keeps))
                .unwrap_or(Share::Half);
            Some(Ask {
                split: open.id.clone(),
                side,
                keeps,
            })
        })
    }
}
