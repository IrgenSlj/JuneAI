//! The rail's place on the screen: which edge June picks, which cells fit
//! along it, and the stage it leaves. Sizes are grid cells of 9 × 18 px,
//! from design round 5.

use crate::states::Placement;

/// One grid cell in pixels.
pub const CELL_PX: (u32, u32) = (9, 18);
/// The least stage any arrangement leaves, in cells: a classic 80 × 24
/// terminal, room for the largest pane minimum beside or above another.
pub const MIN_STAGE: (u32, u32) = (80, 24);
/// A row rail is 3 rows high, and each cell in a column takes a 3-row slot.
pub const ROW_RAIL: u32 = 3;
/// A column rail is 16 columns wide.
pub const COLUMN_RAIL: u32 = 16;
/// The eye's cell, and the whole rail when it folds.
pub const EYE: (u32, u32) = (6, 3);
/// The eye's corner box, and its gap from the stage's end edges.
pub const CORNER: (u32, u32) = (16, 8);
pub const CORNER_MARGIN: (u32, u32) = (2, 2);
/// The largest centre box.
pub const CENTRE: (u32, u32) = (56, 28);

/// The screen edge the rail runs along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Edge {
    Bottom,
    Top,
    Left,
    Right,
}

impl Edge {
    pub const ALL: [Edge; 4] = [Edge::Bottom, Edge::Top, Edge::Left, Edge::Right];

    /// Left and right hold a column; bottom and top a row.
    pub fn is_side(self) -> bool {
        matches!(self, Edge::Left | Edge::Right)
    }

    pub fn name(self) -> &'static str {
        match self {
            Edge::Bottom => "bottom",
            Edge::Top => "top",
            Edge::Left => "left",
            Edge::Right => "right",
        }
    }

    pub fn from_name(name: &str) -> Option<Edge> {
        Edge::ALL.into_iter().find(|e| e.name() == name)
    }
}

/// A rectangle of whole cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub col: u32,
    pub row: u32,
    pub cols: u32,
    pub rows: u32,
}

impl Rect {
    /// Whether all of `other` lies in it.
    pub fn holds(self, other: Rect) -> bool {
        self.col <= other.col
            && self.row <= other.row
            && self.col + self.cols >= other.col + other.cols
            && self.row + self.rows >= other.row + other.rows
    }
}

/// The desk's window or display, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Screen {
    pub width_px: u32,
    pub height_px: u32,
}

impl Screen {
    /// Whole cells; the pixels left over are the desk's margin.
    pub fn cells(self) -> (u32, u32) {
        (self.width_px / CELL_PX.0, self.height_px / CELL_PX.1)
    }

    /// The stage beside a rail on `edge`, or the whole screen for none.
    pub fn stage(self, edge: Option<Edge>) -> Rect {
        let (cols, rows) = self.cells();
        let row_stage = rows.saturating_sub(ROW_RAIL);
        let column_stage = cols.saturating_sub(COLUMN_RAIL);
        let (col, row, cols, rows) = match edge {
            None => (0, 0, cols, rows),
            Some(Edge::Bottom) => (0, 0, cols, row_stage),
            Some(Edge::Top) => (0, ROW_RAIL, cols, row_stage),
            Some(Edge::Left) => (COLUMN_RAIL, 0, column_stage, rows),
            Some(Edge::Right) => (0, 0, column_stage, rows),
        };
        Rect {
            col,
            row,
            cols,
            rows,
        }
    }

    /// Whether a rail on `edge` leaves the minimum stage.
    pub fn fits(self, edge: Edge) -> bool {
        let stage = self.stage(Some(edge));
        stage.cols >= MIN_STAGE.0 && stage.rows >= MIN_STAGE.1
    }

    /// Whether June may pick `edge` for this shape: only a side on a screen
    /// wider than 2:1, only a row on a portrait one.
    pub fn suits(self, edge: Edge) -> bool {
        if self.width_px > 2 * self.height_px {
            edge.is_side()
        } else if self.height_px > self.width_px {
            !edge.is_side()
        } else {
            true
        }
    }
}

/// What the stage's content needs from the rail. A row rail keeps the full
/// width, so width needs no flag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Content {
    /// The content shows more of itself whole with the full height: a cut
    /// list, a portrait page or video, a tall column of panes.
    pub height: bool,
    /// Its own controls sit along its bottom: a scrubber, a prompt, a
    /// composer.
    pub controls_along_bottom: bool,
}

/// June's edge for `content` on `screen`, or none when no edge leaves the
/// minimum stage. The bottom by default and the top under bottom controls;
/// a side for content that needs the height. A side is the leading edge,
/// as with a navigation rail; right-to-left comes with the first such
/// language.
pub fn choose(screen: Screen, content: Content) -> Option<Edge> {
    let row = if content.controls_along_bottom {
        [Edge::Top, Edge::Bottom]
    } else {
        [Edge::Bottom, Edge::Top]
    };
    let side = [Edge::Left, Edge::Right];
    let (first, then) = if content.height {
        (side, row)
    } else {
        (row, side)
    };
    first
        .into_iter()
        .chain(then)
        .find(|&e| screen.suits(e) && screen.fits(e))
}

/// A tile on the rail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cell {
    Calendar,
    Eye,
    Held,
    Health,
    Interests,
    Family,
    Projects,
    Travel,
    Layout,
    Time,
    Look,
}

impl Cell {
    /// In rail order: the start group, then the end group from `Layout`.
    pub const ALL: [Cell; 11] = [
        Cell::Calendar,
        Cell::Eye,
        Cell::Held,
        Cell::Health,
        Cell::Interests,
        Cell::Family,
        Cell::Projects,
        Cell::Travel,
        Cell::Layout,
        Cell::Time,
        Cell::Look,
    ];

    /// Its width in a row rail.
    pub fn cols(self) -> u32 {
        match self {
            Cell::Calendar => 16,
            Cell::Eye => EYE.0,
            Cell::Held | Cell::Look => 8,
            _ => 12,
        }
    }

    /// A personal cell shows only once the person grants it for the mode.
    pub fn is_personal(self) -> bool {
        matches!(
            self,
            Cell::Calendar
                | Cell::Health
                | Cell::Interests
                | Cell::Family
                | Cell::Projects
                | Cell::Travel
        )
    }

    fn at_end(self) -> bool {
        matches!(self, Cell::Layout | Cell::Time | Cell::Look)
    }
}

/// The order cells leave an edge too short for all of them. The eye and
/// the layout cell never leave.
pub const DROP_ORDER: [Cell; 9] = [
    Cell::Look,
    Cell::Projects,
    Cell::Interests,
    Cell::Health,
    Cell::Travel,
    Cell::Family,
    Cell::Held,
    Cell::Time,
    Cell::Calendar,
];

/// Where everything sits for one rail edge on one screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arrangement {
    pub edge: Edge,
    /// The edge leaves less than the minimum stage, so the rail is the eye
    /// alone in the edge's start corner and its cells open as a sheet.
    pub folded: bool,
    pub stage: Rect,
    pub rail: Rect,
    pub cells: Vec<(Cell, Rect)>,
}

impl Arrangement {
    /// Where the eye sits for `placement`: its rail cell; a 144 px box in
    /// the stage's corner nearest that cell, two cells in from both sides,
    /// so the eye grows where it is; or a square of up to 504 px at the
    /// stage's centre. Squares, in pixels.
    pub fn eye_box(&self, placement: Placement) -> Rect {
        let s = self.stage;
        match placement {
            Placement::Rail => self
                .cells
                .iter()
                .find(|(c, _)| *c == Cell::Eye)
                .map_or(self.rail, |&(_, r)| r),
            Placement::Corner => {
                let eye = self.eye_box(Placement::Rail);
                let left = 2 * eye.col + eye.cols <= 2 * s.col + s.cols;
                let above = 2 * eye.row + eye.rows <= 2 * s.row + s.rows;
                let far = |at: u32, length: u32, size: u32, margin: u32| {
                    at + length.saturating_sub(size + margin)
                };
                let (size, margin) = (CORNER, CORNER_MARGIN);
                let end = (
                    far(s.col, s.cols, size.0, margin.0),
                    far(s.row, s.rows, size.1, margin.1),
                );
                Rect {
                    col: if left { s.col + margin.0 } else { end.0 },
                    row: if above { s.row + margin.1 } else { end.1 },
                    cols: size.0,
                    rows: size.1,
                }
            }
            Placement::Centre => {
                let rows = CENTRE.1.min(s.rows).min(s.cols / 2);
                let cols = 2 * rows;
                Rect {
                    col: s.col + (s.cols - cols) / 2,
                    row: s.row + (s.rows - rows) / 2,
                    cols,
                    rows,
                }
            }
        }
    }
}

/// The widest tile of the bar, in columns.
const WIDEST: u32 = 26;

impl Arrangement {
    /// Tiles of one size for the `count` cells of the bar, along the rail after
    /// the eye; none on a folded rail, or one with no room for them all.
    pub fn bar(&self, count: u32) -> Vec<Rect> {
        let eye = self.eye_box(Placement::Rail);
        if self.folded || count == 0 {
            return Vec::new();
        }
        if self.edge.is_side() {
            let first = eye.row + ROW_RAIL;
            if first + count * ROW_RAIL > self.rail.row + self.rail.rows {
                return Vec::new();
            }
            let tile = |n| Rect {
                row: first + n * ROW_RAIL,
                rows: ROW_RAIL,
                ..self.rail
            };
            return (0..count).map(tile).collect();
        }
        let first = eye.col + eye.cols + 1;
        // Each with the gutter after it; the last one's is the rail's margin.
        let each = self.rail.cols.saturating_sub(first) / count;
        let cols = each.saturating_sub(1).min(WIDEST);
        let tile = |n| Rect {
            col: first + n * (cols + 1),
            cols,
            ..self.rail
        };
        (0..count).map(tile).collect()
    }
}

/// Lays the rail on `edge` with its fixed cells and the `granted` personal
/// ones, dropping cells in [`DROP_ORDER`] until the rest fit.
pub fn arrange(screen: Screen, edge: Edge, granted: &[Cell]) -> Arrangement {
    let (cols, rows) = screen.cells();
    if !screen.fits(edge) {
        let col = if edge == Edge::Right {
            cols.saturating_sub(EYE.0)
        } else {
            0
        };
        let row = if edge == Edge::Bottom {
            rows.saturating_sub(EYE.1)
        } else {
            0
        };
        let eye = Rect {
            col,
            row,
            cols: EYE.0,
            rows: EYE.1,
        };
        return Arrangement {
            edge,
            folded: true,
            stage: screen.stage(None),
            rail: eye,
            cells: vec![(Cell::Eye, eye)],
        };
    }
    let mut shown: Vec<Cell> = Cell::ALL
        .into_iter()
        .filter(|c| !c.is_personal() || granted.contains(c))
        .collect();
    let room = if edge.is_side() { rows } else { cols };
    for cell in DROP_ORDER {
        if length(&shown, edge) <= room {
            break;
        }
        shown.retain(|&c| c != cell);
    }
    let stage = screen.stage(Some(edge));
    let rail = match edge {
        Edge::Bottom => Rect {
            row: stage.rows,
            rows: ROW_RAIL,
            ..stage
        },
        Edge::Top => Rect {
            row: 0,
            rows: ROW_RAIL,
            ..stage
        },
        Edge::Left => Rect {
            col: 0,
            cols: COLUMN_RAIL,
            ..stage
        },
        Edge::Right => Rect {
            col: stage.cols,
            cols: COLUMN_RAIL,
            ..stage
        },
    };
    let (start, end): (Vec<Cell>, Vec<Cell>) = shown.into_iter().partition(|c| !c.at_end());
    let mut cells = Vec::with_capacity(start.len() + end.len());
    // A row has a one-column margin at each end and a one-column gutter
    // between cells; a column stacks 3-row slots with no gap.
    let (mut ahead, mut behind) = if edge.is_side() {
        (0, rail.rows)
    } else {
        (1, rail.cols - 1)
    };
    let place = |at: u32, cell: Cell| {
        if edge.is_side() {
            Rect {
                row: rail.row + at,
                rows: ROW_RAIL,
                ..rail
            }
        } else {
            Rect {
                col: at,
                cols: cell.cols(),
                ..rail
            }
        }
    };
    for cell in start {
        cells.push((cell, place(ahead, cell)));
        ahead += span(cell, edge);
    }
    let first_end = cells.len();
    for &cell in end.iter().rev() {
        let len = span(cell, edge) - u32::from(!edge.is_side());
        behind -= len;
        cells.insert(first_end, (cell, place(behind, cell)));
        behind -= u32::from(!edge.is_side());
    }
    Arrangement {
        edge,
        folded: false,
        stage,
        rail,
        cells,
    }
}

/// What a cell takes along the edge, with the gutter after it in a row.
fn span(cell: Cell, edge: Edge) -> u32 {
    if edge.is_side() {
        ROW_RAIL
    } else {
        cell.cols() + 1
    }
}

/// The edge length `cells` need, with a row's two margins.
fn length(cells: &[Cell], edge: Edge) -> u32 {
    let spans: u32 = cells.iter().map(|&c| span(c, edge)).sum();
    if edge.is_side() { spans } else { spans + 1 }
}
