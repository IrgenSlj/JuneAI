use june_screen::Placement;
use june_screen::rail::{
    Arrangement, CELL_PX, Cell, Content, DROP_ORDER, Edge, MIN_STAGE, Rect, Screen, arrange, choose,
};

const LAPTOP: Screen = Screen {
    width_px: 1440,
    height_px: 900,
};
const PERSONAL: [Cell; 6] = [
    Cell::Calendar,
    Cell::Health,
    Cell::Interests,
    Cell::Family,
    Cell::Projects,
    Cell::Travel,
];
const TALL: Content = Content {
    height: true,
    controls_along_bottom: false,
};
const CONTROLS: Content = Content {
    height: false,
    controls_along_bottom: true,
};

fn screen(width_px: u32, height_px: u32) -> Screen {
    Screen {
        width_px,
        height_px,
    }
}

fn contains(outer: Rect, inner: Rect) -> bool {
    inner.col >= outer.col
        && inner.row >= outer.row
        && inner.col + inner.cols <= outer.col + outer.cols
        && inner.row + inner.rows <= outer.row + outer.rows
}

fn overlaps(a: Rect, b: Rect) -> bool {
    a.col < b.col + b.cols
        && b.col < a.col + a.cols
        && a.row < b.row + b.rows
        && b.row < a.row + a.rows
}

fn area(r: Rect) -> u32 {
    r.cols * r.rows
}

/// The stage keeps the minimum, stage and rail tile the screen, and the
/// cells sit apart inside the rail.
fn check(s: Screen, a: &Arrangement) {
    let (cols, rows) = s.cells();
    let whole = Rect {
        col: 0,
        row: 0,
        cols,
        rows,
    };
    let at = format!("{s:?} {:?}", a.edge);
    assert!(
        a.stage.cols >= MIN_STAGE.0 && a.stage.rows >= MIN_STAGE.1,
        "{at}"
    );
    assert!(contains(whole, a.stage) && contains(whole, a.rail), "{at}");
    if a.folded {
        assert_eq!(a.stage, whole, "{at}");
    } else {
        assert!(!overlaps(a.stage, a.rail), "{at}");
        assert_eq!(area(a.stage) + area(a.rail), cols * rows, "{at}");
    }
    for (i, &(cell, r)) in a.cells.iter().enumerate() {
        assert!(contains(a.rail, r), "{at} {cell:?}");
        for &(other, q) in &a.cells[i + 1..] {
            assert!(!overlaps(r, q), "{at} {cell:?} {other:?}");
        }
    }
}

#[test]
fn the_rail_takes_the_bottom_unless_the_content_or_the_shape_says_otherwise() {
    assert_eq!(choose(LAPTOP, Content::default()), Some(Edge::Bottom));
    assert_eq!(choose(LAPTOP, CONTROLS), Some(Edge::Top));
    assert_eq!(choose(LAPTOP, TALL), Some(Edge::Left));
    // Wider than 2:1 takes a side, whatever the content.
    let ultrawide = screen(2560, 1080);
    for content in [Content::default(), CONTROLS, TALL] {
        assert_eq!(choose(ultrawide, content), Some(Edge::Left));
    }
    // Exactly 2:1 is not wider.
    assert_eq!(choose(screen(1800, 900), CONTROLS), Some(Edge::Top));
    // Portrait takes a row, even for tall content.
    let portrait = screen(900, 1440);
    assert_eq!(choose(portrait, TALL), Some(Edge::Bottom));
    assert_eq!(choose(portrait, CONTROLS), Some(Edge::Top));
    // A side that would leave too narrow a stage gives way to a row.
    assert!(!screen(855, 600).fits(Edge::Left));
    assert_eq!(choose(screen(855, 600), TALL), Some(Edge::Bottom));
    // Nothing fits: the rail folds where it is.
    assert_eq!(choose(screen(720, 432), Content::default()), None);
}

#[test]
fn no_arrangement_leaves_less_than_the_minimum_stage() {
    let mut chosen = 0;
    let mut folded = 0;
    for width_px in (720..=3840).step_by(37) {
        for height_px in (432..=2400).step_by(29) {
            let s = screen(width_px, height_px);
            for edge in Edge::ALL {
                let a = arrange(s, edge, &PERSONAL);
                check(s, &a);
                assert_eq!(a.folded, !s.fits(edge), "{s:?} {edge:?}");
                folded += usize::from(a.folded);
            }
            for content in [Content::default(), CONTROLS, TALL] {
                if let Some(edge) = choose(s, content) {
                    assert!(s.fits(edge) && s.suits(edge), "{s:?} {content:?}");
                    chosen += 1;
                }
            }
        }
    }
    assert!(chosen > 10_000 && folded > 500, "{chosen} {folded}");
}

#[test]
fn the_minimum_screen_for_each_edge_is_the_design_files() {
    let (w, h) = CELL_PX;
    for edge in [Edge::Bottom, Edge::Top] {
        assert!(screen(80 * w, 27 * h).fits(edge));
        assert!(!screen(80 * w - 1, 27 * h).fits(edge));
        assert!(!screen(80 * w, 27 * h - 1).fits(edge));
    }
    for edge in [Edge::Left, Edge::Right] {
        assert!(screen(96 * w, 24 * h).fits(edge));
        assert!(!screen(96 * w - 1, 24 * h).fits(edge));
        assert!(!screen(96 * w, 24 * h - 1).fits(edge));
    }
}

#[test]
fn a_full_row_lands_on_the_design_files_columns() {
    let a = arrange(screen(160 * 9, 50 * 18), Edge::Bottom, &PERSONAL);
    let at: Vec<(Cell, u32, u32)> = a.cells.iter().map(|&(c, r)| (c, r.col, r.cols)).collect();
    assert_eq!(
        at,
        [
            (Cell::Calendar, 1, 16),
            (Cell::Eye, 18, 6),
            (Cell::Held, 25, 8),
            (Cell::Health, 34, 12),
            (Cell::Interests, 47, 12),
            (Cell::Family, 60, 12),
            (Cell::Projects, 73, 12),
            (Cell::Travel, 86, 12),
            (Cell::Layout, 125, 12),
            (Cell::Time, 138, 12),
            (Cell::Look, 151, 8),
        ]
    );
    assert!(a.cells.iter().all(|&(_, r)| r.row == 47 && r.rows == 3));
    assert_eq!((a.stage.rows, a.rail.row), (47, 47));
    // Ungranted personal cells do not show.
    let bare: Vec<Cell> = arrange(LAPTOP, Edge::Top, &[])
        .cells
        .iter()
        .map(|c| c.0)
        .collect();
    assert_eq!(
        bare,
        [Cell::Eye, Cell::Held, Cell::Layout, Cell::Time, Cell::Look]
    );
}

#[test]
fn a_column_stacks_three_row_slots_from_both_ends() {
    let a = arrange(LAPTOP, Edge::Right, &PERSONAL);
    let (cols, rows) = LAPTOP.cells();
    assert_eq!(
        a.rail,
        Rect {
            col: cols - 16,
            row: 0,
            cols: 16,
            rows
        }
    );
    let rows_at: Vec<(Cell, u32)> = a.cells.iter().map(|&(c, r)| (c, r.row)).collect();
    assert_eq!(
        rows_at,
        [
            (Cell::Calendar, 0),
            (Cell::Eye, 3),
            (Cell::Held, 6),
            (Cell::Health, 9),
            (Cell::Interests, 12),
            (Cell::Family, 15),
            (Cell::Projects, 18),
            (Cell::Travel, 21),
            (Cell::Layout, rows - 9),
            (Cell::Time, rows - 6),
            (Cell::Look, rows - 3),
        ]
    );
    assert!(a.cells.iter().all(|&(_, r)| r.cols == 16 && r.rows == 3));
}

#[test]
fn a_short_edge_drops_cells_in_order_and_keeps_the_eye_and_layout() {
    let mut seen_drops = 0;
    for (width_px, height_px) in [
        (720, 900),
        (900, 900),
        (1100, 900),
        (1440, 432),
        (1440, 600),
    ] {
        let s = screen(width_px, height_px);
        for edge in Edge::ALL.into_iter().filter(|&e| s.fits(e)) {
            let kept: Vec<Cell> = arrange(s, edge, &PERSONAL)
                .cells
                .iter()
                .map(|c| c.0)
                .collect();
            let dropped = Cell::ALL.len() - kept.len();
            seen_drops = seen_drops.max(dropped);
            let expected: Vec<Cell> = Cell::ALL
                .into_iter()
                .filter(|c| !DROP_ORDER[..dropped].contains(c))
                .collect();
            assert_eq!(kept, expected, "{s:?} {edge:?}");
            assert!(kept.contains(&Cell::Eye) && kept.contains(&Cell::Layout));
        }
    }
    // 80 columns hold 6 cells of a full row; 24 rows hold 8 slots.
    assert_eq!(
        arrange(screen(720, 900), Edge::Bottom, &PERSONAL)
            .cells
            .len(),
        6
    );
    assert_eq!(
        arrange(screen(1440, 432), Edge::Left, &PERSONAL)
            .cells
            .len(),
        8
    );
    assert_eq!(seen_drops, 5);
}

#[test]
fn a_screen_too_small_for_its_edge_folds_the_rail_to_the_eye_in_its_corner() {
    let s = screen(720, 432);
    let (cols, rows) = s.cells();
    let corner = |edge| arrange(s, edge, &PERSONAL).cells;
    let eye = |col, row| {
        vec![(
            Cell::Eye,
            Rect {
                col,
                row,
                cols: 6,
                rows: 3,
            },
        )]
    };
    assert_eq!(corner(Edge::Bottom), eye(0, rows - 3));
    assert_eq!(corner(Edge::Top), eye(0, 0));
    assert_eq!(corner(Edge::Left), eye(0, 0));
    assert_eq!(corner(Edge::Right), eye(cols - 6, 0));
    let a = arrange(s, Edge::Bottom, &PERSONAL);
    assert!(a.folded);
    assert_eq!((a.stage.cols, a.stage.rows), (80, 24));
}

#[test]
fn edges_read_and_write_their_names() {
    for edge in Edge::ALL {
        assert_eq!(Edge::from_name(edge.name()), Some(edge));
    }
    assert_eq!(Edge::from_name("Bottom"), None);
}

#[test]
fn the_eye_boxes_land_on_the_design_files_and_stay_square_inside_the_stage() {
    let a = arrange(LAPTOP, Edge::Bottom, &PERSONAL);
    let at = |col, row, cols, rows| Rect {
        col,
        row,
        cols,
        rows,
    };
    assert_eq!(a.eye_box(Placement::Rail), at(18, 47, 6, 3));
    assert_eq!(a.eye_box(Placement::Corner), at(2, 37, 16, 8));
    assert_eq!(a.eye_box(Placement::Centre), at(52, 9, 56, 28));
    for width_px in (720..=3840).step_by(97) {
        for height_px in (432..=2400).step_by(89) {
            let s = screen(width_px, height_px);
            for edge in Edge::ALL {
                let a = arrange(s, edge, &PERSONAL);
                let eye = a.cells.iter().find(|(c, _)| *c == Cell::Eye).map(|c| c.1);
                assert_eq!(Some(a.eye_box(Placement::Rail)), eye, "{s:?} {edge:?}");
                for p in [Placement::Corner, Placement::Centre] {
                    let r = a.eye_box(p);
                    assert!(contains(a.stage, r), "{s:?} {edge:?} {p:?}");
                    assert_eq!(r.cols * CELL_PX.0, r.rows * CELL_PX.1, "{s:?} {p:?}");
                }
                // Growing, the eye stays on its own side of the screen.
                let (small, large) = (a.eye_box(Placement::Rail), a.eye_box(Placement::Corner));
                let left = |r: Rect| 2 * r.col + r.cols <= 2 * a.stage.col + a.stage.cols;
                let above = |r: Rect| 2 * r.row + r.rows <= 2 * a.stage.row + a.stage.rows;
                assert_eq!(left(small), left(large), "{s:?} {edge:?}");
                assert_eq!(above(small), above(large), "{s:?} {edge:?}");
            }
        }
    }
}
