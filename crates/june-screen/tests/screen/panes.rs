//! The pane solver: design round 5's own four layouts to the cell, and what
//! holds for any panes on any stage.

use std::time::Duration;

use june_screen::Placement;
use june_screen::layout::{Arranger, By, Refusal as Held, SPLIT_GAP};
use june_screen::motion::Rng;
use june_screen::panes::{Ask, CHAT, Density, GUTTER, Kind, Pane, Panes, Refusal, Share, Side};
use june_screen::rail::{Content, Edge, Rect, Screen, arrange};

/// The stage of the design's boards.
const STAGE: Rect = Rect {
    col: 0,
    row: 0,
    cols: 160,
    rows: 47,
};
const LAPTOP: Screen = Screen {
    width_px: 1440,
    height_px: 900,
};
const PLAIN: Content = Content {
    height: false,
    controls_along_bottom: false,
};

fn pane(id: &str, kind: Kind) -> Pane {
    let id = id.to_owned();
    Pane { id, kind }
}

fn below(split: &str, keeps: Share) -> Option<Ask> {
    Some(Ask {
        split: split.to_owned(),
        side: Side::Below,
        keeps,
    })
}

fn stage_of(first: Pane) -> Panes {
    let mut panes = Panes::new(first);
    panes.set_density(Density::Console);
    panes
}

/// Each pane as the design file writes it: the id, then the cells from the
/// first column and row up to the last ones, which are not in it.
fn cells(panes: &Panes, stage: Rect) -> Vec<(String, [u32; 4])> {
    let tiles = panes.tiles(stage);
    assert!(tiles.hidden.is_empty(), "{:?}", tiles.hidden);
    let ends = |r: Rect| [r.col, r.row, r.col + r.cols, r.row + r.rows];
    let each = tiles.panes.into_iter();
    each.map(|(pane, at)| (pane.id, ends(at))).collect()
}

fn s(secs: u64) -> Duration {
    Duration::from_secs(secs)
}

#[test]
fn the_designs_four_layouts_come_out_to_the_cell() {
    let expect = |panes: &Panes, cells_of: &[(&str, [u32; 4])]| {
        let named: Vec<_> = cells_of.iter().map(|&(id, c)| (id.to_owned(), c)).collect();
        assert_eq!(cells(panes, STAGE), named);
    };
    // A map beside the talk that goes on.
    let mut walk = Panes::default();
    walk.set_density(Density::Pair);
    walk.open(pane("map", Kind::AsciiArt), None, STAGE).unwrap();
    expect(&walk, &[(CHAT, [0, 0, 80, 47]), ("map", [81, 0, 160, 47])]);

    // A table, then a chart: the talk keeps its size.
    let mut lights = stage_of(pane(CHAT, Kind::Conversation));
    lights.open(pane("tab", Kind::Table), None, STAGE).unwrap();
    lights.open(pane("ch", Kind::Chart), None, STAGE).unwrap();
    expect(
        &lights,
        &[
            (CHAT, [0, 0, 80, 47]),
            ("tab", [81, 0, 160, 23]),
            ("ch", [81, 24, 160, 47]),
        ],
    );

    // The morning: each takes the largest free pane.
    let mut morning = stage_of(pane("sum", Kind::Text));
    for (id, kind) in [
        ("sky", Kind::Animation),
        ("cal", Kind::Calendar),
        ("wx", Kind::Chart),
    ] {
        morning.open(pane(id, kind), None, STAGE).unwrap();
    }
    expect(
        &morning,
        &[
            ("sum", [0, 0, 119, 47]),
            ("sky", [120, 0, 160, 11]),
            ("wx", [120, 12, 160, 23]),
            ("cal", [120, 24, 160, 47]),
        ],
    );

    // The loop asks for the strip below the film; the talk splits the strip.
    let mut film = stage_of(pane("vid", Kind::Video));
    let ask = below("vid", Share::TwoThirds);
    film.open(pane("cut", Kind::Chart), ask, STAGE).unwrap();
    film.open(pane(CHAT, Kind::Conversation), None, STAGE)
        .unwrap();
    expect(
        &film,
        &[
            ("vid", [0, 0, 160, 31]),
            ("cut", [0, 32, 80, 47]),
            (CHAT, [81, 32, 160, 47]),
        ],
    );
}

#[test]
fn a_new_pane_splits_the_largest_not_in_focus() {
    for (keeps, split) in [(Share::TwoThirds, "tab"), (Share::Third, "ch")] {
        let mut panes = stage_of(pane(CHAT, Kind::Conversation));
        panes.open(pane("tab", Kind::Table), None, STAGE).unwrap();
        let ask = below("tab", keeps);
        panes.open(pane("ch", Kind::Chart), ask, STAGE).unwrap();
        let before = cells(&panes, STAGE);
        panes.open(pane("new", Kind::Texture), None, STAGE).unwrap();
        let after = cells(&panes, STAGE);
        let moved = before.iter().filter(|tile| !after.contains(tile));
        assert_eq!(moved.map(|(id, _)| id).collect::<Vec<_>>(), [split]);
    }
}

/// Every cell of `stage` belongs to one pane or one gutter, and every pane
/// has its least size unless it is alone.
fn check(panes: &Panes, stage: Rect) {
    let tiles = panes.tiles(stage);
    let mut covered = vec![0_u8; (stage.cols * stage.rows) as usize];
    let rects = tiles.panes.iter().map(|(_, at)| *at);
    for at in rects.chain(tiles.gutters.iter().copied()) {
        assert!(stage.holds(at), "{at:?} on {stage:?}");
        for row in at.row..at.row + at.rows {
            for col in at.col..at.col + at.cols {
                covered[((row - stage.row) * stage.cols + col - stage.col) as usize] += 1;
            }
        }
    }
    assert!(covered.iter().all(|&n| n == 1), "{tiles:?} on {stage:?}");
    for (pane, at) in &tiles.panes {
        let (cols, rows) = pane.kind.least();
        let alone = tiles.panes.len() == 1;
        assert!(alone || at.cols >= cols && at.rows >= rows, "{tiles:?}");
    }
    let shown = tiles.panes.iter().any(|(pane, _)| pane.id == panes.focus());
    assert!(shown, "the pane in focus never steps back");
}

#[test]
fn any_panes_cover_any_stage_and_only_the_pane_split_moves() {
    let mut rng = Rng::new(7);
    let mut below_n = |n: usize| (rng.next_f64() * n as f64) as usize;
    let screens = [
        (1440, 900),
        (2560, 1080),
        (900, 1440),
        (1920, 1200),
        (760, 500),
    ];
    let (mut opened, mut stepped_back) = (0, 0);
    for round in 0..400 {
        let (width_px, height_px) = screens[below_n(screens.len())];
        let screen = Screen {
            width_px,
            height_px,
        };
        let stage = arrange(screen, Edge::ALL[below_n(4)], &[]).stage;
        let mut panes = stage_of(pane("0", Kind::ALL[below_n(10)]));
        for n in 1..9 {
            let id = |n: usize| n.to_string();
            let _ = panes.set_focus(&id(below_n(n)));
            let new = pane(&id(n), Kind::ALL[below_n(10)]);
            let ask = (below_n(3) == 0).then(|| Ask {
                split: id(below_n(n)),
                side: [Side::Right, Side::Below][below_n(2)],
                keeps: [Share::Quarter, Share::Third, Share::ThreeQuarters][below_n(3)],
            });
            let before = (panes.clone(), panes.tiles(stage).panes);
            if panes.open(new, ask, stage).is_ok() {
                opened += 1;
                let after = panes.tiles(stage).panes;
                let moved = before.1.iter().filter(|tile| !after.contains(tile)).count();
                assert_eq!(moved, 1, "round {round}: one pane made room");
                let mut closed = panes.clone();
                closed.close(&id(n)).unwrap();
                assert_eq!(closed, before.0, "closing gives the room back");
            }
            check(&panes, stage);
            // The same layout on any other stage, and back.
            for &(width_px, height_px) in &screens {
                let screen = Screen {
                    width_px,
                    height_px,
                };
                let other = screen.stage(Some(Edge::Left));
                check(&panes, other);
                stepped_back += panes.tiles(other).hidden.len();
            }
            if below_n(4) == 0 {
                let _ = panes.close(&id(below_n(n)));
                check(&panes, stage);
            }
        }
    }
    assert!(
        opened > 500 && stepped_back > 500,
        "{opened} {stepped_back}"
    );
}

#[test]
fn the_newest_pane_not_in_focus_steps_back_and_returns_with_the_room() {
    let mut panes = stage_of(pane(CHAT, Kind::Conversation));
    for (id, kind) in [("tab", Kind::Table), ("ch", Kind::Chart)] {
        panes.open(pane(id, kind), None, STAGE).unwrap();
    }
    let hidden = |panes: &Panes, stage: Rect| -> Vec<String> {
        let hidden = panes.tiles(stage).hidden.into_iter();
        hidden.map(|pane| pane.id).collect()
    };
    let low = Rect { rows: 16, ..STAGE };
    let small = Rect { cols: 60, ..STAGE };
    assert_eq!(hidden(&panes, low), ["ch"]);
    assert_eq!(hidden(&panes, small), ["tab", "ch"]);
    panes.set_focus("ch").unwrap();
    assert_eq!(hidden(&panes, low), ["tab"]);
    assert!(
        hidden(&panes, STAGE).is_empty(),
        "with the room, all are back"
    );

    // The person's switch does the same.
    panes.set_density(Density::Pair);
    assert_eq!(hidden(&panes, STAGE), ["tab"]);
    let new = || pane("new", Kind::Texture);
    assert_eq!(panes.open(new(), None, STAGE), Err(Refusal::Full(2)));
    panes.set_density(Density::Console);
    assert_eq!(panes.open(new(), None, low), Err(Refusal::NoRoom));
    assert_eq!(panes.open(new(), None, STAGE), Ok(()));
}

#[test]
fn a_pane_that_cannot_open_or_close_says_why() {
    let mut panes = Panes::default();
    let chart = |id| pane(id, Kind::Chart);
    let full = panes.open(chart("a"), None, STAGE).unwrap_err();
    assert_eq!(full.to_string(), "the stage is set to one pane");
    panes.set_density(Density::Console);
    let again = panes.open(chart(CHAT), None, STAGE);
    assert_eq!(again, Err(Refusal::AlreadyOpen));
    let nowhere = panes.open(chart("a"), below("gone", Share::Half), STAGE);
    assert_eq!(nowhere, Err(Refusal::NotOpen));
    let low = Rect { rows: 22, ..STAGE };
    let under = below(CHAT, Share::Half);
    assert_eq!(panes.open(chart("a"), under, low), Err(Refusal::NoRoom));
    assert_eq!(panes.close("a"), Err(Refusal::NotOpen));
    assert_eq!(panes.close(CHAT), Err(Refusal::Last));
    assert_eq!(panes.fold(), Err(Refusal::Last));
    assert_eq!(panes, {
        let mut untouched = Panes::default();
        untouched.set_density(Density::Console);
        untouched
    });
    // The focus of a closed pane goes to the oldest.
    panes.open(chart("a"), None, STAGE).unwrap();
    panes.set_focus("a").unwrap();
    panes.close("a").unwrap();
    assert_eq!(panes.focus(), CHAT);
}

fn split_desk() -> Arranger {
    let mut desk = Arranger::new(LAPTOP, PLAIN);
    desk.set_density(Density::Console);
    let map = pane("map", Kind::AsciiArt);
    desk.open(map, None, s(10), false).unwrap();
    desk
}

#[test]
fn one_undo_brings_the_panes_back_and_june_leaves_it_so() {
    let mut desk = split_desk();
    let split = desk.tiles();
    let table = || pane("tab", Kind::Table);
    let change = desk.open(table(), None, s(20), false).unwrap();
    assert_eq!(desk.cue(s(21)), Some(change.clone()));
    desk.focus("map").unwrap();
    assert_eq!(desk.undo(), Some(change));
    assert_eq!(desk.tiles(), split);
    assert_eq!(
        desk.panes().focus(),
        "map",
        "the person stays where they are"
    );
    let again = desk.open(table(), None, s(30), false);
    assert_eq!(again, Err(Held::Undone));
    desk.allow();
    desk.open(table(), None, s(30), false).unwrap();

    // The end of the task, and the person's own close, come back too.
    let three = desk.tiles();
    desk.fold(s(40), false).unwrap();
    assert_eq!(desk.tiles().panes.len(), 1);
    desk.undo();
    assert_eq!(desk.tiles(), three);
    desk.close("tab", By::Person, s(41), true).unwrap();
    assert_eq!(desk.tiles(), split);
    // Undoing leaves the person's switch where they put it.
    desk.set_density(Density::Pair);
    desk.undo();
    assert_eq!(desk.tiles().panes.len(), 2);
    desk.set_density(Density::Console);
    assert_eq!(desk.tiles(), three);
}

#[test]
fn june_splits_nothing_while_the_person_types_nor_twice_in_two_seconds() {
    let mut desk = split_desk();
    let shown = desk.tiles();
    let table = || pane("tab", Kind::Table);
    let soon = s(10) + SPLIT_GAP - Duration::from_millis(1);
    assert_eq!(desk.open(table(), None, soon, false), Err(Held::TooSoon));
    assert_eq!(desk.open(table(), None, s(60), true), Err(Held::Input));
    assert_eq!(desk.close("map", By::June, s(60), true), Err(Held::Input));
    assert_eq!(desk.fold(s(60), true), Err(Held::Input));
    assert_eq!((desk.tiles(), desk.history().len()), (shown, 1));
    desk.close("map", By::Person, soon, true).unwrap();
}

#[test]
fn june_moves_the_rail_nowhere_that_hides_a_pane() {
    // 100 columns hold the talk beside a film; 84 do not.
    let screen = Screen {
        width_px: 900,
        height_px: 700,
    };
    let mut desk = Arranger::new(screen, PLAIN);
    desk.set_density(Density::Pair);
    let film = pane("film", Kind::Video);
    desk.open(film, None, s(0), false).unwrap();
    let tall = Content {
        height: true,
        ..PLAIN
    };
    let moved = desk.changed(screen, tall, s(300), false);
    assert_eq!(moved, Err(Held::Crowded));
    desk.pin(Some(Edge::Left), s(301));
    assert_eq!(desk.tiles().hidden.len(), 1, "the person may");
}

#[test]
fn the_eye_leaves_the_rail_only_for_a_place_over_words() {
    let at = arrange(LAPTOP, Edge::Bottom, &[]);
    let of = |desk: &Arranger, want: Placement| want.among(&desk.tiles(), &at);
    let (corner, centre, rail) = (Placement::Corner, Placement::Centre, Placement::Rail);
    let mut desk = Arranger::new(LAPTOP, PLAIN);
    assert_eq!(
        [corner, centre].map(|want| of(&desk, want)),
        [corner, centre]
    );
    // The map lies at the far end from the eye; with the rail on the right
    // it lies under the eye's corner.
    desk = split_desk();
    assert_eq!([corner, centre].map(|want| of(&desk, want)), [corner, rail]);
    let right = arrange(LAPTOP, Edge::Right, &[]);
    assert_eq!(corner.among(&desk.tiles(), &right), rail);
    desk.close("map", By::Person, s(20), false).unwrap();
    let text = pane("text", Kind::Text);
    desk.open(text, None, s(30), false).unwrap();
    assert_eq!([corner, centre].map(|want| of(&desk, want)), [corner, rail]);
    assert_eq!(of(&desk, rail), rail);
    // The talk keeps three quarters, so the centre is all its own; but it
    // belongs to an undivided stage.
    let mut desk = Arranger::new(LAPTOP, PLAIN);
    desk.set_density(Density::Pair);
    desk.open(pane("sea", Kind::Texture), None, s(0), false)
        .unwrap();
    assert!(desk.tiles().panes[0].1.holds(at.eye_box(centre)));
    assert_eq!(of(&desk, centre), rail);
}

#[test]
fn a_gutter_is_one_cell_across() {
    let tiles = split_desk().tiles();
    assert_eq!(tiles.gutters.len(), 1);
    assert_eq!((tiles.gutters[0].cols, tiles.gutters[0].rows), (GUTTER, 47));
}
