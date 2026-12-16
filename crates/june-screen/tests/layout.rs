use std::time::Duration;

use june_screen::layout::{Arranger, By, CATALOG, Layout, MOVE_GAP, Refusal};
use june_screen::rail::{Content, Edge, Screen, arrange};
use serde_json::{Value, json};

const LAPTOP: Screen = Screen {
    width_px: 1440,
    height_px: 900,
};
const TALL: Content = Content {
    height: true,
    controls_along_bottom: false,
};
const CONTROLS: Content = Content {
    height: false,
    controls_along_bottom: true,
};
const PLAIN: Content = Content {
    height: false,
    controls_along_bottom: false,
};

fn s(secs: u64) -> Duration {
    Duration::from_secs(secs)
}

fn at(edge: Edge) -> Layout {
    Layout {
        edge,
        pinned: false,
    }
}

fn rail(edge: &str) -> Value {
    json!({ "rail": edge })
}

#[test]
fn june_moves_the_rail_when_the_content_changes() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    assert_eq!(a.layout(), at(Edge::Bottom));
    let moved = a.changed(LAPTOP, TALL, s(0), false).unwrap().unwrap();
    assert_eq!(
        (moved.from, moved.to, moved.by),
        (at(Edge::Bottom), at(Edge::Left), By::June)
    );
    assert_eq!(a.changed(LAPTOP, TALL, s(500), false), Ok(None));
    // A turned screen is a change too.
    let portrait = Screen {
        width_px: 900,
        height_px: 1440,
    };
    assert_eq!(
        a.changed(portrait, TALL, s(600), false)
            .unwrap()
            .unwrap()
            .to,
        at(Edge::Bottom)
    );
}

#[test]
fn june_holds_still_while_the_content_does() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    a.pin(Some(Edge::Left), s(0));
    a.pin(None, s(1));
    assert_eq!(a.layout(), at(Edge::Left));
    assert_eq!(
        a.changed(LAPTOP, PLAIN, s(500), false),
        Err(Refusal::Unchanged)
    );
    assert_eq!(a.layout(), at(Edge::Left));
}

#[test]
fn june_never_moves_during_input_and_a_held_move_waits_for_the_next_change() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    assert_eq!(a.changed(LAPTOP, TALL, s(0), true), Err(Refusal::Input));
    assert_eq!(
        a.changed(LAPTOP, TALL, s(1), false),
        Err(Refusal::Unchanged)
    );
    assert_eq!(a.layout(), at(Edge::Bottom));
    assert!(a.history().is_empty());
}

#[test]
fn june_moves_at_most_once_in_two_minutes() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    a.changed(LAPTOP, TALL, s(10), false).unwrap();
    let soon = s(10) + MOVE_GAP - Duration::from_millis(1);
    assert_eq!(a.changed(LAPTOP, PLAIN, soon, false), Err(Refusal::TooSoon));
    assert_eq!(a.layout(), at(Edge::Left));
    let later = s(10) + MOVE_GAP;
    assert_eq!(
        a.changed(LAPTOP, CONTROLS, later, false)
            .unwrap()
            .unwrap()
            .to,
        at(Edge::Top)
    );
}

#[test]
fn june_leaves_a_pinned_edge_and_a_pin_holds_on_any_screen() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    let pin = a.pin(Some(Edge::Bottom), s(0)).unwrap();
    assert_eq!(
        (pin.to, pin.by),
        (
            Layout {
                edge: Edge::Bottom,
                pinned: true
            },
            By::Person
        )
    );
    assert_eq!(a.pin(Some(Edge::Bottom), s(1)), None);
    assert_eq!(a.changed(LAPTOP, TALL, s(500), false), Err(Refusal::Pinned));
    assert_eq!(
        a.propose(CATALOG, &rail("left"), s(600), false),
        Err(Refusal::Pinned)
    );
    // On a screen too short for the pinned edge the rail folds there.
    let small = Screen {
        width_px: 720,
        height_px: 432,
    };
    assert_eq!(a.changed(small, TALL, s(700), false), Ok(None));
    let folded = a.arrangement(&[]);
    assert!(folded.folded && folded.edge == Edge::Bottom);
}

#[test]
fn an_undone_move_is_not_made_again_for_that_content_until_allowed() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    a.changed(LAPTOP, TALL, s(0), false).unwrap();
    assert_eq!(a.undo().unwrap().by, By::June);
    assert_eq!(a.layout(), at(Edge::Bottom));
    assert_eq!(a.changed(LAPTOP, PLAIN, s(200), false), Ok(None));
    assert_eq!(a.changed(LAPTOP, TALL, s(400), false), Err(Refusal::Undone));
    assert_eq!(
        a.propose(CATALOG, &rail("left"), s(400), false),
        Err(Refusal::Undone)
    );
    // The same edge for other content is a different move.
    let other = Content {
        height: true,
        controls_along_bottom: true,
    };
    assert_eq!(
        a.changed(LAPTOP, other, s(600), false).unwrap().unwrap().to,
        at(Edge::Left)
    );
    a.undo();
    a.allow();
    assert_eq!(
        a.changed(LAPTOP, TALL, s(800), false).unwrap().unwrap().to,
        at(Edge::Left)
    );
}

#[test]
fn a_change_and_its_undo_restore_the_layout_exactly() {
    let small = Screen {
        width_px: 900,
        height_px: 600,
    };
    let mut a = Arranger::new(LAPTOP, PLAIN);
    let steps: [&dyn Fn(&mut Arranger) -> bool; 6] = [
        &|a| {
            a.changed(LAPTOP, TALL, s(0), false)
                .is_ok_and(|c| c.is_some())
        },
        &|a| a.pin(Some(Edge::Right), s(10)).is_some(),
        &|a| a.pin(None, s(20)).is_some(),
        &|a| a.propose(CATALOG, &rail("top"), s(200), false).is_ok(),
        // A screen change that keeps the edge is not a layout change.
        &|a| a.changed(small, CONTROLS, s(400), false) == Ok(None),
        &|a| a.pin(Some(Edge::Left), s(500)).is_some(),
    ];
    let mut before = Vec::new();
    for step in steps {
        let (layout, n) = (a.layout(), a.history().len());
        assert!(step(&mut a));
        if a.history().len() > n {
            before.push(layout);
        }
    }
    assert_eq!(before.len(), 5);
    while let Some(change) = a.undo() {
        let layout = before.pop().unwrap();
        assert_eq!((change.from, a.layout()), (layout, layout));
    }
    assert!(before.is_empty());
    assert_eq!(a.arrangement(&[]), arrange(small, Edge::Bottom, &[]));
}

#[test]
fn a_move_shows_its_cue_for_ten_seconds() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    let moved = a.changed(LAPTOP, TALL, s(5), false).unwrap();
    assert_eq!(a.cue(s(5)), moved);
    assert_eq!(a.cue(s(15) - Duration::from_millis(1)), moved);
    assert_eq!(a.cue(s(15)), None);
    // A person's pin shows no cue; undoing it brings June's back.
    a.pin(Some(Edge::Left), s(6));
    assert_eq!(a.cue(s(7)), None);
    a.undo();
    assert_eq!(a.cue(s(7)), moved);
}

#[test]
fn a_proposal_passes_the_same_rules_or_is_refused_with_its_reason() {
    let mut a = Arranger::new(LAPTOP, PLAIN);
    let refused = [
        (
            a.propose(2, &rail("left"), s(0), false),
            "unknown layout catalog 2",
        ),
        (
            a.propose(CATALOG, &json!("left"), s(0), false),
            "is an object",
        ),
        (
            a.propose(CATALOG, &json!({}), s(0), false),
            "rail is bottom, top",
        ),
        (
            a.propose(CATALOG, &json!({"rail": "left", "panes": 2}), s(0), false),
            "only field",
        ),
        (
            a.propose(CATALOG, &rail("middle"), s(0), false),
            "rail is bottom, top",
        ),
        (
            a.propose(CATALOG, &rail("bottom"), s(0), false),
            "already on that edge",
        ),
        (a.propose(CATALOG, &rail("left"), s(0), true), "typing"),
    ];
    for (result, reason) in refused {
        let refusal = result.unwrap_err();
        assert!(refusal.to_string().contains(reason), "{refusal}");
    }
    assert!(a.history().is_empty());
    let moved = a.propose(CATALOG, &rail("right"), s(0), false).unwrap();
    assert_eq!((moved.to, moved.by), (at(Edge::Right), By::June));
    assert_eq!(
        a.propose(CATALOG, &rail("top"), s(60), false),
        Err(Refusal::TooSoon)
    );
    let portrait = Arranger::new(
        Screen {
            width_px: 900,
            height_px: 1440,
        },
        PLAIN,
    )
    .propose(CATALOG, &rail("left"), s(0), false);
    assert_eq!(portrait, Err(Refusal::Shape));
    let narrow = Arranger::new(
        Screen {
            width_px: 855,
            height_px: 600,
        },
        PLAIN,
    )
    .propose(CATALOG, &rail("left"), s(0), false);
    assert_eq!(narrow, Err(Refusal::Small));
}
