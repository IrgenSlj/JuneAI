//! The bar's words: one line for each part of the day, quiet with nothing to
//! say.

use june_screen::day::{Act, Day, Part, Tone};
use june_screen::rail::{Edge, ROW_RAIL, Screen, arrange};
use serde_json::{Value, json};

fn cells(told: &Value) -> [(String, Tone); 4] {
    let day = Day::read(told);
    Part::ALL.map(|part| day.cell(part, Some("open")))
}

fn reminder(name: &str, days: i64, time: &str, text: &str, passed: bool) -> Value {
    json!({ "day": "2026-12-31", "name": name, "in": days, "time": time, "text": text,
        "passed": passed })
}

#[test]
fn a_day_with_nothing_in_it_is_quiet() {
    for told in [
        json!({}),
        json!({ "ahead": [], "done": [], "agents": [], "waiting": [] }),
    ] {
        for (words, tone) in cells(&told) {
            assert!(!words.is_empty());
            assert_eq!(tone, Tone::Quiet, "{words}");
        }
    }
    // What June does in the open conversation shows there.
    let told = json!({ "agents": [{ "running": "open" }] });
    assert_eq!(cells(&told)[2].1, Tone::Quiet);
}

#[test]
fn each_cell_says_the_one_thing_that_matters_most() {
    let told = json!({
        "ahead": [reminder("Today", 0, "18:00", "call Ana", false),
            reminder("Tomorrow", 1, "08:00", "bins", false)],
        "done": [{ "name": "Today", "in": 0, "text": "gym: 1 hour" },
            { "name": "Today", "in": 0, "text": "run: 5 km" },
            { "name": "Yesterday", "in": -1, "text": "swim" }],
        "agents": [{ "running": "other" }, { "routine": "Brief", "name": "Tomorrow", "time": "07:30" }],
        "waiting": [{ "thread": "a", "title": "Plants", "count": 1 },
            { "thread": "b", "title": "Notes", "count": 2 }],
    });
    let said = [
        ("18:00 call Ana", Tone::Plain),
        ("gym: 1 hour +1", Tone::Plain),
        ("June is at work", Tone::Plain),
        ("3 changes to decide", Tone::Wants),
    ];
    assert_eq!(
        cells(&told),
        said.map(|(words, tone)| (words.to_owned(), tone))
    );

    let only = |name: &str, value: Value| cells(&json!({ name: value }));
    let passed = reminder("Today", 0, "09:00", "dentist", true);
    let tomorrow = reminder("Tomorrow", 1, "08:00", "bins", false);
    assert_eq!(
        only("ahead", json!([passed, tomorrow]))[0],
        ("1 to tick".into(), Tone::Wants)
    );
    assert_eq!(
        only("ahead", json!([tomorrow]))[0],
        ("Tomorrow bins".into(), Tone::Plain)
    );
    let agents = json!([{ "routine": "Brief", "name": "Tomorrow", "time": "07:30" }]);
    assert_eq!(
        only("agents", agents)[2],
        ("Tomorrow 07:30 Brief".into(), Tone::Plain)
    );
    let agents = json!([{ "running": "other" }, { "visitor": "a program" }]);
    assert_eq!(
        only("agents", agents)[2],
        ("a program is in".into(), Tone::Wants)
    );
}

#[test]
fn an_appointment_says_until_when_and_one_of_all_day_gives_way_to_an_hour() {
    let appointment = |time: &str, until: &str, text: &str| {
        json!({ "day": "2026-12-31", "name": "Today", "in": 0, "time": time, "until": until,
            "text": text, "passed": false, "calendar": true })
    };
    let fair = appointment("", "", "fair");
    let told = json!({ "ahead": [fair, appointment("09:00", "10:30", "dentist"),
        reminder("Today", 0, "18:00", "call Ana", false)] });
    assert_eq!(cells(&told)[0], ("09:00 dentist".into(), Tone::Plain));
    let lines = Day::read(&told).lines(Part::Today);
    let words: Vec<_> = lines.iter().map(|line| &line.words[..]).collect();
    let said = [
        "All day: fair (calendar)",
        "09:00 to 10:30 dentist (calendar)",
        "18:00 call Ana",
    ];
    assert_eq!(words, said);
    assert!(lines.iter().all(|line| line.act.is_none()));

    let told = json!({ "ahead": [fair] });
    assert_eq!(cells(&told)[0], ("Today fair".into(), Tone::Plain));
    // Why the calendar is missing stands on the page; the bar stays quiet.
    let closed = json!({ "ahead": [], "calendar": "not allowed" });
    assert_eq!(cells(&closed)[0].1, Tone::Quiet);
    assert_eq!(
        Day::read(&closed).lines(Part::Today)[0].words,
        "not allowed"
    );
}

#[test]
fn a_passed_reminder_can_be_ticked_and_a_waiting_change_opened() {
    let day = Day::read(&json!({
        "ahead": [reminder("Today", 0, "09:00", "dentist", true),
            reminder("Today", 0, "18:00", "call Ana", false)],
        "waiting": [{ "thread": "b", "title": "Notes", "count": 2 }],
    }));
    let ahead = day.lines(Part::Today);
    assert_eq!(
        ahead[0].act,
        Some(Act::Done("2026-12-31 09:00 dentist".into()))
    );
    assert_eq!(
        (&ahead[1].words[..], &ahead[1].act),
        ("18:00 call Ana", &None)
    );
    let waits = day.lines(Part::Waiting);
    assert_eq!(waits[0].words, "Notes (2 changes)");
    assert_eq!(waits[0].act, Some(Act::Open("b".into())));
}

/// Beside the eye, inside the rail, apart from each other, on every screen
/// that has a rail.
#[test]
fn the_four_cells_fit_wherever_there_is_a_rail() {
    for (width_px, height_px) in [
        (720, 500),
        (900, 1500),
        (1200, 720),
        (2400, 1000),
        (3000, 700),
    ] {
        let screen = Screen {
            width_px,
            height_px,
        };
        for edge in Edge::ALL {
            let arrangement = arrange(screen, edge, &[]);
            let tiles = arrangement.bar(4);
            if arrangement.folded {
                assert!(tiles.is_empty());
                continue;
            }
            assert_eq!(tiles.len(), 4, "{width_px}x{height_px} {}", edge.name());
            let eye = arrangement.eye_box(june_screen::Placement::Rail);
            let mut before = eye;
            for tile in tiles {
                assert!(arrangement.rail.holds(tile) && tile.cols >= 15);
                assert_eq!(tile.rows, ROW_RAIL);
                let apart = match edge.is_side() {
                    true => tile.row >= before.row + before.rows,
                    false => tile.col > before.col + before.cols,
                };
                assert!(apart, "{tile:?} after {before:?}");
                before = tile;
            }
        }
    }
}
