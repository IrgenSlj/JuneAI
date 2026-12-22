//! The desk's feed and pacing, without a window: a recording moves the eye
//! cue by cue, and an idle desk stops drawing.

use june_desk::pace::{self, BREATHING_HZ, Motion, Pace, QUIET, Repaint};
use june_desk::replay::{BEAT, LATE, Replay};
use june_protocol::{Cue, Event, EventBody};
use june_screen::{Eye, State, state_for};

const V1_EVENTS: &str = include_str!("../../../tests/fixtures/journal/v1.events.jsonl");
const FRAME: f64 = 1.0 / 60.0;

fn cues(text: &str) -> Vec<Cue> {
    text.lines()
        .filter_map(
            |line| match serde_json::from_str::<Event>(line).ok()?.body {
                EventBody::Cue { cue } => Some(cue),
                _ => None,
            },
        )
        .collect()
}

#[test]
fn the_eye_follows_every_cue_of_the_recording_as_it_plays() {
    let cues = cues(V1_EVENTS);
    assert_eq!(cues.len(), 25);
    let mut replay = Replay::parse(V1_EVENTS).expect("the v1 recording parses");
    let mut eye = Eye::new(1, false);
    let mut seen = 0;
    let mut before = State::Idle;
    let mut now = 0.0;
    while seen < cues.len() {
        now += FRAME;
        if replay.feed(&mut eye, now, true) {
            let cue = &cues[seen];
            assert_eq!(eye.state(), state_for(cue), "cue {seen}: {cue:?}");
            if *cue != Cue::Passed {
                before = state_for(cue);
            }
            seen += 1;
        }
        eye.tick(FRAME);
        if seen > 0 && cues[seen - 1] == Cue::Passed && now > f64::from(seen as u32) * BEAT + 1.0 {
            assert_eq!(eye.state(), before, "confident lasts 0.9 s");
        }
    }
    assert_eq!(replay.next_at(), None);
}

#[test]
fn a_hidden_window_catches_up_without_the_passed_check() {
    let passed = r#"{"seq":1,"body":{"type":"cue","cue":{"type":"working","tools":1}}}
{"seq":2,"body":{"type":"cue","cue":{"type":"passed"}}}"#;
    let mut late = Replay::parse(passed).expect("parses");
    let mut eye = Eye::new(1, false);
    assert!(late.feed(&mut eye, 2.0 * BEAT + LATE, true));
    assert_eq!(
        eye.state(),
        State::Working,
        "the working cue is late, the passed one too"
    );

    let mut hidden = Replay::parse(passed).expect("parses");
    let mut eye = Eye::new(1, false);
    assert!(hidden.feed(&mut eye, BEAT, false));
    assert!(hidden.feed(&mut eye, 2.0 * BEAT, false));
    assert_eq!(
        eye.state(),
        State::Working,
        "nothing shows as live while hidden"
    );

    let mut live = Replay::parse(passed).expect("parses");
    let mut eye = Eye::new(1, false);
    assert!(live.feed(&mut eye, BEAT, true));
    assert!(live.feed(&mut eye, 2.0 * BEAT, true));
    assert_eq!(eye.state(), State::Confident);
}

#[test]
fn a_bad_line_names_its_number() {
    let text = "{\"seq\":1,\"body\":{\"type\":\"cue\",\"cue\":{\"type\":\"idle\"}}}\n\nnot json\n";
    let error = Replay::parse(text).expect_err("line 3 is not an event");
    assert_eq!(error.line, 3);
    assert!(error.to_string().starts_with("line 3: "));
}

#[test]
fn an_idle_desk_stills_after_the_quiet_and_then_draws_nothing() {
    let mut eye = Eye::new(7, false);
    let mut pace = Pace::new(0.0);
    let mut now = 0.0;
    let mut still_at = None;
    let mut breaths = 0;
    while now < QUIET + 30.0 {
        now += FRAME;
        let frame = eye.tick(FRAME);
        let motion = pace::motion(&eye, &frame);
        let repaint = pace.after_frame(now, motion, None);
        if pace.is_still() {
            assert_eq!(repaint, Repaint::Never);
            still_at = Some(now);
            break;
        }
        if motion == Motion::Moving {
            assert_eq!(repaint, Repaint::Now);
        } else {
            breaths += 1;
            assert_eq!(repaint, Repaint::After(1.0 / BREATHING_HZ));
        }
    }
    assert!(breaths > 0, "the idle eye breathes below the display rate");
    let still_at = still_at.expect("the idle eye comes to rest within 30 s of the quiet");
    assert!(still_at >= QUIET);
    assert_eq!(
        pace.after_frame(still_at + 60.0, Motion::Resting, Some(still_at + 90.0)),
        Repaint::After(30.0)
    );
    pace.wake(still_at + 60.0);
    assert!(!pace.is_still());
    assert_eq!(
        pace.after_frame(still_at + 60.0, Motion::Moving, None),
        Repaint::Now
    );
    let soon = pace.after_frame(still_at + 60.0, Motion::Breathing, Some(still_at + 60.01));
    assert!(
        matches!(soon, Repaint::After(s) if (s - 0.01).abs() < 1e-9),
        "a due event comes before the next breath: {soon:?}"
    );
}
