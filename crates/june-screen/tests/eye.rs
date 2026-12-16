use june_protocol::{Cue, WaitingOn};
use june_screen::motion::{
    MAX_PULSE_DEPTH, MIN_BLINK_GAP, PULSE_PERIOD, Spring, beat, pulse_factor,
};
use june_screen::{Controls, Eye, Frame, GazeTargets, State, state_for};

const MS: f64 = 0.001;

fn run(eye: &mut Eye, secs: f64, dt: f64) -> Vec<Frame> {
    (0..(secs / dt).round() as usize)
        .map(|_| eye.tick(dt))
        .collect()
}

fn closed_form(t: f64, settle: f64) -> f64 {
    let w = 5.834 / settle;
    1.0 - (1.0 + w * t) * (-w * t).exp()
}

fn cue_for(state: State) -> Cue {
    match state {
        State::Resting => Cue::Idle,
        State::Thinking => Cue::Thinking,
        State::Working => Cue::Working { tools: 1 },
        State::Unsure => Cue::Error { code: "e".into() },
        State::NeedsYou => Cue::Waiting {
            on: WaitingOn::Person,
        },
        State::QuietHours => Cue::Quiet,
        State::Confident => Cue::Passed,
    }
}

const CUED: [State; 6] = [
    State::Resting,
    State::Thinking,
    State::Working,
    State::Unsure,
    State::NeedsYou,
    State::QuietHours,
];

/// Times at which a blink starts: the frame where the shutter leaves 1.
fn blink_starts(frames: &[Frame], dt: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut prev = 1.0;
    for (i, f) in frames.iter().enumerate() {
        if prev == 1.0 && f.blink < 1.0 {
            out.push(i as f64 * dt);
        }
        prev = f.blink;
    }
    out
}

type Pick = fn(&Frame) -> f64;
type Own = fn(&Controls) -> f64;

#[test]
fn each_spring_channel_settles_in_its_time_without_overshoot() {
    let working = State::Working;
    let cases: [(&str, f64, State, Pick, Own); 7] = [
        ("aperture", 0.25, working, |f| f.aperture, |c| c.aperture),
        ("focus", 0.30, State::QuietHours, |f| f.focus, |c| c.focus),
        (
            "brightness",
            0.40,
            working,
            |f| f.brightness,
            |c| c.brightness,
        ),
        ("size", 0.40, working, |f| f.size, |c| c.size),
        ("churn", 0.40, working, |f| f.churn_hz, |c| c.churn_hz),
        ("corona", 0.40, working, |f| f.corona, |c| c.corona),
        (
            "kelvin",
            0.80,
            working,
            |f| 1e6 / f.kelvin,
            |c| 1e6 / c.kelvin,
        ),
    ];
    for (name, settle, state, pick, own) in cases {
        let (a, b) = (own(&State::Resting.controls()), own(&state.controls()));
        let mut eye = Eye::new(1, true);
        eye.cue(&cue_for(state));
        let frames = run(&mut eye, settle, MS);
        let step = b - a;
        let end = pick(frames.last().unwrap());
        assert!(
            (end - b).abs() <= 0.02 * step.abs() + 1e-9,
            "{name}: {end} vs {b}"
        );
        for f in &frames {
            assert!((pick(f) - a) / step <= 1.0 + 1e-9, "{name} overshoots");
        }
    }
    let mut s = Spring::new(0.0, 0.25);
    s.set_target(1.0);
    for _ in 0..250 {
        s.step(MS);
    }
    assert!((s.value() - closed_form(0.25, 0.25)).abs() < 1e-9);
}

#[test]
fn spring_target_can_change_mid_motion() {
    let mut s = Spring::new(0.0, 0.4);
    s.set_target(1.0);
    for _ in 0..100 {
        s.step(MS);
    }
    s.set_target(0.0);
    for _ in 0..3000 {
        s.step(MS);
    }
    assert!(s.is_settled());
}

fn gaze_step(dt: f64) -> (f64, Vec<(f64, f64)>) {
    let mut eye = Eye::new(1, false);
    eye.set_targets(GazeTargets {
        pointer_on_lamp: Some([1.0, 0.0]),
        ..Default::default()
    });
    let n = (0.6 / dt).round() as usize;
    let series: Vec<(f64, f64)> = (1..=n)
        .map(|i| (i as f64 * dt, eye.tick(dt).gaze[0]))
        .collect();
    let peak = series.iter().map(|p| p.1).fold(0.0, f64::max);
    (peak, series)
}

#[test]
fn gaze_overshoots_eight_percent_and_settles_by_0_185() {
    for dt in [MS, 0.016] {
        let (peak, series) = gaze_step(dt);
        assert!((1.07..=1.09).contains(&peak), "dt {dt}: peak {peak}");
        for (t, x) in series.iter().filter(|p| p.0 >= 0.185 - 1e-9) {
            assert!((x - 1.0).abs() <= 0.02, "dt {dt}: {x} at {t}");
        }
    }
}

#[test]
fn kelvin_moves_in_mireds() {
    let mut eye = Eye::new(1, true);
    eye.cue(&Cue::Working { tools: 1 });
    let frames = run(&mut eye, 0.4, MS);
    let (a, b) = (1e6 / 2400.0, 1e6 / 5000.0);
    let want = b + (a - b) * (1.0 - closed_form(0.4, 0.8));
    let got = 1e6 / frames.last().unwrap().kelvin;
    assert!((got - want).abs() / want < 0.01, "{got} vs {want}");
}

#[test]
fn pulse_peaks_at_the_clamped_depth_with_a_smaller_second_beat() {
    let samples: Vec<(f64, f64)> = (0..909)
        .map(|i| (i as f64 * MS, pulse_factor(MAX_PULSE_DEPTH, i as f64 * MS)))
        .collect();
    let first = samples
        .iter()
        .filter(|p| p.0 < 0.2)
        .map(|p| p.1)
        .fold(0.0, f64::max);
    let second = samples
        .iter()
        .filter(|p| p.0 >= 0.28)
        .map(|p| p.1)
        .fold(0.0, f64::max);
    assert!((first - 1.08).abs() < 1e-4, "{first}");
    assert!(
        ((second - 1.0) / (first - 1.0) - 0.55).abs() < 1e-3,
        "{second}"
    );
    let clamped = (0..909)
        .map(|i| pulse_factor(0.2, i as f64 * MS))
        .fold(0.0, f64::max);
    assert!((clamped - 1.08).abs() < 1e-4);
    assert_eq!(beat(PULSE_PERIOD - 0.01), 0.0);

    let mut eye = Eye::new(1, false);
    run(&mut eye, 3.0, MS);
    let top = run(&mut eye, 2.0, MS)
        .iter()
        .map(|f| f.brightness)
        .fold(0.0, f64::max);
    assert!((top / 0.4 - 1.05).abs() < 1e-3, "{top}");
}

#[test]
fn blinks_keep_their_gap_rate_and_mean() {
    for state in CUED {
        let mut eye = Eye::new(7, false);
        eye.cue(&cue_for(state));
        let starts = blink_starts(&run(&mut eye, 600.0, MS), MS);
        for w in starts.windows(2) {
            assert!(w[1] - w[0] >= MIN_BLINK_GAP - 1e-6, "{state:?}: {:?}", w);
        }
        for (i, s) in starts.iter().enumerate() {
            assert!(starts.get(i + 2).is_none_or(|t| t - s > 1.0), "{state:?}");
        }
    }
    for state in CUED {
        let mean = state.controls().blink_every_s;
        let mut eye = Eye::new(11, false);
        eye.cue(&cue_for(state));
        let starts = blink_starts(&run(&mut eye, 3000.0, 0.005), 0.005);
        let got = (starts.last().unwrap() - starts[0]) / (starts.len() - 1) as f64;
        assert!((got - mean).abs() / mean < 0.10, "{state:?}: {got}");
    }
}

#[test]
fn blink_floor_holds_across_seeds() {
    for seed in 0..40 {
        let mut eye = Eye::new(seed, false);
        eye.cue(&cue_for(State::Unsure));
        let starts = blink_starts(&run(&mut eye, 300.0, 0.01), 0.01);
        for w in starts.windows(2) {
            assert!(w[1] - w[0] >= MIN_BLINK_GAP - 1e-6, "seed {seed}: {:?}", w);
        }
    }
}

fn settled_between_blinks(eye: &mut Eye) {
    run(eye, 3.0, MS);
    while eye.tick(MS).blink < 1.0 {}
}

#[test]
fn entering_unsure_hunts_focus_twice_and_holds_blinks() {
    let mut eye = Eye::new(5, false);
    settled_between_blinks(&mut eye);
    eye.cue(&cue_for(State::Unsure));
    let frames = run(&mut eye, 0.8, MS);
    let focus: Vec<f64> = frames.iter().map(|f| f.focus).collect();
    let minima: Vec<f64> = (1..focus.len() - 1)
        .filter(|&i| focus[i] < focus[i - 1] && focus[i] <= focus[i + 1])
        .map(|i| focus[i])
        .collect();
    assert_eq!(minima.len(), 2, "{minima:?}");
    assert!(minima.iter().all(|m| (0.3..0.7).contains(m)), "{minima:?}");
    assert!(frames[..590].iter().all(|f| f.blink == 1.0));

    // A blink that falls due during the hunt waits until it ends.
    let starts = blink_starts(&run(&mut Eye::new(5, false), 60.0, MS), MS);
    let due = starts[2];
    let mut eye = Eye::new(5, false);
    run(&mut eye, due - 0.1, MS);
    eye.cue(&cue_for(State::Unsure));
    let frames = run(&mut eye, 1.0, MS);
    let first = blink_starts(&frames, MS)[0];
    assert!((0.598..0.7).contains(&first), "first blink at {first}");
}

#[test]
fn reduce_motion_drops_pulse_and_tremor_and_cuts_gaze() {
    let mut eye = Eye::new(3, true);
    eye.cue(&cue_for(State::Unsure));
    let first = eye.tick(0.016);
    assert_eq!(first.gaze, [0.0, 0.0]);
    run(&mut eye, 3.0, MS);
    let frames = run(&mut eye, 10.0, MS);
    assert!(
        frames
            .iter()
            .all(|f| f.gaze == [0.0; 2] && f.brightness == 0.45)
    );
    eye.cue(&cue_for(State::Thinking));
    assert_eq!(eye.tick(MS).gaze, [-0.14, -0.06]);
}

#[test]
fn tremor_moves_gaze_only_when_asked() {
    let mut eye = Eye::new(3, false);
    eye.cue(&cue_for(State::Unsure));
    run(&mut eye, 3.0, MS);
    let xs: Vec<f64> = run(&mut eye, 2.0, MS).iter().map(|f| f.gaze[0]).collect();
    let spread =
        xs.iter().cloned().fold(f64::MIN, f64::max) - xs.iter().cloned().fold(f64::MAX, f64::min);
    assert!(spread > 0.0 && spread <= 0.006 + 1e-12, "{spread}");
}

#[test]
fn gaze_holds_exactly_when_nothing_changes() {
    let mut eye = Eye::new(2, false);
    eye.cue(&Cue::Thinking);
    run(&mut eye, 3.0, MS);
    let frames = run(&mut eye, 10.0, MS);
    assert!(frames.iter().all(|f| f.gaze == [-0.14, -0.06]));
    assert!(eye.tick(MS).churn_phase < 1.0);
}

#[test]
fn every_cue_maps_as_tabled() {
    use WaitingOn::*;
    let table = [
        (Cue::Idle, State::Resting),
        (Cue::Listening, State::Resting),
        (Cue::Unknown, State::Resting),
        (Cue::Thinking, State::Thinking),
        (Cue::Working { tools: 0 }, State::Working),
        (Cue::Waiting { on: Person }, State::NeedsYou),
        (Cue::Waiting { on: Model }, State::Thinking),
        (Cue::Waiting { on: Tool }, State::Working),
        (Cue::Waiting { on: Time }, State::Resting),
        (
            Cue::Waiting {
                on: WaitingOn::Unknown,
            },
            State::Resting,
        ),
        (Cue::Held { count: 2 }, State::NeedsYou),
        (Cue::Held { count: 0 }, State::Resting),
        (Cue::Error { code: "x".into() }, State::Unsure),
        (Cue::Quiet, State::QuietHours),
        (Cue::Passed, State::Confident),
    ];
    for (cue, want) in table {
        assert_eq!(state_for(&cue), want, "{cue:?}");
        let mut eye = Eye::new(1, false);
        eye.cue(&cue);
        assert_eq!(eye.state(), want, "{cue:?}");
    }
}

#[test]
fn a_passed_check_shows_confident_then_the_last_cues_state() {
    let mut eye = Eye::new(1, false);
    eye.cue(&Cue::Thinking);
    eye.cue(&Cue::Passed);
    assert_eq!(eye.state(), State::Confident);
    run(&mut eye, 0.85, MS);
    assert_eq!(eye.state(), State::Confident);
    run(&mut eye, 0.1, MS);
    assert_eq!(eye.state(), State::Thinking);
}

fn script(eye: &mut Eye) -> Vec<Frame> {
    let cues = [
        Cue::Thinking,
        Cue::Working { tools: 2 },
        Cue::Error { code: "e".into() },
        Cue::Idle,
    ];
    let mut out = Vec::new();
    for c in &cues {
        eye.cue(c);
        out.extend(run(eye, 15.0, 0.004));
    }
    out
}

#[test]
fn same_seed_same_frames_and_another_seed_other_blinks() {
    let a = script(&mut Eye::new(9, false));
    let b = script(&mut Eye::new(9, false));
    assert_eq!(a, b);
    let c = script(&mut Eye::new(10, false));
    assert_ne!(blink_starts(&a, 0.004), blink_starts(&c, 0.004));
}

fn targets(set: [bool; 4], changed_age: f64) -> GazeTargets {
    let at = |i: usize, x: f64| set[i].then_some([x, 0.0]);
    GazeTargets {
        pointer_on_lamp: at(0, 0.1),
        text_field: at(1, 0.2),
        held_item: at(2, 0.3),
        changed: set[3].then_some(([0.4, 0.0], changed_age)),
    }
}

#[test]
fn gaze_targets_follow_the_priority_order() {
    let mut eye = Eye::new(1, true);
    let mut want = |set: [bool; 4], age: f64, expect: [f64; 2]| {
        eye.set_targets(targets(set, age));
        assert_eq!(eye.tick(MS).gaze, expect);
    };
    want([true, true, true, true], 0.0, [0.1, 0.0]);
    want([false, true, true, true], 0.0, [0.2, 0.0]);
    want([false, false, true, true], 0.0, [0.3, 0.0]);
    want([false, false, false, true], 1.4, [0.4, 0.0]);
    want([false, false, false, true], 1.5, [0.0, 0.0]);
    want([false; 4], 0.0, [0.0, 0.0]);

    eye.set_targets(targets([false, false, false, true], 1.0));
    assert_eq!(eye.tick(0.2).gaze, [0.4, 0.0]);
    assert_eq!(eye.tick(0.4).gaze, [0.0, 0.0]);
}

#[test]
fn eye_settles() {
    let mut eye = Eye::new(1, false);
    eye.cue(&Cue::Thinking);
    assert!(!eye.is_settled());
    let settled = (0..20_000).any(|_| eye.tick(MS).blink == 1.0 && eye.is_settled());
    assert!(settled, "never settled");
}
