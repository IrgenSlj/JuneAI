use june_protocol::{Cue, WaitingOn};

/// The controls that fully describe the eye at rest. Gaze is in lamp
/// units, `kelvin` is colour temperature, `churn_hz` is the speed of the
/// inner swirl and `blink_every_s` is the mean time between blinks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    pub gaze: [f64; 2],
    pub aperture: f64,
    pub focus: f64,
    pub brightness: f64,
    pub size: f64,
    pub kelvin: f64,
    pub churn_hz: f64,
    pub corona: f64,
    pub pulse_depth: f64,
    pub tremor: f64,
    pub blink_every_s: f64,
}

/// What the eye shows. Each comes from a cue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Resting,
    Thinking,
    Working,
    Unsure,
    Confident,
    NeedsYou,
    QuietHours,
}

impl State {
    /// The control values this state settles to.
    pub const fn controls(self) -> Controls {
        match self {
            State::Resting => Controls {
                gaze: [0.0, 0.0],
                aperture: 0.35,
                focus: 1.0,
                brightness: 0.4,
                size: 0.6,
                kelvin: 2400.0,
                churn_hz: 0.05,
                corona: 0.1,
                pulse_depth: 0.05,
                tremor: 0.0,
                blink_every_s: 9.0,
            },
            State::Thinking => Controls {
                gaze: [-0.14, -0.06],
                aperture: 0.45,
                focus: 1.0,
                brightness: 0.48,
                size: 0.6,
                kelvin: 2700.0,
                churn_hz: 0.16,
                corona: 0.14,
                pulse_depth: 0.05,
                tremor: 0.0,
                blink_every_s: 7.0,
            },
            State::Working => Controls {
                gaze: [0.0, 0.0],
                aperture: 0.55,
                focus: 1.0,
                brightness: 0.7,
                size: 0.62,
                kelvin: 5000.0,
                churn_hz: 0.25,
                corona: 0.2,
                pulse_depth: 0.04,
                tremor: 0.0,
                blink_every_s: 14.0,
            },
            State::Unsure => Controls {
                gaze: [0.0, 0.0],
                aperture: 0.24,
                focus: 0.82,
                brightness: 0.45,
                size: 0.58,
                kelvin: 3000.0,
                churn_hz: 0.1,
                corona: 0.1,
                pulse_depth: 0.05,
                tremor: 0.15,
                blink_every_s: 5.0,
            },
            State::Confident => Controls {
                gaze: [0.0, 0.0],
                aperture: 0.8,
                focus: 1.0,
                brightness: 0.62,
                size: 0.62,
                kelvin: 3600.0,
                churn_hz: 0.08,
                corona: 0.3,
                pulse_depth: 0.05,
                tremor: 0.0,
                blink_every_s: 12.0,
            },
            State::NeedsYou => Controls {
                gaze: [0.34, 0.0],
                aperture: 0.42,
                focus: 1.0,
                brightness: 0.55,
                size: 0.6,
                kelvin: 2300.0,
                churn_hz: 0.05,
                corona: 0.14,
                pulse_depth: 0.0,
                tremor: 0.0,
                blink_every_s: 10.0,
            },
            State::QuietHours => Controls {
                gaze: [0.0, 0.0],
                aperture: 0.1,
                focus: 0.9,
                brightness: 0.14,
                size: 0.55,
                kelvin: 1900.0,
                churn_hz: 0.02,
                corona: 0.05,
                pulse_depth: 0.0,
                tremor: 0.0,
                blink_every_s: 30.0,
            },
        }
    }
}

/// The state a cue puts the eye in. A person's turn or a held item calls for
/// the person; a waiting model or tool shows as thinking or working.
pub fn state_for(cue: &Cue) -> State {
    match cue {
        Cue::Idle | Cue::Listening | Cue::Unknown => State::Resting,
        Cue::Thinking => State::Thinking,
        Cue::Working { .. } => State::Working,
        Cue::Waiting { on } => match on {
            WaitingOn::Person => State::NeedsYou,
            WaitingOn::Model => State::Thinking,
            WaitingOn::Tool => State::Working,
            WaitingOn::Time | WaitingOn::Unknown => State::Resting,
        },
        Cue::Held { count } => {
            if *count > 0 {
                State::NeedsYou
            } else {
                State::Resting
            }
        }
        Cue::Error { .. } => State::Unsure,
        Cue::Quiet => State::QuietHours,
        Cue::Passed => State::Confident,
    }
}
