use june_protocol::Cue;

use crate::iris::{Hues, Iris, IrisSpring, Setting};
use crate::motion::{Blinker, HUNT_SECONDS, Rng, Servo, Spring, hunt_offset, pulse_factor};
use crate::states::{Controls, Placement, State, state_for};

const CONFIDENT_SECONDS: f64 = 0.9;
const CHANGED_FRESH_SECONDS: f64 = 1.5;
const TREMOR_GAIN: f64 = 0.02;
const MIN_HUNT_FOCUS: f64 = 0.3;
/// Each running tool past the first adds this much churn and brightness,
/// up to four tools.
const TOOL_CHURN_HZ: f64 = 0.04;
const TOOL_BRIGHTNESS: f64 = 0.03;
const MAX_TOOLS: u16 = 4;
/// Settle times in seconds for the channels a transition may override.
const CLOSE_SETTLE: f64 = 0.40;
const BRIGHTNESS_SETTLE: f64 = 0.40;

/// What the eye may look at, besides its state's own gaze. The first one
/// that is set wins, in the order of the fields; `changed` counts only while
/// the change is under 1.5 s old.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GazeTargets {
    pub pointer_on_lamp: Option<[f64; 2]>,
    pub text_field: Option<[f64; 2]>,
    pub held_item: Option<[f64; 2]>,
    /// Where something changed, and how many seconds ago.
    pub changed: Option<([f64; 2], f64)>,
}

/// What the desk knows that the loop does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Desk {
    /// The person is typing to June.
    Typing,
    /// The person closed June's eye: it does not read the screen or listen.
    Privacy,
    /// The machine sleeps, or the person put June to sleep.
    Sleep,
    /// June lacks something without which it cannot answer.
    Stopped,
}

/// What a renderer draws for one tick. `blink` is the shutter factor already
/// folded into `aperture`: 1 open, 0 shut. The opening the blades leave is
/// `aperture × (1 − close)`. `churn_phase` is in turns, `[0, 1)`. `pulse` is
/// the heartbeat, 1 at rest, already folded into `brightness`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub gaze: [f64; 2],
    pub aperture: f64,
    pub close: f64,
    pub focus: f64,
    pub brightness: f64,
    pub core_size: f64,
    pub size: f64,
    pub kelvin: f64,
    pub churn_hz: f64,
    pub corona: f64,
    pub reflection: f64,
    pub churn_phase: f64,
    pub blink: f64,
    pub pulse: f64,
    pub iris: Iris,
    pub placement: Placement,
}

/// The eye. Feed it cues, desk inputs and gaze targets, call [`Eye::tick`]
/// with the time since the last tick, and draw the [`Frame`] it returns.
#[derive(Clone, Debug)]
pub struct Eye {
    rng: Rng,
    reduce_motion: bool,
    state: State,
    cue_state: State,
    tools: u16,
    typing: bool,
    privacy: bool,
    sleep: bool,
    stopped: bool,
    confident_left: f64,
    setting: Setting,
    hues: Hues,
    iris: IrisSpring,
    aperture: Spring,
    close: Spring,
    focus: Spring,
    brightness: Spring,
    core_size: Spring,
    size: Spring,
    mired: Spring,
    churn: Spring,
    corona: Spring,
    reflection: Spring,
    bpm: Spring,
    gaze: Servo,
    targets: GazeTargets,
    targets_age: f64,
    cycle_t: f64,
    active_depth: f64,
    active_tremor: f64,
    tremor_freq: [f64; 2],
    tremor_phase: [f64; 2],
    hunt: Option<f64>,
    blinker: Blinker,
    churn_phase: f64,
}

impl Eye {
    /// An idle eye, with a seeded random source. With `reduce_motion` it
    /// has no pulse and no tremor and its gaze cuts instead of moving.
    pub fn new(seed: u64, reduce_motion: bool) -> Eye {
        let mut rng = Rng::new(seed);
        let c = State::Idle.controls();
        let blinker = Blinker::new(&mut rng, c.blink_every_s);
        let tremor_freq = [draw_freq(&mut rng), draw_freq(&mut rng)];
        Eye {
            rng,
            reduce_motion,
            state: State::Idle,
            cue_state: State::Idle,
            tools: 0,
            typing: false,
            privacy: false,
            sleep: false,
            stopped: false,
            confident_left: 0.0,
            setting: Setting::Ceramic,
            hues: Hues::Warm,
            iris: IrisSpring::new(
                Iris::of(Setting::Ceramic, Hues::Warm, State::Idle),
                reduce_motion,
            ),
            aperture: Spring::new(c.aperture, 0.25),
            close: Spring::new(c.close, CLOSE_SETTLE),
            focus: Spring::new(c.focus, 0.30),
            brightness: Spring::new(c.brightness, BRIGHTNESS_SETTLE),
            core_size: Spring::new(c.core_size, 0.40),
            size: Spring::new(c.size, 0.45),
            mired: Spring::new(1e6 / c.kelvin, 0.80),
            churn: Spring::new(c.churn_hz, 0.40),
            corona: Spring::new(c.corona, 0.40),
            reflection: Spring::new(c.reflection, 0.40),
            bpm: Spring::new(c.pulse_bpm, 0.80),
            gaze: Servo::new(c.gaze),
            targets: GazeTargets::default(),
            targets_age: 0.0,
            cycle_t: 0.0,
            active_depth: c.pulse_depth,
            active_tremor: c.tremor,
            tremor_freq,
            tremor_phase: [0.0; 2],
            hunt: None,
            blinker,
            churn_phase: 0.0,
        }
    }

    /// The state the eye is in now.
    pub fn state(&self) -> State {
        self.state
    }

    /// Takes the loop's latest cue from a live stream. `Passed` shows
    /// `Confident` for 0.9 s, ended early by a wait on the person or an
    /// error; entering `Error` from another state starts the focus hunt.
    pub fn cue(&mut self, cue: &Cue) {
        if *cue == Cue::Passed {
            self.confident_left = CONFIDENT_SECONDS;
        } else {
            self.cue_state = state_for(cue);
            self.tools = match cue {
                Cue::Working { tools } => *tools,
                _ => 0,
            };
            if matches!(self.cue_state, State::Waiting | State::Error) {
                self.confident_left = 0.0;
            }
        }
        self.show();
    }

    /// Takes a cue from a catch-up replay. A passed check is already past,
    /// so it shows nothing.
    pub fn replay(&mut self, cue: &Cue) {
        if *cue != Cue::Passed {
            self.cue(cue);
        }
    }

    /// Sets one of the desk's own inputs. Sleep wins over privacy, privacy
    /// over typing, typing over stopped, and stopped over confident and the
    /// loop's state. Once June is stopped no more, the error of the task it
    /// failed is past too.
    pub fn desk(&mut self, input: Desk, on: bool) {
        match input {
            Desk::Typing => self.typing = on,
            Desk::Privacy => self.privacy = on,
            Desk::Sleep => self.sleep = on,
            Desk::Stopped => {
                if self.stopped && !on && self.cue_state == State::Error {
                    self.cue_state = State::Idle;
                }
                self.stopped = on;
            }
        }
        self.show();
    }

    /// Sets what the eye sits on and the hues its iris takes, which pick
    /// its iris colours; they ease there. A new eye sits in ceramic, warm.
    pub fn set_look(&mut self, setting: Setting, hues: Hues) {
        self.setting = setting;
        self.hues = hues;
        self.iris.set_target(self.iris_now());
    }

    /// Has the eye move, or hold still but for its blink and its light.
    pub fn set_reduce_motion(&mut self, on: bool) {
        self.reduce_motion = on;
        self.iris = IrisSpring::new(self.iris_now(), on);
    }

    /// The eye with `setting` and `hues` from its first frame.
    pub fn with_look(mut self, setting: Setting, hues: Hues) -> Eye {
        self.start_look(setting, hues);
        self
    }

    /// The same as [`Eye::set_look`], without easing.
    pub fn start_look(&mut self, setting: Setting, hues: Hues) {
        self.set_look(setting, hues);
        self.iris = IrisSpring::new(self.iris_now(), self.reduce_motion);
    }

    fn iris_now(&self) -> Iris {
        Iris::of(self.setting, self.hues, self.state)
    }

    /// Sets what the gaze may follow.
    pub fn set_targets(&mut self, targets: GazeTargets) {
        self.targets = targets;
        self.targets_age = 0.0;
    }

    /// True when every spring is within 1e-3 of its target and no blink or
    /// hunt is in progress.
    pub fn is_settled(&self) -> bool {
        [
            &self.aperture,
            &self.close,
            &self.focus,
            &self.brightness,
            &self.core_size,
            &self.size,
            &self.mired,
            &self.churn,
            &self.corona,
            &self.reflection,
            &self.bpm,
        ]
        .iter()
        .all(|s| s.is_settled())
            && self.gaze.is_settled(self.gaze_target())
            && self.iris.is_settled()
            && !self.blinker.in_progress()
            && self.hunt.is_none()
    }

    /// Moves the eye on by `dt` seconds and returns what to draw.
    pub fn tick(&mut self, dt: f64) -> Frame {
        if self.confident_left > 0.0 {
            self.confident_left -= dt;
            if self.confident_left <= 0.0 {
                self.confident_left = 0.0;
                self.show();
            }
        }
        self.targets_age += dt;
        for s in [
            &mut self.aperture,
            &mut self.close,
            &mut self.focus,
            &mut self.brightness,
            &mut self.core_size,
            &mut self.size,
            &mut self.mired,
            &mut self.churn,
            &mut self.corona,
            &mut self.reflection,
            &mut self.bpm,
        ] {
            s.step(dt);
        }
        self.iris.step(dt);
        let target = self.gaze_target();
        if self.reduce_motion {
            self.gaze.cut_to(target);
        } else {
            self.gaze.step(target, dt);
        }
        self.advance_pulse(dt);
        if let Some(t) = self.hunt {
            self.hunt = (t + dt < HUNT_SECONDS).then_some(t + dt);
        }
        self.blinker.advance(dt, self.hunt.is_some(), &mut self.rng);
        self.churn_phase = (self.churn_phase + self.churn.value() * dt).rem_euclid(1.0);
        self.frame()
    }

    /// Enters the state the inputs call for now. A desk input hides a
    /// confident moment, and a hidden moment is lost.
    fn show(&mut self) {
        if self.sleep || self.privacy || self.typing || self.stopped {
            self.confident_left = 0.0;
        }
        let next = if self.sleep {
            State::Sleep
        } else if self.privacy {
            State::Privacy
        } else if self.typing {
            State::Listening
        } else if self.stopped {
            State::Error
        } else if self.confident_left > 0.0 {
            State::Confident
        } else {
            self.cue_state
        };
        self.enter(next);
    }

    fn enter(&mut self, next: State) {
        let prev = self.state;
        let hunt = next == State::Error && prev != State::Error;
        self.state = next;
        let c = self.controls();
        let (close, brightness) = settles(prev, next);
        self.close.set_settle(close);
        self.brightness.set_settle(brightness);
        self.aperture.set_target(c.aperture);
        self.close.set_target(c.close);
        self.focus.set_target(c.focus);
        self.brightness.set_target(c.brightness);
        self.core_size.set_target(c.core_size);
        self.size.set_target(c.size);
        self.mired.set_target(1e6 / c.kelvin);
        self.churn.set_target(c.churn_hz);
        self.corona.set_target(c.corona);
        self.reflection.set_target(c.reflection);
        self.bpm.set_target(c.pulse_bpm);
        self.iris
            .set_target(Iris::of(self.setting, self.hues, next));
        self.blinker.set_mean(c.blink_every_s);
        if hunt {
            self.hunt = Some(0.0);
        }
    }

    /// The state's controls, with the extra churn and brightness of each
    /// running tool past the first.
    fn controls(&self) -> Controls {
        let mut c = self.state.controls();
        if self.state == State::Working {
            let extra = f64::from(self.tools.clamp(1, MAX_TOOLS) - 1);
            c.churn_hz += TOOL_CHURN_HZ * extra;
            c.brightness += TOOL_BRIGHTNESS * extra;
        }
        c
    }

    /// A closed eye reads nothing, so it keeps its own gaze.
    fn gaze_target(&self) -> [f64; 2] {
        if matches!(self.state, State::Privacy | State::Sleep) {
            return self.controls().gaze;
        }
        let t = &self.targets;
        if let Some(p) = t.pointer_on_lamp.or(t.text_field).or(t.held_item) {
            return p;
        }
        if let Some((p, age)) = t.changed
            && age + self.targets_age < CHANGED_FRESH_SECONDS
        {
            return p;
        }
        self.controls().gaze
    }

    fn advance_pulse(&mut self, dt: f64) {
        self.cycle_t += dt;
        let period = 60.0 / self.bpm.value();
        while self.cycle_t >= period {
            self.cycle_t -= period;
            let c = self.controls();
            self.active_depth = c.pulse_depth;
            self.active_tremor = c.tremor;
            self.tremor_freq = [draw_freq(&mut self.rng), draw_freq(&mut self.rng)];
        }
        for i in 0..2 {
            self.tremor_phase[i] =
                (self.tremor_phase[i] + self.tremor_freq[i] * dt).rem_euclid(1.0);
        }
    }

    fn frame(&self) -> Frame {
        let mut gaze = self.gaze.pos();
        let mut pulse = 1.0;
        if !self.reduce_motion {
            let amp = self.active_tremor * TREMOR_GAIN;
            for (g, p) in gaze.iter_mut().zip(self.tremor_phase) {
                *g += amp * (std::f64::consts::TAU * p).sin();
            }
            pulse = pulse_factor(self.active_depth, self.cycle_t);
        }
        let mut focus = self.focus.value();
        if let Some(t) = self.hunt {
            focus = (focus - hunt_offset(t)).max(MIN_HUNT_FOCUS);
        }
        let blink = self.blinker.factor();
        Frame {
            gaze,
            aperture: self.aperture.value() * blink,
            close: self.close.value(),
            focus,
            brightness: self.brightness.value() * pulse,
            core_size: self.core_size.value(),
            size: self.size.value(),
            kelvin: 1e6 / self.mired.value(),
            churn_hz: self.churn.value(),
            corona: self.corona.value(),
            reflection: self.reflection.value(),
            churn_phase: self.churn_phase,
            blink,
            pulse,
            iris: self.iris.value(),
            placement: self.state.controls().placement,
        }
    }
}

/// The settle times of close and brightness for a move from `prev` to
/// `next`, from the design file's transition overrides. The state being
/// entered decides before the one being left.
fn settles(prev: State, next: State) -> (f64, f64) {
    match (prev, next) {
        (_, State::Privacy) => (0.25, BRIGHTNESS_SETTLE),
        (_, State::Sleep) => (1.6, 1.6),
        (_, State::Quiet) => (1.2, 1.2),
        (State::Sleep, _) => (0.9, 0.9),
        _ => (CLOSE_SETTLE, BRIGHTNESS_SETTLE),
    }
}

fn draw_freq(rng: &mut Rng) -> f64 {
    7.0 + 10.0 * rng.next_f64()
}
