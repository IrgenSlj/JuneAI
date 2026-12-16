use june_protocol::Cue;

use crate::motion::{
    Blinker, HUNT_SECONDS, PULSE_PERIOD, Rng, Servo, Spring, hunt_offset, pulse_factor,
};
use crate::states::{Controls, State, state_for};

const CONFIDENT_SECONDS: f64 = 0.9;
const CHANGED_FRESH_SECONDS: f64 = 1.5;
const TREMOR_GAIN: f64 = 0.02;
const MIN_HUNT_FOCUS: f64 = 0.3;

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

/// What a renderer draws for one tick. `blink` is the shutter factor already
/// folded into `aperture`: 1 open, 0 shut. `churn_phase` is in turns, `[0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub gaze: [f64; 2],
    pub aperture: f64,
    pub focus: f64,
    pub brightness: f64,
    pub size: f64,
    pub kelvin: f64,
    pub churn_hz: f64,
    pub corona: f64,
    pub churn_phase: f64,
    pub blink: f64,
}

/// The eye. Feed it cues and gaze targets, call [`Eye::tick`] with the time
/// since the last tick, and draw the [`Frame`] it returns.
#[derive(Clone, Debug)]
pub struct Eye {
    rng: Rng,
    reduce_motion: bool,
    state: State,
    cue_state: State,
    confident_left: f64,
    aperture: Spring,
    focus: Spring,
    brightness: Spring,
    size: Spring,
    mired: Spring,
    churn: Spring,
    corona: Spring,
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
    /// An eye resting, with a seeded random source. With `reduce_motion` it
    /// has no pulse and no tremor and its gaze cuts instead of moving.
    pub fn new(seed: u64, reduce_motion: bool) -> Eye {
        let mut rng = Rng::new(seed);
        let c = State::Resting.controls();
        let blinker = Blinker::new(&mut rng, c.blink_every_s);
        let tremor_freq = [draw_freq(&mut rng), draw_freq(&mut rng)];
        Eye {
            rng,
            reduce_motion,
            state: State::Resting,
            cue_state: State::Resting,
            confident_left: 0.0,
            aperture: Spring::new(c.aperture, 0.25),
            focus: Spring::new(c.focus, 0.30),
            brightness: Spring::new(c.brightness, 0.40),
            size: Spring::new(c.size, 0.40),
            mired: Spring::new(1e6 / c.kelvin, 0.80),
            churn: Spring::new(c.churn_hz, 0.40),
            corona: Spring::new(c.corona, 0.40),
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

    /// Takes the loop's latest cue. Entering `Unsure` from another state
    /// starts the focus hunt; `Passed` shows `Confident` for 0.9 s, then
    /// the last cue's state.
    pub fn cue(&mut self, cue: &Cue) {
        if *cue == Cue::Passed {
            self.confident_left = CONFIDENT_SECONDS;
            self.enter(State::Confident);
            return;
        }
        let next = state_for(cue);
        let unchanged = next == self.cue_state;
        self.cue_state = next;
        if self.confident_left > 0.0 && unchanged {
            return;
        }
        self.confident_left = 0.0;
        self.enter(next);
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
            &self.focus,
            &self.brightness,
            &self.size,
            &self.mired,
            &self.churn,
            &self.corona,
        ]
        .iter()
        .all(|s| s.is_settled())
            && self.gaze.is_settled(self.gaze_target())
            && !self.blinker.in_progress()
            && self.hunt.is_none()
    }

    /// Moves the eye on by `dt` seconds and returns what to draw.
    pub fn tick(&mut self, dt: f64) -> Frame {
        if self.confident_left > 0.0 {
            self.confident_left -= dt;
            if self.confident_left <= 0.0 {
                self.confident_left = 0.0;
                self.enter(self.cue_state);
            }
        }
        self.targets_age += dt;
        for s in [
            &mut self.aperture,
            &mut self.focus,
            &mut self.brightness,
            &mut self.size,
            &mut self.mired,
            &mut self.churn,
            &mut self.corona,
        ] {
            s.step(dt);
        }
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

    fn enter(&mut self, next: State) {
        let hunt = next == State::Unsure && self.state != State::Unsure;
        self.state = next;
        let c = next.controls();
        self.aperture.set_target(c.aperture);
        self.focus.set_target(c.focus);
        self.brightness.set_target(c.brightness);
        self.size.set_target(c.size);
        self.mired.set_target(1e6 / c.kelvin);
        self.churn.set_target(c.churn_hz);
        self.corona.set_target(c.corona);
        self.blinker.set_mean(c.blink_every_s);
        if hunt {
            self.hunt = Some(0.0);
        }
    }

    fn controls(&self) -> Controls {
        self.state.controls()
    }

    fn gaze_target(&self) -> [f64; 2] {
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
        while self.cycle_t >= PULSE_PERIOD {
            self.cycle_t -= PULSE_PERIOD;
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
        let mut brightness = self.brightness.value();
        if !self.reduce_motion {
            let amp = self.active_tremor * TREMOR_GAIN;
            for (g, p) in gaze.iter_mut().zip(self.tremor_phase) {
                *g += amp * (std::f64::consts::TAU * p).sin();
            }
            brightness *= pulse_factor(self.active_depth, self.cycle_t);
        }
        let mut focus = self.focus.value();
        if let Some(t) = self.hunt {
            focus = (focus - hunt_offset(t)).max(MIN_HUNT_FOCUS);
        }
        let blink = self.blinker.factor();
        Frame {
            gaze,
            aperture: self.aperture.value() * blink,
            focus,
            brightness,
            size: self.size.value(),
            kelvin: 1e6 / self.mired.value(),
            churn_hz: self.churn.value(),
            corona: self.corona.value(),
            churn_phase: self.churn_phase,
            blink,
        }
    }
}

fn draw_freq(rng: &mut Rng) -> f64 {
    7.0 + 10.0 * rng.next_f64()
}
