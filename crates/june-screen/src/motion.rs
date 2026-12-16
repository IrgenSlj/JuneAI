//! The motion pieces: a critically damped spring, the gaze servo, the
//! heartbeat pulse, blinks, the focus hunt and a seeded random source.

use std::f64::consts::PI;

/// The most the pulse may change brightness, as a fraction. A flash rule.
pub const MAX_PULSE_DEPTH: f64 = 0.08;
/// The shortest time between two blink starts, in seconds.
pub const MIN_BLINK_GAP: f64 = 1.2;
/// How long the focus hunt lasts, in seconds.
pub const HUNT_SECONDS: f64 = 0.6;

const BEAT_SECONDS: f64 = 0.16;
const SECOND_BEAT_AT: f64 = 0.28;
const SECOND_BEAT_HEIGHT: f64 = 0.55;
const BLINK_CLOSE: f64 = 0.06;
const BLINK_SHUT: f64 = 0.02;
const BLINK_OPEN: f64 = 0.08;
const BLINK_TOTAL: f64 = BLINK_CLOSE + BLINK_SHUT + BLINK_OPEN;
const GAZE_ZETA: f64 = 0.627;
const GAZE_OMEGA: f64 = 33.2;
/// A servo step at least this long, in seconds, lands on its target.
const LONG_STEP: f64 = 1.0;
const SWEEP_SECONDS: f64 = 0.3;
const SWEEP_DEPTHS: [f64; 2] = [0.40, 0.22];

/// A critically damped spring. Its update is exact for any step, so the
/// target may change in the middle of a move.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pos: f64,
    vel: f64,
    target: f64,
    omega: f64,
}

impl Spring {
    /// A spring at rest on `value` that reaches 98% of a step in `settle` seconds.
    pub fn new(value: f64, settle: f64) -> Spring {
        Spring {
            pos: value,
            vel: 0.0,
            target: value,
            omega: 5.834 / settle,
        }
    }

    /// Changes how long a step takes, keeping the value and its speed.
    pub fn set_settle(&mut self, settle: f64) {
        self.omega = 5.834 / settle;
    }

    /// Aims the spring at a new value, keeping its speed.
    pub fn set_target(&mut self, target: f64) {
        self.target = target;
    }

    /// Moves the spring on by `dt` seconds.
    pub fn step(&mut self, dt: f64) {
        let d = self.pos - self.target;
        let c = self.vel + self.omega * d;
        let e = (-self.omega * dt).exp();
        self.pos = self.target + (d + c * dt) * e;
        self.vel = (self.vel - c * self.omega * dt) * e;
        let scale = self.target.abs().max(1.0) * 1e-9;
        if (self.pos - self.target).abs() <= scale && self.vel.abs() <= scale {
            self.pos = self.target;
            self.vel = 0.0;
        }
    }

    /// The current value.
    pub fn value(&self) -> f64 {
        self.pos
    }

    /// True when the value is within 1e-3 (relative to the target) and at rest.
    pub fn is_settled(&self) -> bool {
        let tol = self.target.abs().max(1.0) * 1e-3;
        (self.pos - self.target).abs() <= tol && self.vel.abs() <= tol
    }
}

/// Three springs that move together, as a colour's channels or the eye's
/// box. Under reduce motion a new target is reached at once.
#[derive(Clone, Copy, Debug)]
pub struct Spring3 {
    channels: [Spring; 3],
    settle: f64,
    cut: bool,
}

impl Spring3 {
    /// At rest on `value`, covering 98% of a change in `settle` seconds.
    pub fn new(value: [f64; 3], settle: f64, reduce_motion: bool) -> Spring3 {
        Spring3 {
            channels: value.map(|v| Spring::new(v, settle)),
            settle,
            cut: reduce_motion,
        }
    }

    /// Aims at a new value, keeping the current motion; under reduce motion
    /// the value is there at once.
    pub fn set_target(&mut self, target: [f64; 3]) {
        if self.cut {
            *self = Spring3::new(target, self.settle, true);
            return;
        }
        for (channel, t) in self.channels.iter_mut().zip(target) {
            channel.set_target(t);
        }
    }

    /// Moves on by `dt` seconds.
    pub fn step(&mut self, dt: f64) {
        for channel in &mut self.channels {
            channel.step(dt);
        }
    }

    pub fn value(&self) -> [f64; 3] {
        self.channels.map(|c| c.value())
    }

    /// True once every channel is at rest on its target.
    pub fn is_settled(&self) -> bool {
        self.channels.iter().all(Spring::is_settled)
    }
}

/// A second-order servo for the gaze: it overshoots by 8% and is inside 2%
/// of a step from 0.18 s on.
#[derive(Clone, Copy, Debug, Default)]
pub struct Servo {
    pos: [f64; 2],
    vel: [f64; 2],
}

impl Servo {
    /// A servo at rest on `pos`.
    pub fn new(pos: [f64; 2]) -> Servo {
        Servo { pos, vel: [0.0; 2] }
    }

    /// The current position.
    pub fn pos(&self) -> [f64; 2] {
        self.pos
    }

    /// Puts the servo on `target` at once.
    pub fn cut_to(&mut self, target: [f64; 2]) {
        self.pos = target;
        self.vel = [0.0; 2];
    }

    /// True when the servo is within 1e-3 of the target and at rest.
    pub fn is_settled(&self, target: [f64; 2]) -> bool {
        (0..2).all(|i| (self.pos[i] - target[i]).abs() <= 1e-3 && self.vel[i].abs() <= 1e-3)
    }

    /// Moves the servo on by `dt` seconds in sub-steps of at most 1 ms. A
    /// step of a second or more lands on the target: by then the motion is
    /// down to e^-20.8 of a step, and a long wait costs no sub-steps.
    pub fn step(&mut self, target: [f64; 2], dt: f64) {
        if dt >= LONG_STEP {
            return self.cut_to(target);
        }
        let n = (dt / 1e-3).ceil().max(1.0);
        let h = dt / n;
        for _ in 0..n as u32 {
            for (i, &t) in target.iter().enumerate() {
                (self.pos[i], self.vel[i]) = rk4(self.pos[i], self.vel[i], t, h);
            }
        }
        for (i, &t) in target.iter().enumerate() {
            if (self.pos[i] - t).abs() < 1e-7 && self.vel[i].abs() < 1e-6 {
                self.pos[i] = t;
                self.vel[i] = 0.0;
            }
        }
    }
}

fn accel(x: f64, v: f64, target: f64) -> f64 {
    GAZE_OMEGA * GAZE_OMEGA * (target - x) - 2.0 * GAZE_ZETA * GAZE_OMEGA * v
}

fn rk4(x: f64, v: f64, target: f64, h: f64) -> (f64, f64) {
    let (k1x, k1v) = (v, accel(x, v, target));
    let (k2x, k2v) = (
        v + 0.5 * h * k1v,
        accel(x + 0.5 * h * k1x, v + 0.5 * h * k1v, target),
    );
    let (k3x, k3v) = (
        v + 0.5 * h * k2v,
        accel(x + 0.5 * h * k2x, v + 0.5 * h * k2v, target),
    );
    let (k4x, k4v) = (v + h * k3v, accel(x + h * k3x, v + h * k3v, target));
    (
        x + h / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        v + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )
}

fn raised_cosine(t: f64) -> f64 {
    if (0.0..BEAT_SECONDS).contains(&t) {
        0.5 * (1.0 - (2.0 * PI * t / BEAT_SECONDS).cos())
    } else {
        0.0
    }
}

/// The heartbeat's shape at `t` seconds into a cycle: two raised-cosine
/// beats, the second 55% as high as the first. It runs from 0 to 1.
pub fn beat(t: f64) -> f64 {
    raised_cosine(t).max(SECOND_BEAT_HEIGHT * raised_cosine(t - SECOND_BEAT_AT))
}

/// The brightness factor at `t` seconds into a cycle. The depth is clamped
/// to `0..=MAX_PULSE_DEPTH`.
pub fn pulse_factor(depth: f64, t: f64) -> f64 {
    1.0 + depth.clamp(0.0, MAX_PULSE_DEPTH) * beat(t)
}

/// The aperture factor `t` seconds after a blink starts: 1 open, 0 shut.
pub fn blink_factor(t: f64) -> f64 {
    if t < BLINK_CLOSE {
        0.5 * (1.0 + (PI * t / BLINK_CLOSE).cos())
    } else if t < BLINK_CLOSE + BLINK_SHUT {
        0.0
    } else if t < BLINK_TOTAL {
        0.5 * (1.0 - (PI * (t - BLINK_CLOSE - BLINK_SHUT) / BLINK_OPEN).cos())
    } else {
        1.0
    }
}

/// How far the focus drops `t` seconds into a hunt: two sweeps of 0.3 s,
/// the first 0.40 deep and the second 0.22.
pub fn hunt_offset(t: f64) -> f64 {
    if !(0.0..HUNT_SECONDS).contains(&t) {
        return 0.0;
    }
    let sweep = (t / SWEEP_SECONDS) as usize;
    let u = (t - sweep as f64 * SWEEP_SECONDS) / SWEEP_SECONDS;
    SWEEP_DEPTHS[sweep.min(1)] * (PI * u).sin()
}

/// A SplitMix64 generator. The same seed gives the same numbers.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator from a seed.
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The next number in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn exponential(&mut self, scale: f64) -> f64 {
        -(1.0 - self.next_f64()).ln() * scale
    }
}

/// Draws a time to the next blink: gamma with shape 4 and the given mean,
/// never under [`MIN_BLINK_GAP`]. A mean of 0 never blinks.
pub fn blink_interval(rng: &mut Rng, mean: f64) -> f64 {
    if mean <= 0.0 {
        return f64::INFINITY;
    }
    let scale = mean / 4.0;
    let sum: f64 = (0..4).map(|_| rng.exponential(scale)).sum();
    sum.max(MIN_BLINK_GAP)
}

/// Decides when the eye blinks and how far shut it is.
#[derive(Clone, Debug)]
pub struct Blinker {
    elapsed: f64,
    interval: f64,
    mean: f64,
    phase: Option<f64>,
}

impl Blinker {
    /// A blinker with its first interval drawn for `mean` seconds.
    pub fn new(rng: &mut Rng, mean: f64) -> Blinker {
        Blinker {
            elapsed: 0.0,
            interval: blink_interval(rng, mean),
            mean,
            phase: None,
        }
    }

    /// Changes the mean at once by scaling the wait still to come. A mean
    /// of 0 stops blinks; leaving it, the next blink comes one mean later.
    pub fn set_mean(&mut self, mean: f64) {
        if mean == self.mean {
            return;
        }
        self.interval = if mean <= 0.0 {
            f64::INFINITY
        } else if self.mean <= 0.0 {
            self.elapsed = 0.0;
            mean
        } else {
            (self.interval * mean / self.mean).max(MIN_BLINK_GAP)
        };
        self.mean = mean;
    }

    /// Moves on by `dt`. A blink that is due waits while `hunting`.
    pub fn advance(&mut self, dt: f64, hunting: bool, rng: &mut Rng) {
        self.elapsed += dt;
        if let Some(t) = self.phase {
            self.phase = (t + dt < BLINK_TOTAL).then_some(t + dt);
        }
        if self.phase.is_none() && !hunting && self.elapsed >= self.interval {
            self.phase = Some(0.0);
            self.elapsed = 0.0;
            self.interval = blink_interval(rng, self.mean);
        }
    }

    /// True while a blink is under way.
    pub fn in_progress(&self) -> bool {
        self.phase.is_some()
    }

    /// The aperture factor now: 1 open, 0 shut.
    pub fn factor(&self) -> f64 {
        self.phase.map_or(1.0, blink_factor)
    }
}
