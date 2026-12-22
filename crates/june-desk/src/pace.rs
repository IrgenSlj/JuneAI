//! When the desk draws. It draws every display frame (250 a second at most)
//! while anything moves but the eye's breathing, at [`BREATHING_HZ`] while only that moves, and
//! nothing while it is hidden or settled: settled is two minutes with no
//! event or input and the eye between heartbeats, when the eye stills until
//! the next event or input. Two minutes is a platform default until UI
//! studies.

use june_screen::{Eye, Frame};

/// Seconds without an event or input before the desk may settle.
pub const QUIET: f64 = 120.0;
/// The longest step the eye takes in one frame, in seconds, so a desk that
/// was hidden or still resumes where it stopped.
pub const MAX_STEP: f64 = 0.1;

/// Frames a second while only the eye breathes, a factor of 60 and 120 Hz
/// displays.
pub const BREATHING_HZ: f64 = 30.0;

/// The least time between two frames while something moves, in seconds. The
/// display holds a frame back for longer than this, except behind a locked
/// screen, where nothing does.
const FLOOR: f64 = 1.0 / 250.0;

/// What moves on the desk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    /// A spring, blink, hunt or glide.
    Moving,
    /// Only the eye's tremor, churn and heartbeat.
    Breathing,
    /// Breathing, between heartbeats: the tremor and churn stir too little
    /// to keep drawing for once the desk is quiet.
    Resting,
}

/// What moves in the eye.
pub fn motion(eye: &Eye, frame: &Frame) -> Motion {
    if !eye.is_settled() {
        Motion::Moving
    } else if (frame.pulse - 1.0).abs() < 1e-3 {
        Motion::Resting
    } else {
        Motion::Breathing
    }
}

/// When to draw next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Repaint {
    /// At the next display frame.
    Now,
    /// After this many seconds: the next breath or the next event.
    After(f64),
    /// Not until an input or the window system asks.
    Never,
}

/// The pacing state: when the desk was last woken, and whether it is still.
#[derive(Clone, Copy, Debug)]
pub struct Pace {
    woken: f64,
    still: bool,
    /// The earliest time the last moving frame was due.
    moved: f64,
}

impl Pace {
    pub fn new(now: f64) -> Pace {
        Pace {
            woken: now,
            still: false,
            moved: f64::NEG_INFINITY,
        }
    }

    /// An event or an input arrived at `now`: the eye moves again.
    pub fn wake(&mut self, now: f64) {
        self.woken = now;
        self.still = false;
    }

    /// True while the eye is stilled: the desk does not tick it.
    pub fn is_still(&self) -> bool {
        self.still
    }

    /// Decides after a drawn frame; `next_event` is when the feed has more.
    pub fn after_frame(&mut self, now: f64, motion: Motion, next_event: Option<f64>) -> Repaint {
        if now - self.woken >= QUIET && motion == Motion::Resting {
            self.still = true;
        }
        let due = next_event.map(|at| (at - now).max(0.0));
        if self.still {
            return due.map_or(Repaint::Never, Repaint::After);
        }
        match motion {
            Motion::Moving => {
                self.moved = (self.moved + FLOOR).max(now);
                let wait = self.moved - now;
                if wait > 0.0 {
                    Repaint::After(due.map_or(wait, |s| s.min(wait)))
                } else {
                    Repaint::Now
                }
            }
            Motion::Breathing | Motion::Resting => {
                let breath = next_breath(now);
                Repaint::After(due.map_or(breath, |s| s.min(breath)))
            }
        }
    }
}

/// Seconds from `now` to the next breath: the first point of a fixed
/// [`BREATHING_HZ`] grid at least half a period away. eframe counts the
/// delay from the repaint request, made after the frame's work, so a delay
/// of one period would slow the breathing by that work; aiming at the grid
/// keeps the rate.
fn next_breath(now: f64) -> f64 {
    let point = (now * BREATHING_HZ).floor() + 1.0;
    let mut at = point / BREATHING_HZ;
    if at - now < 0.5 / BREATHING_HZ {
        at = (point + 1.0) / BREATHING_HZ;
    }
    at - now
}
