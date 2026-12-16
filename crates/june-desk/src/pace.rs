//! When the desk draws. It draws every display frame while anything moves,
//! and nothing while it is hidden or settled: settled is two minutes with
//! no event or input and the eye at rest, when the eye stills until the
//! next event or input. Two minutes is a platform default until UI studies.

use june_screen::{Eye, Frame};

/// Seconds without an event or input before the desk may settle.
pub const QUIET: f64 = 120.0;
/// The longest step the eye takes in one frame, in seconds, so a desk that
/// was hidden or still resumes where it stopped.
pub const MAX_STEP: f64 = 0.1;

/// The eye with no spring, blink, hunt or heartbeat in motion; its tremor
/// and churn may still stir, too little to keep drawing for.
pub fn at_rest(eye: &Eye, frame: &Frame) -> bool {
    eye.is_settled() && (frame.pulse - 1.0).abs() < 1e-3
}

/// When to draw next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Repaint {
    /// At the next display frame.
    Now,
    /// After this many seconds, when the next event falls due.
    After(f64),
    /// Not until an input or the window system asks.
    Never,
}

/// The pacing state: when the desk was last woken, and whether it is still.
#[derive(Clone, Copy, Debug)]
pub struct Pace {
    woken: f64,
    still: bool,
}

impl Pace {
    pub fn new(now: f64) -> Pace {
        Pace {
            woken: now,
            still: false,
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

    /// Decides after a drawn frame. `at_rest` is the eye with no spring,
    /// blink or beat in motion; `next_event` is when the feed has more.
    pub fn after_frame(&mut self, now: f64, at_rest: bool, next_event: Option<f64>) -> Repaint {
        if now - self.woken >= QUIET && at_rest {
            self.still = true;
        }
        if !self.still {
            return Repaint::Now;
        }
        match next_event {
            Some(at) => Repaint::After((at - now).max(0.0)),
            None => Repaint::Never,
        }
    }
}
