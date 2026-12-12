//! Lab 011: can our own renderer on winit + softbuffer carry the desk?
//! Events only: the loop sleeps in `Wait`, and the caret blink is the one
//! timer, armed only while the window is focused and recently used.

#![forbid(unsafe_code)]

mod desk;
mod font;
mod gfx;
mod input;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use softbuffer::{Context, Surface};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, Ime, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const BLINK: Duration = Duration::from_millis(530);
// After this long without input the caret stops and the app is pure `Wait`.
const IDLE: Duration = Duration::from_secs(10);

struct Gpuless {
    window: Arc<Window>,
    surface: Surface<Arc<Window>, Arc<Window>>,
    _context: Context<Arc<Window>>,
}

struct App {
    started: Instant,
    font: font::Font,
    state: desk::DeskState,
    gui: Option<Gpuless>,
    last_input: Instant,
    next_blink: Instant,
    ime_seen: bool,
    first_frame_reported: bool,
}

impl App {
    fn touch(&mut self) {
        let now = Instant::now();
        self.last_input = now;
        self.next_blink = now + BLINK;
        self.state.caret_on = true;
        self.redraw();
    }

    fn redraw(&self) {
        if let Some(g) = &self.gui {
            g.window.request_redraw();
        }
    }

    fn blinking(&self) -> bool {
        self.state.focused && self.last_input.elapsed() < IDLE
    }

    fn paint(&mut self) {
        let Some(g) = &mut self.gui else { return };
        let PhysicalSize { width, height } = g.window.inner_size();
        let (Some(nw), Some(nh)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return;
        };
        if g.surface.resize(nw, nh).is_err() {
            return;
        }
        let Ok(mut buf) = g.surface.buffer_mut() else {
            return;
        };
        // Whole device pixels per art pixel: 2 on Retina, 1 elsewhere.
        let scale = g.window.scale_factor().round().max(1.0) as usize;
        let caret = {
            let mut canvas = gfx::Canvas::new(&mut buf, width as usize, height as usize, scale);
            desk::draw(&mut canvas, &self.font, &self.state)
        };
        let s = scale as i32;
        g.window.set_ime_cursor_area(
            PhysicalPosition::new(caret.x * s, caret.y * s),
            PhysicalSize::new(2 * s, font::CELL_H * s),
        );
        g.window.pre_present_notify();
        if buf.present().is_err() {
            return;
        }
        if !self.first_frame_reported {
            self.first_frame_reported = true;
            eprintln!(
                "first-frame-ms {:.1}",
                self.started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gui.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("June desk (lab 011)")
            .with_inner_size(LogicalSize::new(960.0, 640.0))
            .with_min_inner_size(LogicalSize::new(640.0, 420.0));
        let window = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("window: {e}");
                el.exit();
                return;
            }
        };
        // Needed for dead keys and input methods to arrive as `Ime` events.
        window.set_ime_allowed(true);
        let made = Context::new(window.clone())
            .and_then(|ctx| Surface::new(&ctx, window.clone()).map(|s| (ctx, s)));
        match made {
            Ok((ctx, surface)) => {
                self.state.focused = window.has_focus();
                window.request_redraw();
                self.gui = Some(Gpuless {
                    window,
                    surface,
                    _context: ctx,
                });
            }
            Err(e) => {
                eprintln!("surface: {e}");
                el.exit();
            }
        }
    }

    fn new_events(&mut self, _: &ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. }) && self.blinking() {
            self.state.caret_on = !self.state.caret_on;
            self.next_blink = Instant::now() + BLINK;
            self.redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => self.redraw(),
            WindowEvent::Focused(f) => {
                self.state.focused = f;
                self.state.caret_on = true;
                if f {
                    self.last_input = Instant::now();
                    self.next_blink = self.last_input + BLINK;
                }
                self.redraw();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match &event.logical_key {
                    Key::Named(NamedKey::Backspace) => self.state.input.backspace(),
                    Key::Named(NamedKey::Enter) => {
                        self.state.input.enter();
                    }
                    // When an input method is live it delivers text as
                    // `Ime::Commit`; taking it here too would type twice.
                    _ if !self.ime_seen => {
                        if let Some(t) = &event.text {
                            self.state.input.insert(t);
                        }
                    }
                    _ => {}
                }
                self.touch();
            }
            WindowEvent::Ime(ime) => {
                match ime {
                    Ime::Enabled => self.ime_seen = true,
                    Ime::Preedit(t, _) => self.state.input.set_preedit(&t),
                    Ime::Commit(t) => self.state.input.insert(&t),
                    Ime::Disabled => self.state.input.set_preedit(""),
                }
                self.touch();
            }
            WindowEvent::RedrawRequested => self.paint(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if self.blinking() {
            let until = (self.last_input + IDLE).min(self.next_blink);
            el.set_control_flow(ControlFlow::WaitUntil(until));
        } else {
            el.set_control_flow(ControlFlow::Wait);
            // Park the caret solid so a stopped blink never leaves it hidden.
            if self.state.focused && !self.state.caret_on {
                self.state.caret_on = true;
                self.redraw();
            }
        }
    }
}

fn main() {
    let started = Instant::now();
    let el = match EventLoop::new() {
        Ok(el) => el,
        Err(e) => {
            eprintln!("event loop: {e}");
            return;
        }
    };
    el.set_control_flow(ControlFlow::Wait);
    let mut app = App {
        started,
        font: font::Font::new(),
        state: desk::DeskState {
            input: input::LineEdit::default(),
            focused: false,
            caret_on: true,
        },
        gui: None,
        last_input: started,
        next_blink: started + BLINK,
        ime_seen: false,
        first_frame_reported: false,
    };
    if let Err(e) = el.run_app(&mut app) {
        eprintln!("run: {e}");
    }
}
