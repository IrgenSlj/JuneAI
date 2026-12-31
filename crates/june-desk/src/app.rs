//! The window: the conversation on the stage in one family, white or charcoal as
//! the computer is bright or dark, the rail as a row of tiles and the eye, driven by a recording or a live conversation.

use crate::bar::Bar;
use crate::composer::Composer;
use crate::fonts;
use crate::gpu::{EyePaint, EyePipeline};
use crate::ink::{self, colour};
use crate::link::daemon::Daemon;
use crate::look::{self, Target};
use crate::pace::{self, MAX_STEP, Motion, Pace, Repaint};
use crate::replay::Replay;
use crate::stage::Stage;
use crate::system::System;
use crate::talk::{Choice, Talk};
use eframe::egui::{self, Color32, CornerRadius, Pos2, Vec2};
use june_screen::colour::{ColourSpring, LENS_SETTLE, Oklab, Rgb};
use june_screen::colours::Colours;
use june_screen::day::Part;
use june_screen::iris::Hues;
use june_screen::motion::Spring3;
use june_screen::palette::{Family, Surface};
use june_screen::placement::{Placer, SETTLE};
use june_screen::rail::{self, Arrangement, CELL_PX, Cell, Content, Edge, Rect, Screen};
use june_screen::relief::{HOUSING_OCCLUSION, HOUSING_RIM, merge};
use june_screen::{Conversation, Eye, Frame, Placement};
use std::time::{Duration, Instant, SystemTime};

/// The ground around the stage's tile, in points.
const GUTTER: f32 = 5.0;
/// The longest wait for the next hour of the colours.
const LOOK_AGAIN: Duration = Duration::from_secs(600);

/// What the desk shows.
#[derive(Debug)]
pub enum Opens {
    Recording(Replay),
    /// The person's conversation with the daemon, answered by the model
    /// chosen here if any.
    Live(Box<Daemon>, Option<Choice>),
}

enum Feed {
    Recording(Replay),
    Live(Box<Talk>, Composer),
}

impl Feed {
    fn conversation(&self) -> &Conversation {
        match self {
            Feed::Recording(replay) => replay.conversation(),
            Feed::Live(talk, _) => talk.conversation(),
        }
    }
}

/// How the desk starts.
#[derive(Debug)]
pub struct Options {
    /// Without one the window wears what the person chose in the settings.
    pub family: Option<Family>,
    pub hues: Hues,
    /// Holds still, whatever the settings say.
    pub reduce_motion: bool,
    pub clock: fn() -> SystemTime,
    pub seed: u64,
    /// Print the first frame's time, every change between drawing and
    /// still with the frames drawn so far, and any frame drawn while still.
    pub stats: Option<Instant>,
}

pub struct Desk {
    eye: Eye,
    frame: Frame,
    feed: Feed,
    stage: Stage,
    bar: Bar,
    /// Whether the eye fits in the corner beside the words.
    room: bool,
    typing: bool,
    pace: Pace,
    placer: Placer,
    at: Placement,
    glide: Option<Spring3>,
    ground: ColourSpring,
    family: Family,
    /// The family asked for at the start, before the person's choice.
    fixed: Option<Family>,
    clock: fn() -> SystemTime,
    hues: Hues,
    begun: bool,
    reduce_motion: bool,
    /// Whether it was asked at the start to hold still.
    holds: bool,
    /// The target stores bytes as they are: the shader encodes sRGB.
    encode: bool,
    last: f64,
    churn: f64,
    hidden: bool,
    stats: Option<Stats>,
    system: System,
}

struct Stats {
    started: Instant,
    frames: u64,
    still: bool,
}

impl Desk {
    /// The desk, with the eye's pipeline installed when the window draws
    /// with wgpu.
    pub fn new(cc: &eframe::CreationContext<'_>, opens: Opens, options: Options) -> Desk {
        let encode = cc.wgpu_render_state.as_ref().is_some_and(|state| {
            EyePipeline::install(state);
            !state.target_format.is_srgb()
        });
        fonts::install(&cc.egui_ctx);
        let family = options.family.unwrap_or(Family::plain(false));
        let mut eye =
            Eye::new(options.seed, options.reduce_motion).with_look(family.into(), options.hues);
        let frame = eye.tick(0.0);
        let ground = family.surface(Surface::Rail).rgb.oklab();
        let feed = match opens {
            Opens::Recording(replay) => Feed::Recording(replay),
            Opens::Live(daemon, asked) => {
                let window = cc.egui_ctx.clone();
                let talk = Talk::new(*daemon, asked, move || window.request_repaint());
                Feed::Live(Box::new(talk), Composer::new(family))
            }
        };
        Desk {
            eye,
            frame,
            feed,
            stage: Stage::new(family),
            bar: Bar::new(family),
            room: false,
            typing: false,
            pace: Pace::new(0.0),
            placer: Placer::new(frame.placement),
            at: frame.placement,
            glide: None,
            ground: ColourSpring::new(ground, LENS_SETTLE, options.reduce_motion),
            family,
            fixed: options.family,
            clock: options.clock,
            hues: options.hues,
            begun: false,
            reduce_motion: options.reduce_motion,
            holds: options.reduce_motion,
            encode,
            last: 0.0,
            churn: frame.churn_phase,
            hidden: false,
            stats: options.stats.map(|started| Stats {
                started,
                frames: 0,
                still: false,
            }),
            system: System::new(),
        }
    }

    fn surface(&self, surface: Surface) -> Rgb {
        self.family.surface(surface).rgb
    }

    /// Takes the family that goes with the person's choice, the computer's
    /// mode and the clock: at once in the first frame, and with the eye
    /// easing over after it.
    fn follow(&mut self, ctx: &egui::Context) {
        let is_first = !std::mem::replace(&mut self.begun, true);
        let dark = ctx.system_theme() == Some(egui::Theme::Dark);
        let (colours, minute, still) = match &self.feed {
            Feed::Live(talk, _) => (talk.colours(), talk.minute((self.clock)()), talk.is_still()),
            Feed::Recording(_) => (Colours::Computer, 0, false),
        };
        let family = match self.fixed {
            Some(family) => family,
            None => {
                if let Some(minutes) = colours.changes_in(minute) {
                    // A computer that slept does not count the time it did.
                    let wait = Duration::from_secs(60 * u64::from(minutes)).min(LOOK_AGAIN);
                    ctx.request_repaint_after(wait);
                }
                colours.family(dark, minute)
            }
        };
        if self.reduce_motion != (still || self.holds) {
            self.reduce_motion = still || self.holds;
            self.eye.set_reduce_motion(self.reduce_motion);
            self.ground = ColourSpring::new(self.ground.value(), LENS_SETTLE, self.reduce_motion);
            self.glide = None;
            self.pace.wake(ctx.input(|i| i.time));
        }
        if is_first || family != self.family {
            // What egui draws by itself: the caret, marked words, a scroll bar.
            ctx.set_theme(match family.is_dark() {
                true => egui::Theme::Dark,
                false => egui::Theme::Light,
            });
        }
        if family == self.family {
            return;
        }
        self.family = family;
        self.stage.wear(family);
        self.bar.wear(family);
        if let Feed::Live(_, composer) = &mut self.feed {
            composer.wear(family);
        }
        if is_first {
            self.eye.start_look(family.into(), self.hues);
            let rail = self.surface(Surface::Rail).oklab();
            self.ground = ColourSpring::new(rail, LENS_SETTLE, self.reduce_motion);
        } else {
            self.eye.set_look(family.into(), self.hues);
        }
        self.pace.wake(ctx.input(|i| i.time));
    }

    /// Feeds due events and input to the eye and steps everything by the
    /// time since the last frame.
    fn advance(&mut self, ctx: &egui::Context) {
        let (now, hidden, input, key) = ctx.input(|i| {
            let viewport = i.viewport();
            (
                i.time,
                viewport.minimized == Some(true) || viewport.occluded == Some(true),
                i.pointer.delta() != Vec2::ZERO || i.events.iter().any(is_input),
                i.events
                    .iter()
                    .any(|e| matches!(e, egui::Event::Key { pressed: true, .. })),
            )
        });
        self.hidden = hidden;
        if input {
            self.pace.wake(now);
        }
        if key {
            self.placer.key(now);
        }
        let news = match &mut self.feed {
            Feed::Recording(replay) => replay.feed(&mut self.eye, now, !hidden),
            Feed::Live(talk, _) => talk.step(&mut self.eye, !hidden),
        };
        if news {
            self.pace.wake(now);
        }
        let dt = (now - self.last).clamp(0.0, MAX_STEP);
        self.last = now;
        if self.pace.is_still() || hidden {
            return;
        }
        let phase = self.frame.churn_phase;
        self.frame = self.eye.tick(dt);
        self.churn += (self.frame.churn_phase - phase).rem_euclid(1.0);
        let mut want = self.frame.placement;
        if self.typing || !self.feed.conversation().items().is_empty() {
            want = want.beside_words(self.room);
        }
        self.at = self.placer.place(want, now);
        let under = match self.at {
            Placement::Rail => Surface::Rail,
            Placement::Corner | Placement::Centre => Surface::Conversation,
        };
        self.ground.set_target(self.surface(under).oklab());
        self.ground.step(dt);
        if let Some(glide) = &mut self.glide {
            glide.step(dt);
        }
    }

    fn motion(&self) -> Motion {
        if self.ground.is_settled() && self.glide.as_ref().is_none_or(Spring3::is_settled) {
            pace::motion(&self.eye, &self.frame)
        } else {
            Motion::Moving
        }
    }

    fn pace_next(&mut self, ctx: &egui::Context) {
        if self.hidden {
            return;
        }
        let now = self.last;
        let next = match &self.feed {
            Feed::Recording(replay) => replay.next_at(),
            Feed::Live(..) => None,
        };
        let repaint = self.pace.after_frame(now, self.motion(), next);
        match repaint {
            Repaint::Now => ctx.request_repaint(),
            Repaint::After(s) => ctx.request_repaint_after(Duration::from_secs_f64(s)),
            Repaint::Never => {}
        }
        if let Some(stats) = &mut self.stats {
            stats.frames += 1;
            if stats.frames == 1 {
                eprintln!("first frame {:.0} ms", ms(stats.started));
            }
            if stats.still != self.pace.is_still() {
                stats.still = self.pace.is_still();
                let what = if stats.still { "still" } else { "drawing" };
                eprintln!("{what} at {now:.1} s after {} frames", stats.frames);
            } else if stats.still {
                eprintln!("frame while still at {now:.1} s");
            }
        }
    }

    fn draw(&mut self, ui: &mut egui::Ui) {
        let area = ui.max_rect();
        let painter = ui.painter();
        painter.rect_filled(area, 0.0, colour(self.surface(Surface::Ground)));
        let screen = Screen {
            width_px: area.width() as u32,
            height_px: area.height() as u32,
        };
        let edge = rail::choose(screen, Content::default()).unwrap_or(Edge::Bottom);
        let arrangement = rail::arrange(screen, edge, &[]);
        let (cols, rows) = screen.cells();
        let margin = Vec2::new(
            (screen.width_px - cols * CELL_PX.0) as f32 / 2.0,
            (screen.height_px - rows * CELL_PX.1) as f32 / 2.0,
        )
        .floor();
        let grid = area.min + margin;
        let rail_colour = self.surface(Surface::Rail);
        painter.rect_filled(points(grid, arrangement.rail), 0.0, colour(rail_colour));
        let recorded = matches!(self.feed, Feed::Recording(_));
        for &(cell, at) in &arrangement.cells {
            // On white or charcoal an empty tile is two stray lines.
            if recorded && cell != Cell::Eye && !self.family.is_plain() {
                tile(painter, points(grid, at), rail_colour);
            }
        }
        let Room { stage, beside, .. } = Room::of(grid, &arrangement);
        self.room = beside;
        self.draw_words(ui, stage);
        if let Feed::Live(talk, _) = &mut self.feed {
            let tiles = arrangement.bar(Part::ALL.len() as u32).into_iter();
            let tiles: Vec<_> = tiles.map(|at| points(grid, at)).collect();
            self.bar.show(ui, &tiles, talk);
        }
        self.draw_eye(ui, grid, &arrangement);
    }

    fn draw_words(&mut self, ui: &mut egui::Ui, stage: egui::Rect) {
        let (talk, composer) = match &mut self.feed {
            Feed::Recording(replay) => return self.stage.show(ui, stage, replay.conversation()),
            Feed::Live(talk, composer) => (talk, composer),
        };
        self.stage.tile(ui, stage);
        let foot = composer.show(ui, stage, talk);
        let above = stage.with_max_y(stage.max.y - foot);
        self.stage.live(ui, above, talk);
        if self.typing != composer.is_typing() {
            self.typing = composer.is_typing();
            self.eye.desk(june_screen::Desk::Typing, self.typing);
        }
    }

    fn draw_eye(&mut self, ui: &mut egui::Ui, grid: Pos2, arrangement: &Arrangement) {
        let target = boxed(arrangement.eye_box(self.at));
        let glide = self
            .glide
            .get_or_insert_with(|| Spring3::new(target, SETTLE, self.reduce_motion));
        glide.set_target(target);
        let [x, y, side] = glide.value();
        let side = side * self.frame.size;
        let centre = grid + Vec2::new(x as f32, y as f32) + Vec2::splat(side as f32 / 2.0);
        let ppp = ui.ctx().pixels_per_point();
        let n = (side * f64::from(ppp)).round().max(0.0) as u32;
        let origin = (centre * ppp - Vec2::splat(n as f32 / 2.0)).round();
        self.paint_eye(ui, origin, n, ppp);
    }

    fn paint_eye(&self, ui: &mut egui::Ui, origin: Pos2, n: u32, ppp: f32) {
        let px = [origin.x.max(0.0) as u32, origin.y.max(0.0) as u32];
        let ground = self.ground.value().rgb();
        let block = look::block(
            &self.frame,
            self.churn,
            Target {
                n,
                scale: f64::from(ppp),
                origin: px,
                ground,
                encode: self.encode,
            },
        );
        let rect = egui::Rect::from_min_size(origin / ppp, Vec2::splat(n as f32 / ppp));
        ui.painter()
            .add(eframe::egui_wgpu::Callback::new_paint_callback(
                rect,
                EyePaint {
                    block,
                    origin: px,
                    side: n,
                },
            ));
    }
}

impl eframe::App for Desk {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, input: &mut egui::RawInput) {
        self.system.before(&mut input.events);
    }

    fn output_hook(&mut self, _ctx: &egui::Context, output: &mut egui::FullOutput) {
        self.system.after(&mut output.platform_output.commands);
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.follow(ctx);
        self.advance(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
        self.pace_next(ui.ctx());
    }
}

/// The person acting on the window; focus and window changes are not.
fn is_input(event: &egui::Event) -> bool {
    use egui::Event as E;
    matches!(
        event,
        E::Key { .. }
            | E::Text(_)
            | E::Paste(_)
            | E::PointerButton { .. }
            | E::MouseWheel { .. }
            | E::Touch { .. }
            | E::Zoom(_)
    )
}

/// Where the words go, in points.
#[derive(Debug)]
pub struct Room {
    pub stage: egui::Rect,
    /// The column of words in the stage.
    pub words: egui::Rect,
    /// Whether the eye fits in the corner beside them.
    pub beside: bool,
}

impl Room {
    /// With no room for a rail its eye stands on the stage: the words then
    /// begin beside it.
    pub fn of(grid: Pos2, arrangement: &Arrangement) -> Room {
        let mut stage = points(grid, arrangement.stage).shrink(GUTTER);
        if arrangement.folded {
            stage.min.x = stage.min.x.max(points(grid, arrangement.rail).max.x);
        }
        let (left, width) = ink::column(stage.min.x, stage.max.x);
        let corner = points(grid, arrangement.eye_box(Placement::Corner));
        let words = egui::Rect::from_x_y_ranges(left..=left + width, stage.y_range());
        Room {
            stage,
            words,
            beside: words.max.x <= corner.min.x || corner.max.x <= words.min.x,
        }
    }
}

/// A cell rectangle in points from the grid's corner.
pub fn points(grid: Pos2, r: Rect) -> egui::Rect {
    let (w, h) = (CELL_PX.0 as f32, CELL_PX.1 as f32);
    egui::Rect::from_min_size(
        grid + Vec2::new(r.col as f32 * w, r.row as f32 * h),
        Vec2::new(r.cols as f32 * w, r.rows as f32 * h),
    )
}

/// An eye box as the glide's x, y and side in points.
fn boxed(r: Rect) -> [f64; 3] {
    let (w, h) = (f64::from(CELL_PX.0), f64::from(CELL_PX.1));
    [
        f64::from(r.col) * w,
        f64::from(r.row) * h,
        f64::from(r.cols) * w,
    ]
}

/// A tile: the rail's colour with a lit top edge and an occluded bottom
/// edge, the relief steps the eye's housing uses.
fn tile(painter: &egui::Painter, at: egui::Rect, rail: Rgb) {
    let body = at.shrink(2.0);
    let radius = CornerRadius::same(3);
    painter.rect_filled(
        body.translate(Vec2::Y),
        radius,
        lab(merge(rail, HOUSING_OCCLUSION)),
    );
    painter.rect_filled(
        body.translate(-Vec2::Y),
        radius,
        lab(merge(rail, HOUSING_RIM)),
    );
    painter.rect_filled(body, radius, colour(rail));
}

fn lab(c: Oklab) -> Color32 {
    colour(c.rgb())
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}
