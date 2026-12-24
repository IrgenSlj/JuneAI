//! A picture of the desk, for looking at a change without sitting at the
//! window: `--shot FILE` draws it without one, so it never takes the
//! keyboard, and saves a BMP. `--press` names what to press before it, and
//! `--type` gives words to type. What stands on the desk is printed, a line
//! each: its box, what it is and its name.

use std::collections::VecDeque;
use std::fs;
use std::mem;
use std::path::PathBuf;
use std::pin::pin;
use std::task::{Context as Work, Poll, Waker};
use std::thread;
use std::time::{Duration, Instant};

use eframe::App;
use eframe::egui::accesskit::{Action, ActionRequest, Node, NodeId, Role, TreeId};
use eframe::egui::{Context, Event, Pos2, RawInput, Rect, TexturesDelta, Vec2, ViewportId};
use eframe::egui_wgpu::{RenderState, RendererOptions, ScreenDescriptor, WgpuConfiguration};
use eframe::epaint::ClippedPrimitive;

use crate::app::{Desk, Opens, Options};

/// Seconds from one deed to the next, for what it opens to stand.
const BETWEEN: f64 = 0.8;
const FRAME: Duration = Duration::from_millis(16);
/// Pixels a point, as on a sharp screen.
const SHARP: f32 = 2.0;

/// What is done to the desk before its picture.
#[derive(Debug)]
pub enum Deed {
    /// Press the control of this name, as a screen reader does.
    Press(String),
    /// Type these words where the keys go.
    Type(String),
}

/// A picture to take.
#[derive(Debug)]
pub struct Shot {
    pub to: PathBuf,
    /// Seconds from the start to take it at.
    pub at: f64,
    /// The window's, in points.
    pub size: Vec2,
    /// From the first second on, in turn.
    pub deeds: VecDeque<Deed>,
}

impl Shot {
    /// Runs the desk without a window until its time, and saves its picture.
    pub fn take(mut self, opens: Opens, options: Options) -> Result<(), String> {
        let ctx = Context::default();
        ctx.enable_accesskit();
        let mut gpu = Gpu::new()?;
        let mut creation = eframe::CreationContext::_new_kittest(ctx.clone());
        creation.wgpu_render_state = Some(gpu.state.clone());
        let mut desk = Desk::new(&creation, opens, options);
        let mut frame = eframe::Frame::_new_kittest();
        let (started, mut next) = (Instant::now(), 1.0);
        let mut nodes: Vec<(NodeId, Node)> = Vec::new();
        loop {
            let now = started.elapsed().as_secs_f64();
            let mut input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
                time: Some(now),
                focused: true,
                ..RawInput::default()
            };
            let root = input.viewports.entry(ViewportId::ROOT).or_default();
            root.native_pixels_per_point = Some(SHARP);
            if now >= next
                && let Some(event) = self.deeds.front().and_then(|deed| deed.event(&nodes))
            {
                input.events.push(event);
                self.deeds.pop_front();
                next = now + BETWEEN;
            }
            // The clipboard and the browser are the person's: the desk's
            // hooks for them stay out of a picture.
            let mut output = ctx.run_ui(input, |ui| {
                desk.logic(ui.ctx(), &mut frame);
                desk.ui(ui, &mut frame);
            });
            if let Some(tree) = output.platform_output.accesskit_update.take() {
                nodes = tree.nodes;
            }
            let shapes = ctx.tessellate(output.shapes, output.pixels_per_point);
            let last = now >= self.at;
            let picture = gpu.draw(output.textures_delta, &shapes, last.then_some(self.size))?;
            if let Some(picture) = picture {
                for deed in &self.deeds {
                    eprintln!("june-desk: not done: {deed:?}");
                }
                tell(&nodes);
                return fs::write(&self.to, picture)
                    .map_err(|error| format!("{}: {error}", self.to.display()));
            }
            thread::sleep(FRAME);
        }
    }
}

impl Deed {
    /// What the window would hear of it, once what it names is among `nodes`.
    fn event(&self, nodes: &[(NodeId, Node)]) -> Option<Event> {
        let wanted = match self {
            Deed::Type(words) => return Some(Event::Text(words.clone())),
            Deed::Press(wanted) => wanted,
        };
        let called = |node: &Node| node.role() != Role::Label && name(node) == wanted;
        let (target, _) = nodes.iter().find(|(_, node)| called(node))?;
        Some(Event::AccessKitActionRequest(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: *target,
            data: None,
        }))
    }
}

fn name(node: &Node) -> &str {
    node.label().or(node.value()).unwrap_or_default()
}

/// Prints the box, the role and the name of each of `nodes` that has one.
fn tell(nodes: &[(NodeId, Node)]) {
    for (_, node) in nodes {
        let Some(b) = node.bounds().filter(|_| !name(node).is_empty()) else {
            continue;
        };
        let (wide, tall) = (b.width(), b.height());
        let (role, name) = (node.role(), name(node).replace('\n', " "));
        println!(
            "{:.0} {:.0} {wide:.0} {tall:.0} {role:?} {name}",
            b.x0, b.y0
        );
    }
}

/// The GPU without a window.
struct Gpu {
    state: RenderState,
}

impl Gpu {
    fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let config = WgpuConfiguration::default();
        let state = RenderState::create(&config, &instance, None, RendererOptions::default());
        Ok(Self {
            state: wait(state).map_err(|error| error.to_string())?,
        })
    }

    /// Takes in a frame's textures, and draws its `shapes` where they are
    /// asked for as a picture of a window of `size`.
    fn draw(
        &mut self,
        mut textures: TexturesDelta,
        shapes: &[ClippedPrimitive],
        size: Option<Vec2>,
    ) -> Result<Option<Vec<u8>>, String> {
        let (device, queue) = (&self.state.device, &self.state.queue);
        let mut renderer = self.state.renderer.write();
        for (id, deltas) in &textures.set {
            for delta in deltas {
                renderer.update_texture(device, queue, *id, delta);
            }
        }
        // This frame's shapes may still use what it frees; the last one keeps
        // it all.
        let free = mem::take(&mut textures.free);
        textures.clear();
        let Some(size) = size else {
            free.iter().for_each(|id| renderer.free_texture(id));
            return Ok(None);
        };
        let [wide, tall] = [size.x, size.y].map(|side| (side * SHARP).round() as u32);
        let screen = ScreenDescriptor {
            size_in_pixels: [wide, tall],
            pixels_per_point: SHARP,
        };
        let extent = wgpu::Extent3d {
            width: wide,
            height: tall,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shot"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.state.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut work = renderer.update_buffers(device, queue, &mut encoder, shapes, &screen);
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shot"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            renderer.render(&mut pass, shapes, &screen);
        }
        // A row of the copy is padded to the GPU's step.
        let row = (4 * wide).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot"),
            size: u64::from(row) * u64::from(tall),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row),
            rows_per_image: None,
        };
        let into = wgpu::TexelCopyBufferInfo {
            buffer: &copy,
            layout,
        };
        encoder.copy_texture_to_buffer(target.as_image_copy(), into, extent);
        work.push(encoder.finish());
        queue.submit(work);
        copy.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        let read = copy.slice(..).get_mapped_range();
        let read = read.map_err(|error| error.to_string())?;
        let rows = read.chunks_exact(row as usize);
        Ok(Some(bmp(
            [wide, tall],
            rows.flat_map(|row| row[..4 * wide as usize].chunks_exact(4)),
        )))
    }
}

/// Runs `work` to its end on this thread.
fn wait<T>(work: impl Future<Output = T>) -> T {
    let mut work = pin!(work);
    let mut cx = Work::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(done) = work.as_mut().poll(&mut cx) {
            return done;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

/// An uncompressed 32-bit bitmap of `pixels`, red first, its rows from the
/// top.
fn bmp<'a>([wide, tall]: [u32; 2], pixels: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    const HEAD: u32 = 54;
    let bytes = 4 * wide * tall;
    let mut file = Vec::with_capacity((HEAD + bytes) as usize);
    file.extend(b"BM");
    for word in [HEAD + bytes, 0, HEAD, 40, wide] {
        file.extend(word.to_le_bytes());
    }
    file.extend((-(tall as i32)).to_le_bytes());
    file.extend([1, 0, 32, 0]);
    for word in [0, bytes, 0, 0, 0, 0] {
        file.extend(u32::to_le_bytes(word));
    }
    for pixel in pixels {
        file.extend([pixel[2], pixel[1], pixel[0], 255]);
    }
    file
}
