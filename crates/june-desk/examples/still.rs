//! One still of the eye, drawn headless by the desk's own shader and saved
//! as raw RGBA, `n` × `n` pixels at one pixel a point. It takes the keys
//! of the design's reference renderer, so the two can be compared pixel
//! for pixel:
//!
//! ```sh
//! cargo run -p june-desk --release --example still -- 54 eye.rgba \
//!     ground=C9B593 ring=432B02 collar=9D6B08 centre=DDBF91 bri=0.4
//! ```
//!
//! Keys: `gx gy ap close foc bri size kel churn cor pulse refl` as numbers,
//! `ground ring collar centre` as hex colours. Others are ignored, as there.

use june_desk::gpu::EyePipeline;
use june_desk::look::{self, Target};
use june_screen::colour::Rgb;
use june_screen::iris::Iris;
use june_screen::{Frame, Placement};
use std::pin::pin;
use std::process::ExitCode;
use std::task::{Context, Poll, Waker};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("still: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let [n, out, keys @ ..] = args else {
        return Err("usage: still N OUT.rgba [key=value...]".into());
    };
    let n: u32 = n.parse().map_err(|_| format!("bad size `{n}`"))?;
    let (frame, churn, ground) = parse(keys)?;
    let target = Target {
        n,
        scale: 1.0,
        origin: [0, 0],
        ground,
        encode: true,
    };
    let pixels = render(n, &look::block(&frame, churn, target))?;
    std::fs::write(out, pixels).map_err(|e| format!("{out}: {e}"))
}

/// The reference renderer's defaults, then `keys` over them.
fn parse(keys: &[String]) -> Result<(Frame, f64, Rgb), String> {
    let black = Rgb([0, 0, 0]).oklab();
    let mut frame = Frame {
        gaze: [0.0, 0.0],
        aperture: 0.35,
        close: 0.0,
        focus: 1.0,
        brightness: 0.4,
        core_size: 0.6,
        size: 1.0,
        kelvin: 2400.0,
        churn_hz: 0.0,
        corona: 0.1,
        reflection: 0.0,
        churn_phase: 0.0,
        blink: 0.0,
        pulse: 1.0,
        iris: Iris {
            ring: black,
            collar: black,
            centre: black,
        },
        placement: Placement::Rail,
    };
    let (mut bri, mut churn, mut ground) = (0.4, 0.0, Rgb([0, 0, 0]));
    for key in keys {
        let Some((name, value)) = key.split_once('=') else {
            continue;
        };
        let colour = || {
            u32::from_str_radix(value.trim_start_matches('#'), 16)
                .map(Rgb::hex)
                .map_err(|_| format!("bad colour `{key}`"))
        };
        let number = || {
            value
                .parse::<f64>()
                .map_err(|_| format!("bad number `{key}`"))
        };
        match name {
            "ground" => ground = colour()?,
            "ring" => frame.iris.ring = colour()?.oklab(),
            "collar" => frame.iris.collar = colour()?.oklab(),
            "centre" => frame.iris.centre = colour()?.oklab(),
            "gx" => frame.gaze[0] = number()?,
            "gy" => frame.gaze[1] = number()?,
            "ap" => frame.aperture = number()?,
            "close" => frame.close = number()?,
            "foc" => frame.focus = number()?,
            "bri" => bri = number()?,
            "size" => frame.core_size = number()?,
            "kel" => frame.kelvin = number()?,
            "churn" => churn = number()?,
            "cor" => frame.corona = number()?,
            "refl" => frame.reflection = number()?,
            "pulse" => frame.pulse = number()?,
            _ => {}
        }
    }
    // The frame's brightness carries the pulse; the reference's does not.
    frame.brightness = bri * frame.pulse;
    Ok((frame, churn, ground))
}

fn render(n: u32, block: &[[f32; 4]; look::BLOCK]) -> Result<Vec<u8>, String> {
    let instance = wgpu::Instance::default();
    let adapter = wait(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
    let (device, queue) = wait(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .map_err(|e| format!("no GPU device: {e}"))?;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut eye = EyePipeline::new(&device, format);
    let size = wgpu::Extent3d {
        width: n,
        height: n,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("still"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let row = (4 * n).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("still"),
        size: u64::from(row * n),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    eye.prepare(&device, &queue, &mut encoder, block);
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("still"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        eye.draw(&mut pass);
    }
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(n),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let (sent, mapped) = std::sync::mpsc::channel();
    buffer.map_async(wgpu::MapMode::Read, .., move |r| drop(sent.send(r)));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("the GPU did not finish: {e}"))?;
    mapped
        .recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("readback: {e}"))?;
    let data = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|e| format!("readback: {e}"))?;
    let width = 4 * n as usize;
    Ok(data
        .chunks(row as usize)
        .flat_map(|r| &r[..width])
        .copied()
        .collect())
}

/// Runs `future` to its end on this thread. Native wgpu resolves adapter
/// and device requests at once, so a spin is enough and needs no runtime.
fn wait<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(out) = future.as_mut().poll(&mut cx) {
            return out;
        }
        std::thread::yield_now();
    }
}
