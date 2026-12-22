//! The eye on the GPU, in the reference renderer's three steps: `layers`
//! draws the glass and the halo's source into two textures at the eye's
//! sample size, box passes blur them for the focus and the halo, and the
//! composite draws the eye from them inside egui's render pass or any
//! other. The textures only grow, so a gliding eye keeps them. One eye a
//! frame: its uniforms and textures are shared.

use crate::look::{BLOCK, GLOW, bytes};
use eframe::egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use eframe::epaint::PaintCallbackInfo;
use wgpu::util::DeviceExt;

/// The shader, so tests can check it without a GPU.
pub const SHADER: &str = include_str!("eye.wgsl");

/// The layers' format: the glass's light passes 1.
const LAYER: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The layers grow in steps of this many samples a side.
const GROWTH: u32 = 256;

/// The pipelines, the uniform buffer and the layers, kept in egui's
/// callback resources.
pub struct EyePipeline {
    layers: wgpu::RenderPipeline,
    /// By layer, the glass then the halo, then by axis, x then y.
    blurs: [[wgpu::RenderPipeline; 2]; 2],
    composite: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    frame: wgpu::BindGroup,
    source: wgpu::BindGroupLayout,
    finals: wgpu::BindGroupLayout,
    targets: Option<Targets>,
}

/// The two layers, each with a second texture its blur passes alternate
/// with, and the bind groups that read them.
struct Targets {
    side: u32,
    views: [[wgpu::TextureView; 2]; 2],
    reads: [[wgpu::BindGroup; 2]; 2],
    finals: wgpu::BindGroup,
}

impl EyePipeline {
    /// Builds the pipeline for egui's target and stores it where the paint
    /// callback finds it.
    pub fn install(state: &RenderState) {
        let pipeline = EyePipeline::new(&state.device, state.target_format);
        state.renderer.write().callback_resources.insert(pipeline);
    }

    /// Builds the pipeline for a target of `format`.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> EyePipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eye"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let source = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye blur"),
            entries: &[texture(0)],
        });
        let finals = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eye layers"),
            entries: &[texture(1), texture(2)],
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("eye"),
            contents: &[0; BLOCK * 16],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eye"),
            layout: &uniform,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let build = |entry: &str,
                     groups: &[&wgpu::BindGroupLayout],
                     targets: &[wgpu::TextureFormat],
                     constants: &[(&str, f64)]| {
            let layouts: Vec<_> = groups.iter().map(|g| Some(*g)).collect();
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &layouts,
                immediate_size: 0,
            });
            let targets: Vec<_> = targets
                .iter()
                .map(|&format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })
                .collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let blur = |layer: f64, axis: f64| {
            build(
                "blur",
                &[&uniform, &source],
                &[LAYER],
                &[("LAYER", layer), ("AXIS", axis)],
            )
        };
        EyePipeline {
            layers: build("layers", &[&uniform], &[LAYER, LAYER], &[]),
            blurs: [
                [blur(0.0, 0.0), blur(0.0, 1.0)],
                [blur(1.0, 0.0), blur(1.0, 1.0)],
            ],
            composite: build("composite", &[&uniform, &finals], &[format], &[]),
            uniforms,
            frame,
            source,
            finals,
            targets: None,
        }
    }

    /// Loads one frame's uniforms and records the passes that come before
    /// the eye's own: the layers, then their blurs.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        block: &[[f32; 4]; BLOCK],
    ) {
        queue.write_buffer(&self.uniforms, 0, &bytes(block));
        // The eye's size times its samples a side.
        let side = (block[0][0] * block[0][1]) as u32;
        if side == 0 {
            return;
        }
        self.grow(device, side);
        let Some(targets) = &self.targets else {
            return;
        };
        let [glass, halo] = &targets.views;
        pass(
            encoder,
            &[&glass[0], &halo[0]],
            side,
            &self.layers,
            &[&self.frame],
        );
        for (layer, &radius) in block[GLOW][..2].iter().enumerate() {
            if radius < 1.0 {
                continue;
            }
            // Three passes along x, then three along y, as box blurs on
            // the two axes commute; the last lands back in the first.
            let mut from = 0;
            for axis in [0, 0, 0, 1, 1, 1] {
                pass(
                    encoder,
                    &[&targets.views[layer][1 - from]],
                    side,
                    &self.blurs[layer][axis],
                    &[&self.frame, &targets.reads[layer][from]],
                );
                from = 1 - from;
            }
        }
    }

    /// Draws the eye into `pass`, whose viewport is the eye's square, from
    /// the layers [`EyePipeline::prepare`] drew.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(targets) = &self.targets else {
            return;
        };
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.frame, &[]);
        pass.set_bind_group(1, &targets.finals, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Grows the layers to hold `side` samples a side if they do not.
    fn grow(&mut self, device: &wgpu::Device, side: u32) {
        if self.targets.as_ref().is_none_or(|t| t.side < side) {
            let side = side
                .next_multiple_of(GROWTH)
                .min(device.limits().max_texture_dimension_2d);
            let view = || {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("eye layer"),
                        size: wgpu::Extent3d {
                            width: side,
                            height: side,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: LAYER,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            let views = [[view(), view()], [view(), view()]];
            let read = |view: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("eye blur"),
                    layout: &self.source,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    }],
                })
            };
            let reads = views.each_ref().map(|pair| pair.each_ref().map(read));
            let finals = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eye layers"),
                layout: &self.finals,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&views[0][0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&views[1][0]),
                    },
                ],
            });
            self.targets = Some(Targets {
                side,
                views,
                reads,
                finals,
            });
        }
    }
}

/// A texture the fragment stage reads texel by texel.
fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// One full-square pass over the first `side` × `side` texels of `views`.
fn pass(
    encoder: &mut wgpu::CommandEncoder,
    views: &[&wgpu::TextureView],
    side: u32,
    pipeline: &wgpu::RenderPipeline,
    groups: &[&wgpu::BindGroup],
) {
    let attachments: Vec<_> = views
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("eye layer"),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let side = side as f32;
    pass.set_viewport(0.0, 0.0, side, side, 0.0, 1.0);
    pass.set_pipeline(pipeline);
    for (index, group) in (0..).zip(groups) {
        pass.set_bind_group(index, *group, &[]);
    }
    pass.draw(0..3, 0..1);
}

/// One frame's eye: its uniforms and its square in physical pixels.
pub struct EyePaint {
    pub block: [[f32; 4]; BLOCK],
    pub origin: [u32; 2],
    pub side: u32,
}

impl CallbackTrait for EyePaint {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(eye) = resources.get_mut::<EyePipeline>() {
            eye.prepare(device, queue, encoder, &self.block);
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let Some(eye) = resources.get::<EyePipeline>() else {
            return;
        };
        let [x, y] = self.origin;
        let [w, h] = info.screen_size_px;
        if self.side == 0 || x + self.side > w || y + self.side > h {
            return;
        }
        let side = self.side as f32;
        pass.set_viewport(x as f32, y as f32, side, side, 0.0, 1.0);
        eye.draw(pass);
    }
}
