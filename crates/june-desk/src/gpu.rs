//! The eye on the GPU: one pipeline that draws `eye.wgsl` over the eye's
//! box, inside egui's own render pass or any other. The uniforms change
//! once a frame.

use crate::look::{BLOCK, bytes};
use eframe::egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use eframe::epaint::PaintCallbackInfo;
use wgpu::util::DeviceExt;

/// The shader, so tests can check it without a GPU.
pub const SHADER: &str = include_str!("eye.wgsl");

/// The pipeline and its uniform buffer, kept in egui's callback resources.
pub struct EyePipeline {
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("eye"),
            contents: &[0; BLOCK * 16],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eye"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eye"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("eye"),
            layout: Some(&pipeline_layout),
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
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        EyePipeline {
            pipeline,
            uniforms,
            bind_group,
        }
    }

    /// Loads one frame's uniforms, before the pass that draws it.
    pub fn prepare(&self, queue: &wgpu::Queue, block: &[[f32; 4]; BLOCK]) {
        queue.write_buffer(&self.uniforms, 0, &bytes(block));
    }

    /// Draws the eye into `pass`, whose viewport is the eye's square.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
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
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(eye) = resources.get::<EyePipeline>() {
            eye.prepare(queue, &self.block);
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
