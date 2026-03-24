use wgpu::util::DeviceExt;

/// Per-frame post-processing parameters.
///
/// All effects are applied sequentially in the fragment shader.
/// Neutral values (brightness=0, contrast=1, sharpness=0, edge_overlay=0)
/// produce output identical to input.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PostProcessParams {
    /// Additive brightness offset: -1.0 (dark) to 1.0 (bright). 0 = no change.
    pub brightness: f32,
    /// Contrast multiplier: 0.0 (flat gray) to 3.0 (high contrast). 1 = no change.
    pub contrast: f32,
    /// Unsharp mask strength: 0.0 (none) to 2.0 (strong). 0 = no sharpen.
    pub sharpness: f32,
    /// Sobel edge overlay intensity: 0.0 (none) to 1.0 (full). 0 = no edges.
    pub edge_overlay: f32,
}

impl Default for PostProcessParams {
    fn default() -> Self {
        Self { brightness: 0.0, contrast: 1.0, sharpness: 0.0, edge_overlay: 0.0 }
    }
}

/// GPU post-processing pipeline.
///
/// Applies brightness, contrast, sharpening, and edge overlay to a rendered
/// texture in a single fullscreen fragment pass. The two compute pipeline
/// fields are reserved for future standalone compute variants.
pub struct PostProcessPipeline {
    device: std::sync::Arc<wgpu::Device>,
    /// Fragment pipeline: all four effects in one pass.
    brightness_contrast_pipeline: wgpu::RenderPipeline,
    /// Reserved: future standalone sharpen compute pass.
    #[allow(dead_code)]
    sharpen_pipeline: wgpu::ComputePipeline,
    /// Reserved: future standalone edge-detect compute pass.
    #[allow(dead_code)]
    edge_detect_pipeline: wgpu::ComputePipeline,
    params_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl PostProcessPipeline {
    /// Create all pipelines for `format`. Call once per surface format.
    pub fn new(device: std::sync::Arc<wgpu::Device>, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("postprocess.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("postprocess bgl"),
            entries: &[
                // binding 0: params uniform
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 1: input texture
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 2: sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("postprocess pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let brightness_contrast_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("postprocess pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // Compute pipelines: reserved for future standalone use.
        // A minimal no-op compute shader satisfies the type requirement.
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("postprocess compute stub"),
            source: wgpu::ShaderSource::Wgsl(
                "@compute @workgroup_size(1) fn cs_main() {}".into(),
            ),
        });
        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("postprocess compute layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let sharpen_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sharpen compute"),
            layout: Some(&compute_layout),
            module: &compute_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let edge_detect_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("edge detect compute"),
                layout: Some(&compute_layout),
                module: &compute_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("postprocess params"),
            contents: bytemuck::bytes_of(&PostProcessParams::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("postprocess sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            device,
            brightness_contrast_pipeline,
            sharpen_pipeline,
            edge_detect_pipeline,
            params_buffer,
            bind_group_layout,
            sampler,
        }
    }

    /// Apply post-processing: read from `input`, write to `output`.
    ///
    /// All four effects (brightness, contrast, sharpen, edges) are applied in a
    /// single fullscreen fragment pass. Effects with neutral parameter values are
    /// near-free in the shader (early branch, no neighbor samples).
    pub fn apply(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        output: &wgpu::TextureView,
        params: &PostProcessParams,
        queue: &wgpu::Queue,
    ) {
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("postprocess bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(input),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("postprocess pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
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
        pass.set_pipeline(&self.brightness_contrast_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_params_are_neutral() {
        let p = PostProcessParams::default();
        assert_eq!(p.brightness, 0.0);
        assert_eq!(p.contrast, 1.0);
        assert_eq!(p.sharpness, 0.0);
        assert_eq!(p.edge_overlay, 0.0);
    }

    #[test]
    fn params_are_pod_zeroable() {
        let z: PostProcessParams = bytemuck::Zeroable::zeroed();
        assert_eq!(z.brightness, 0.0);
        assert_eq!(z.contrast, 0.0); // zeroed, not default
        let bytes = bytemuck::bytes_of(&z);
        assert_eq!(bytes.len(), std::mem::size_of::<PostProcessParams>());
        let _back: &PostProcessParams = bytemuck::from_bytes(bytes);
    }

    #[test]
    fn params_size_is_16_bytes() {
        // 4 x f32 = 16 bytes, no padding surprises.
        assert_eq!(std::mem::size_of::<PostProcessParams>(), 16);
    }

    #[test]
    fn params_roundtrip_bytes() {
        let p = PostProcessParams { brightness: 0.1, contrast: 1.5, sharpness: 0.3, edge_overlay: 0.7 };
        let bytes = bytemuck::bytes_of(&p);
        let back: &PostProcessParams = bytemuck::from_bytes(bytes);
        assert_eq!(back.brightness, p.brightness);
        assert_eq!(back.contrast, p.contrast);
        assert_eq!(back.sharpness, p.sharpness);
        assert_eq!(back.edge_overlay, p.edge_overlay);
    }

    #[test]
    fn neutral_contrast_is_one() {
        // A contrast of exactly 1.0 must not change the value.
        // Verify the math: (x - 0.5) * 1.0 + 0.5 == x
        let contrast = PostProcessParams::default().contrast;
        let x = 0.7_f32;
        let out = (x - 0.5) * contrast + 0.5;
        assert!((out - x).abs() < 1e-6);
    }

    #[test]
    fn neutral_brightness_is_zero() {
        let brightness = PostProcessParams::default().brightness;
        let x = 0.7_f32;
        assert_eq!(x + brightness, x);
    }
}
