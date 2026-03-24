use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Parameters controlling the label overlay appearance.
///
/// Default: semi-transparent, ink=green, no_ink=red, discrete mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LabelParams {
    /// Overall opacity of the overlay: 0.0 (invisible) to 1.0 (opaque).
    pub opacity: f32,
    /// Color shown for ink labels (label 1 / high probability). Default: green.
    pub ink_color: [f32; 3],
    /// Color shown for no-ink labels (label 2 / low probability). Default: red.
    pub no_ink_color: [f32; 3],
    /// 0 = discrete labels (u8: 0=none, 1=ink, 2=no_ink),
    /// 1 = continuous probability map (f32 0.0–1.0).
    pub probability_mode: u32,
    pub _pad: f32,
}

impl Default for LabelParams {
    fn default() -> Self {
        Self {
            opacity: 0.5,
            ink_color: [0.0, 1.0, 0.0],    // green
            no_ink_color: [1.0, 0.0, 0.0], // red
            probability_mode: 0,
            _pad: 0.0,
        }
    }
}

/// Renders a 2D label overlay on top of the volume slice.
///
/// Labels are shown as semi-transparent colored regions. Supports both
/// discrete label masks (u8: 0=none, 1=ink, 2=no_ink) and continuous
/// probability maps (f32 0.0–1.0).
///
/// Call `upload_labels` or `upload_probabilities` to set the label data,
/// then `render` each frame.
pub struct LabelRenderer {
    device: Arc<wgpu::Device>,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    label_texture: Option<wgpu::Texture>,
    label_view: Option<wgpu::TextureView>,
    params_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
}

impl LabelRenderer {
    /// Create the pipeline for `format`. Call once per surface format.
    ///
    /// `device` is stored (via `Arc`) so that bind groups can be created
    /// inside `render()` without requiring the caller to pass it each frame.
    pub fn new(device: Arc<wgpu::Device>, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("label.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("label bgl"),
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
                // binding 1: label texture (non-filtering — labels must not be interpolated)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 2: nearest-neighbor sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("label pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("label pipeline"),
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
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("label params"),
            contents: bytemuck::bytes_of(&LabelParams::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Nearest-neighbor: discrete label values must not be blended.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("label sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        Self {
            device,
            pipeline,
            bind_group_layout,
            label_texture: None,
            label_view: None,
            params_buffer,
            sampler,
        }
    }

    /// Upload a discrete label mask (u8 per pixel: 0=none, 1=ink, 2=no_ink).
    ///
    /// Stored as R8Unorm; the shader recovers the integer by multiplying by 255.
    pub fn upload_labels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
        width: u32,
        height: u32,
    ) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("label texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.label_texture = Some(texture);
        self.label_view = Some(view);
    }

    /// Upload a probability map (f32 per pixel: 0.0–1.0 ink probability).
    ///
    /// Stored as R32Float; the shader uses the value directly to interpolate colors.
    pub fn upload_probabilities(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[f32],
        width: u32,
        height: u32,
    ) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("label probability texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.label_texture = Some(texture);
        self.label_view = Some(view);
    }

    /// Render label overlay on top of existing content.
    ///
    /// Does nothing if no label data has been uploaded yet.
    /// Uses `LoadOp::Load` to preserve the underlying slice content.
    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        params: &LabelParams,
        queue: &wgpu::Queue,
    ) {
        let Some(label_view) = &self.label_view else { return };

        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("label bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(label_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("label overlay pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load, // preserve underlying slice content
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use proptest::prelude::*;

    // ── unit tests ────────────────────────────────────────────────────────────

    #[test]
    fn label_params_is_pod_zeroable() {
        let z: LabelParams = Zeroable::zeroed();
        assert_eq!(z.opacity, 0.0);
        assert_eq!(z.ink_color, [0.0, 0.0, 0.0]);
        assert_eq!(z.no_ink_color, [0.0, 0.0, 0.0]);
        assert_eq!(z.probability_mode, 0);
        let bytes = bytemuck::bytes_of(&z);
        assert_eq!(bytes.len(), std::mem::size_of::<LabelParams>());
        let _back: &LabelParams = bytemuck::from_bytes(bytes);
    }

    #[test]
    fn label_params_size() {
        // opacity(4) + ink_color(12) + no_ink_color(12) + probability_mode(4) + _pad(4) = 36 bytes.
        assert_eq!(std::mem::size_of::<LabelParams>(), 36);
    }

    #[test]
    fn default_params_have_sensible_colors() {
        let p = LabelParams::default();
        assert_eq!(p.opacity, 0.5);
        assert_eq!(p.ink_color, [0.0, 1.0, 0.0]);    // green
        assert_eq!(p.no_ink_color, [1.0, 0.0, 0.0]); // red
        assert_eq!(p.probability_mode, 0);
    }

    #[test]
    fn default_mode_is_discrete() {
        assert_eq!(LabelParams::default().probability_mode, 0);
    }

    #[test]
    fn params_roundtrip_bytes() {
        let p = LabelParams {
            opacity: 0.7,
            ink_color: [0.1, 0.9, 0.3],
            no_ink_color: [0.8, 0.2, 0.1],
            probability_mode: 1,
            _pad: 0.0,
        };
        let bytes = bytemuck::bytes_of(&p);
        let back: &LabelParams = bytemuck::from_bytes(bytes);
        assert_eq!(back.opacity, p.opacity);
        assert_eq!(back.ink_color, p.ink_color);
        assert_eq!(back.no_ink_color, p.no_ink_color);
        assert_eq!(back.probability_mode, p.probability_mode);
    }

    #[test]
    fn opacity_range_valid() {
        // Opacity in [0, 1] is the expected contract.
        let p_min = LabelParams { opacity: 0.0, ..LabelParams::default() };
        let p_max = LabelParams { opacity: 1.0, ..LabelParams::default() };
        assert!(p_min.opacity >= 0.0 && p_max.opacity <= 1.0);
    }

    // ── property tests ────────────────────────────────────────────────────────

    proptest! {
        // LabelParams Pod round-trip: any valid float values survive bytes_of → from_bytes.
        #[test]
        fn prop_params_pod_roundtrip(
            opacity in 0.0f32..1.0,
            ir in 0.0f32..1.0,
            ig in 0.0f32..1.0,
            ib in 0.0f32..1.0,
            nr in 0.0f32..1.0,
            ng in 0.0f32..1.0,
            nb in 0.0f32..1.0,
            mode in 0u32..2,
        ) {
            let p = LabelParams {
                opacity,
                ink_color: [ir, ig, ib],
                no_ink_color: [nr, ng, nb],
                probability_mode: mode,
                _pad: 0.0,
            };
            let bytes = bytemuck::bytes_of(&p);
            let back: &LabelParams = bytemuck::from_bytes(bytes);
            prop_assert_eq!(back.opacity, p.opacity);
            prop_assert_eq!(back.ink_color, p.ink_color);
            prop_assert_eq!(back.no_ink_color, p.no_ink_color);
            prop_assert_eq!(back.probability_mode, p.probability_mode);
        }

        // cast_slice on N LabelParams produces N * 36 bytes.
        #[test]
        fn prop_cast_slice_size(n in 0usize..64) {
            let params: Vec<LabelParams> = (0..n)
                .map(|_| LabelParams::default())
                .collect();
            let bytes = bytemuck::cast_slice::<_, u8>(&params);
            prop_assert_eq!(bytes.len(), n * 36);
        }
    }
}
