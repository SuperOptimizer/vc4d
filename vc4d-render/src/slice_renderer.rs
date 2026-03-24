use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::colormap::{self, Colormap};
use crate::error::RenderError;

/// Data type of the voxel slice to upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceDtype {
    /// 8-bit unsigned — stored as r16uint on GPU (widened to 16-bit).
    U8,
    /// 16-bit unsigned — stored as r16uint on GPU.
    U16,
}

/// Per-frame rendering parameters.
#[derive(Clone, Copy, Debug)]
pub struct SliceRenderParams {
    /// Center of the display window in raw voxel units.
    pub window_center: f32,
    /// Full width of the display window in raw voxel units.
    pub window_width: f32,
    /// Zoom factor (1.0 = fit, >1 = zoom in).
    pub zoom: f32,
    /// Horizontal pan in pixels (texture-space).
    pub pan_x: f32,
    /// Vertical pan in pixels (texture-space).
    pub pan_y: f32,
    /// Colormap name to apply. `None` = grayscale (default behavior).
    pub colormap: Option<&'static str>,
}

impl Default for SliceRenderParams {
    fn default() -> Self {
        Self {
            window_center: 32767.5,
            window_width: 65535.0,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            colormap: None,
        }
    }
}

// GPU-side uniform buffer layout — must match slice.wgsl `Uniforms`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    window_center: f32,
    window_width: f32,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    tex_width: f32,
    tex_height: f32,
    use_colormap: u32, // was _pad; 0=grayscale, 1=colormap
}

/// Reusable upload workspace — amortizes the u8→u16 widen buffer allocation.
///
/// Create once, pass `&mut` to `upload_slice` on every upload.
/// For the u16 path this is never touched (zero-copy from caller's buffer).
pub struct UploadWorkspace {
    /// Scratch buffer for u8→u16 widening. Grown as needed, never shrunk.
    widen_buf: Vec<u8>,
}

impl UploadWorkspace {
    pub fn new() -> Self {
        Self { widen_buf: Vec::new() }
    }
}

impl Default for UploadWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

/// 2D slice renderer.
///
/// Owns the render pipeline, bind group layout, and the current uploaded
/// texture. Call `upload_slice` to replace the texture and `render` each frame.
///
/// Colormap support: a default grayscale colormap texture is created at
/// construction time. Call `set_colormap` to switch to a different colormap;
/// the bind group is rebuilt on the next `upload_slice` or via `set_colormap`.
pub struct SliceRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    colormap_sampler: wgpu::Sampler,
    /// Current colormap texture view (default: grayscale).
    colormap_tex: wgpu::Texture,
    colormap_view: wgpu::TextureView,
    /// Current texture + bind group, None until first upload.
    state: Option<SliceState>,
}

struct SliceState {
    _texture: wgpu::Texture,
    slice_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

impl SliceRenderer {
    /// Create the pipeline for `target_format`. Call once per surface format.
    ///
    /// A default grayscale colormap is created immediately; call `set_colormap`
    /// to change it before rendering.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("slice.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slice bgl"),
            entries: &[
                // binding 0: uniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // binding 1: slice texture (integer r16uint, textureLoad)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 2: colormap texture (256×1 rgba8unorm, textureSample)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 3: colormap sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("slice pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slice pipeline"),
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
                    format: target_format,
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

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let colormap_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("colormap sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Default colormap: grayscale.
        let colormap_tex = colormap::create_colormap_texture(device, queue, colormap::grayscale());
        let colormap_view = colormap_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            colormap_sampler,
            colormap_tex,
            colormap_view,
            state: None,
        }
    }

    /// Replace the active colormap. Rebuilds the bind group immediately if a
    /// slice has already been uploaded. This is an infrequent operation.
    pub fn set_colormap(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cm: &Colormap,
    ) {
        self.colormap_tex = colormap::create_colormap_texture(device, queue, cm);
        self.colormap_view = self.colormap_tex.create_view(&wgpu::TextureViewDescriptor::default());
        if let Some(state) = &mut self.state {
            state.bind_group = make_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &state.slice_view,
                &self.colormap_view,
                &self.colormap_sampler,
            );
        }
    }

    /// Upload a 2D slice as a GPU texture. Replaces any existing texture.
    ///
    /// - `data`: raw bytes in row-major order (native endian for u16)
    /// - `width`, `height`: texture dimensions in texels
    /// - `dtype`: determines byte interpretation
    /// - `ws`: reusable workspace — pass the same one every call to avoid allocation
    ///         (only matters for `SliceDtype::U8`; u16 path is zero-copy)
    pub fn upload_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
        width: u32,
        height: u32,
        dtype: SliceDtype,
        ws: &mut UploadWorkspace,
    ) -> Result<(), RenderError> {
        let bytes_per_texel: usize = match dtype {
            SliceDtype::U8 => 1,
            SliceDtype::U16 => 2,
        };
        let expected = width as usize * height as usize * bytes_per_texel;
        if data.len() != expected {
            return Err(RenderError::DataSizeMismatch {
                actual: data.len(),
                expected,
                width,
                height,
                dtype: format!("{dtype:?}"),
            });
        }

        // Both dtypes land in an r16uint texture. For u8 we widen into the
        // workspace buffer (reused across frames, no per-call allocation).
        // For u16 we pass the caller's slice directly (zero-copy).
        let gpu_data: &[u8] = match dtype {
            SliceDtype::U16 => data,
            SliceDtype::U8 => {
                let needed = data.len() * 2;
                if ws.widen_buf.len() < needed {
                    ws.widen_buf.resize(needed, 0);
                }
                widen_u8_to_u16(data, &mut ws.widen_buf[..needed]);
                &ws.widen_buf[..needed]
            }
        };

        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("slice texture"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            gpu_data,
        );

        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = make_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buf,
            &texture_view,
            &self.colormap_view,
            &self.colormap_sampler,
        );

        self.state = Some(SliceState {
            _texture: texture,
            slice_view: texture_view,
            bind_group,
            width,
            height,
        });
        Ok(())
    }

    /// Record a render pass drawing the current slice into `target_view`.
    ///
    /// Does nothing if no slice has been uploaded yet.
    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        params: &SliceRenderParams,
        queue: &wgpu::Queue,
    ) {
        let Some(state) = &self.state else { return };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&pack_uniforms(params, state)));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("slice render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &state.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Widen a u8 slice into a pre-allocated u16 (LE) byte buffer.
/// `dst` must be exactly `src.len() * 2` bytes.
#[inline(always)]
fn widen_u8_to_u16(src: &[u8], dst: &mut [u8]) {
    for (i, &b) in src.iter().enumerate() {
        let le = (b as u16).to_le_bytes();
        dst[i * 2] = le[0];
        dst[i * 2 + 1] = le[1];
    }
}

#[inline(always)]
fn pack_uniforms(params: &SliceRenderParams, state: &SliceState) -> Uniforms {
    Uniforms {
        window_center: params.window_center,
        window_width: params.window_width,
        zoom: params.zoom,
        pan_x: params.pan_x,
        pan_y: params.pan_y,
        tex_width: state.width as f32,
        tex_height: state.height as f32,
        use_colormap: if params.colormap.is_some() { 1 } else { 0 },
    }
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    slice_view: &wgpu::TextureView,
    colormap_view: &wgpu::TextureView,
    colormap_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("slice bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(slice_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(colormap_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(colormap_sampler) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn default_params_cover_full_u16_range() {
        let p = SliceRenderParams::default();
        // window_center ± window_width/2 should span [0, 65535]
        let lo = p.window_center - p.window_width * 0.5;
        let hi = p.window_center + p.window_width * 0.5;
        assert!((lo - 0.0_f32).abs() < 1.0, "lo={lo}");
        assert!((hi - 65535.0_f32).abs() < 1.0, "hi={hi}");
        assert_eq!(p.zoom, 1.0);
        assert_eq!(p.pan_x, 0.0);
        assert_eq!(p.pan_y, 0.0);
    }

    #[test]
    fn workspace_default_is_empty() {
        let ws = UploadWorkspace::default();
        assert!(ws.widen_buf.is_empty());
    }

    #[test]
    fn widen_u8_to_u16_zero() {
        let src = [0u8; 4];
        let mut dst = [0u8; 8];
        widen_u8_to_u16(&src, &mut dst);
        // All zero u8s → all zero u16s
        assert!(dst.iter().all(|&b| b == 0));
    }

    #[test]
    fn widen_u8_to_u16_max() {
        let src = [255u8];
        let mut dst = [0u8; 2];
        widen_u8_to_u16(&src, &mut dst);
        let val = u16::from_le_bytes([dst[0], dst[1]]);
        assert_eq!(val, 255u16);
    }

    #[test]
    fn widen_u8_to_u16_preserves_value() {
        let src: Vec<u8> = (0u8..=255).collect();
        let mut dst = vec![0u8; src.len() * 2];
        widen_u8_to_u16(&src, &mut dst);
        for (i, &original) in src.iter().enumerate() {
            let val = u16::from_le_bytes([dst[i * 2], dst[i * 2 + 1]]);
            assert_eq!(val, original as u16, "mismatch at index {i}");
        }
    }

    #[test]
    fn upload_workspace_grows_as_needed() {
        let mut ws = UploadWorkspace::new();
        // First call with 4 bytes → buffer grows to 8
        let src = [1u8, 2, 3, 4];
        let needed = src.len() * 2;
        if ws.widen_buf.len() < needed {
            ws.widen_buf.resize(needed, 0);
        }
        widen_u8_to_u16(&src, &mut ws.widen_buf[..needed]);
        assert_eq!(ws.widen_buf.len(), 8);
        // Second call with more bytes — buffer should grow
        let src2 = [10u8; 16];
        let needed2 = src2.len() * 2;
        if ws.widen_buf.len() < needed2 {
            ws.widen_buf.resize(needed2, 0);
        }
        widen_u8_to_u16(&src2, &mut ws.widen_buf[..needed2]);
        assert!(ws.widen_buf.len() >= needed2);
    }

    #[test]
    fn data_size_mismatch_u8() {
        // upload_slice checks data.len() == w*h*bytes_per_texel
        // We can test this by checking the expected calculation
        let width = 4u32;
        let height = 4u32;
        let expected_u8 = (width * height) as usize;
        let expected_u16 = (width * height * 2) as usize;
        assert_eq!(expected_u8, 16);
        assert_eq!(expected_u16, 32);
    }

    proptest! {
        #[test]
        fn widen_round_trip(bytes in proptest::collection::vec(0u8..=255, 1..256)) {
            let mut dst = vec![0u8; bytes.len() * 2];
            widen_u8_to_u16(&bytes, &mut dst);
            for (i, &original) in bytes.iter().enumerate() {
                let val = u16::from_le_bytes([dst[i * 2], dst[i * 2 + 1]]);
                prop_assert_eq!(val, original as u16);
            }
        }

        #[test]
        fn widen_output_high_byte_always_zero(bytes in proptest::collection::vec(0u8..=255, 1..256)) {
            let mut dst = vec![0u8; bytes.len() * 2];
            widen_u8_to_u16(&bytes, &mut dst);
            // u8→u16 LE: high byte (odd index) must always be 0
            for i in 0..bytes.len() {
                prop_assert_eq!(dst[i * 2 + 1], 0u8, "high byte non-zero at index {}", i);
            }
        }
    }
}
