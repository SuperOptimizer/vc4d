use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::slice_renderer::SliceDtype;

/// Render mode for the volume ray-marcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RenderMode {
    /// Maximum intensity projection.
    #[default]
    Mip,
    /// Front-to-back alpha compositing.
    AlphaComposite,
    /// First isosurface crossing with diffuse shading.
    Isosurface,
}

impl RenderMode {
    fn as_u32(self) -> u32 {
        match self {
            RenderMode::Mip => 0,
            RenderMode::AlphaComposite => 1,
            RenderMode::Isosurface => 2,
        }
    }
}

/// Camera definition for the volume renderer.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 3.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y: std::f32::consts::FRAC_PI_4,
            aspect: 1.0,
            near: 0.01,
            far: 100.0,
        }
    }
}

/// Per-frame rendering parameters.
#[derive(Clone, Copy, Debug)]
pub struct VolumeRenderParams {
    pub camera: Camera,
    pub window_center: f32,
    pub window_width: f32,
    /// Ray step size in fraction of smallest box dimension (e.g. 0.005).
    pub step_size: f32,
    pub max_steps: u32,
    pub render_mode: RenderMode,
    pub iso_threshold: f32,
}

impl Default for VolumeRenderParams {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            window_center: 0.5,
            window_width: 1.0,
            step_size: 0.005,
            max_steps: 512,
            render_mode: RenderMode::Mip,
            iso_threshold: 0.5,
        }
    }
}

// GPU-side uniform buffer — must match VolumeParams in volume.wgsl.
// Layout is manually padded to satisfy WGSL alignment rules:
//   mat4x4<f32>  @ offset 0   (64 bytes)
//   vec3<f32>    @ offset 64  (12 bytes) + f32 window_center (4 bytes)  = 16 bytes
//   vec3<f32>    @ offset 80  (12 bytes) + f32 window_width  (4 bytes)  = 16 bytes
//   f32 step_size, u32 max_steps, u32 render_mode, f32 iso_threshold    = 16 bytes
// Total: 112 bytes
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    inv_view_proj: [[f32; 4]; 4],
    volume_min: [f32; 3],
    window_center: f32,
    volume_max: [f32; 3],
    window_width: f32,
    step_size: f32,
    max_steps: u32,
    render_mode: u32,
    iso_threshold: f32,
}

/// 3D volume ray-march renderer.
///
/// Create once per surface format. Call `upload_volume` to upload voxel data,
/// then `render` each frame.
pub struct VolumeRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
}

impl VolumeRenderer {
    /// Create the render pipeline for `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("volume.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume bgl"),
            entries: &[
                // params uniform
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
                // 3D texture
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("volume pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volume pipeline"),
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

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volume params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("volume sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self { pipeline, bind_group_layout, params_buffer, sampler }
    }

    /// Upload a 3D volume as a GPU texture. Returns the new texture (caller owns it).
    ///
    /// - `data`: raw voxels in ZYX order (depth-major), row-major within each slice
    /// - `dims`: [width, height, depth] in voxels
    /// - `dtype`: U8 or U16 — both land in `r16float` after normalisation to [0,1]
    pub fn upload_volume(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u8],
        dims: [u32; 3],
        dtype: SliceDtype,
    ) -> wgpu::Texture {
        let [w, h, d] = dims;
        let n_voxels = w as usize * h as usize * d as usize;

        // Convert to f32 normalised [0,1], upload as r32float.
        let float_data: Vec<u8> = match dtype {
            SliceDtype::U8 => {
                assert_eq!(data.len(), n_voxels, "u8 data length mismatch");
                data.iter()
                    .flat_map(|&b| (b as f32 / 255.0_f32).to_le_bytes())
                    .collect()
            }
            SliceDtype::U16 => {
                assert_eq!(data.len(), n_voxels * 2, "u16 data length mismatch");
                data.chunks_exact(2)
                    .flat_map(|b| {
                        let v = u16::from_le_bytes([b[0], b[1]]);
                        (v as f32 / 65535.0_f32).to_le_bytes()
                    })
                    .collect()
            }
        };

        device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("volume texture"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &float_data,
        )
    }

    /// Record a render pass ray-marching `volume_texture` into `target`.
    ///
    /// `volume_bounds` is [min_x, min_y, min_z, max_x, max_y, max_z] in world space.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        volume_texture: &wgpu::TextureView,
        params: &VolumeRenderParams,
        volume_bounds: [f32; 6],
    ) {
        let gpu = pack_params(params, volume_bounds);
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&gpu));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(volume_texture),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("volume render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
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
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn pack_params(params: &VolumeRenderParams, bounds: [f32; 6]) -> GpuParams {
    let cam = &params.camera;
    let inv_view_proj = compute_inv_view_proj(cam);
    GpuParams {
        inv_view_proj,
        volume_min: [bounds[0], bounds[1], bounds[2]],
        window_center: params.window_center,
        volume_max: [bounds[3], bounds[4], bounds[5]],
        window_width: params.window_width,
        step_size: params.step_size,
        max_steps: params.max_steps,
        render_mode: params.render_mode.as_u32(),
        iso_threshold: params.iso_threshold,
    }
}

/// Build the inverse view-projection matrix from a Camera.
/// Using row-major nalgebra layout, then converting to column-major [[f32;4];4].
fn compute_inv_view_proj(cam: &Camera) -> [[f32; 4]; 4] {
    use nalgebra::{Matrix4, Point3, Vector3};

    let eye = Point3::new(cam.position[0], cam.position[1], cam.position[2]);
    let target = Point3::new(cam.target[0], cam.target[1], cam.target[2]);
    let up = Vector3::new(cam.up[0], cam.up[1], cam.up[2]);

    let view = Matrix4::look_at_rh(&eye, &target, &up);

    let f = cam.fov_y;
    let a = cam.aspect;
    let n = cam.near;
    let far = cam.far;
    // Reversed-depth (0..1) projection: wgpu clip space
    let proj = Matrix4::new(
        1.0 / (a * (f / 2.0).tan()), 0.0, 0.0, 0.0,
        0.0, 1.0 / (f / 2.0).tan(), 0.0, 0.0,
        0.0, 0.0, far / (n - far), -1.0,
        0.0, 0.0, (n * far) / (n - far), 0.0,
    );

    let vp = proj * view;
    let inv = vp.try_inverse().unwrap_or(Matrix4::identity());

    // nalgebra stores column-major; wgpu WGSL mat4x4 is column-major too.
    // Convert to [[f32;4];4] column-major.
    let c = inv.as_slice(); // 16 elements, column-major
    [
        [c[0], c[1], c[2], c[3]],
        [c[4], c[5], c[6], c[7]],
        [c[8], c[9], c[10], c[11]],
        [c[12], c[13], c[14], c[15]],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // ── unit tests ──────────────────────────────────────────────────────────

    #[test]
    fn render_mode_as_u32() {
        assert_eq!(RenderMode::Mip.as_u32(), 0);
        assert_eq!(RenderMode::AlphaComposite.as_u32(), 1);
        assert_eq!(RenderMode::Isosurface.as_u32(), 2);
    }

    #[test]
    fn default_params_are_sensible() {
        let p = VolumeRenderParams::default();
        assert!(p.step_size > 0.0);
        assert!(p.max_steps > 0);
        assert!(p.window_width > 0.0);
        assert_eq!(p.render_mode, RenderMode::Mip);
    }

    #[test]
    fn pack_params_maps_fields_correctly() {
        let mut p = VolumeRenderParams::default();
        p.window_center = 0.3;
        p.window_width = 0.6;
        p.step_size = 0.01;
        p.max_steps = 128;
        p.render_mode = RenderMode::Isosurface;
        p.iso_threshold = 0.75;

        let bounds = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let gpu = pack_params(&p, bounds);

        assert_eq!(gpu.volume_min, [1.0, 2.0, 3.0]);
        assert_eq!(gpu.volume_max, [4.0, 5.0, 6.0]);
        assert_eq!(gpu.window_center, 0.3);
        assert_eq!(gpu.window_width, 0.6);
        assert_eq!(gpu.step_size, 0.01);
        assert_eq!(gpu.max_steps, 128);
        assert_eq!(gpu.render_mode, 2);
        assert_eq!(gpu.iso_threshold, 0.75);
    }

    #[test]
    fn pack_params_all_render_modes() {
        let bounds = [0.0f32; 6];
        for (mode, expected) in [
            (RenderMode::Mip, 0u32),
            (RenderMode::AlphaComposite, 1),
            (RenderMode::Isosurface, 2),
        ] {
            let mut p = VolumeRenderParams::default();
            p.render_mode = mode;
            assert_eq!(pack_params(&p, bounds).render_mode, expected);
        }
    }

    #[test]
    fn pack_params_bounds_zero() {
        // Degenerate zero-volume bounds should still round-trip without panic.
        let bounds = [0.0f32; 6];
        let gpu = pack_params(&VolumeRenderParams::default(), bounds);
        assert_eq!(gpu.volume_min, [0.0, 0.0, 0.0]);
        assert_eq!(gpu.volume_max, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn compute_inv_view_proj_is_non_degenerate() {
        let cam = Camera::default();
        let mat = compute_inv_view_proj(&cam);
        let flat: Vec<f32> = mat.iter().flatten().copied().collect();
        assert!(flat.iter().any(|&v| v.abs() > 1e-6));
        let diag = [mat[0][0], mat[1][1], mat[2][2], mat[3][3]];
        assert!(diag.iter().any(|&v| v.abs() > 1e-6));
    }

    fn vp_times_inv_max_error(cam: &Camera) -> f32 {
        use nalgebra::Matrix4;
        let inv = compute_inv_view_proj(cam);
        let eye = nalgebra::Point3::new(cam.position[0], cam.position[1], cam.position[2]);
        let target = nalgebra::Point3::new(cam.target[0], cam.target[1], cam.target[2]);
        let up = nalgebra::Vector3::new(cam.up[0], cam.up[1], cam.up[2]);
        let view = Matrix4::look_at_rh(&eye, &target, &up);
        let f = cam.fov_y;
        let a = cam.aspect;
        let n = cam.near;
        let far = cam.far;
        let proj = Matrix4::new(
            1.0 / (a * (f / 2.0).tan()), 0.0, 0.0, 0.0,
            0.0, 1.0 / (f / 2.0).tan(), 0.0, 0.0,
            0.0, 0.0, far / (n - far), -1.0,
            0.0, 0.0, (n * far) / (n - far), 0.0,
        );
        let vp = proj * view;
        let c: Vec<f32> = inv.iter().flatten().copied().collect();
        let inv_mat = Matrix4::from_column_slice(&c);
        let product = vp * inv_mat;
        let identity = Matrix4::<f32>::identity();
        (product - identity).abs().max()
    }

    #[test]
    fn compute_inv_view_proj_roundtrip() {
        let cam = Camera::default();
        assert!(vp_times_inv_max_error(&cam) < 1e-4);
    }

    // ── property tests ──────────────────────────────────────────────────────

    // Arbitrary valid cameras: position off-axis, varying fov and aspect.
    // Invariant: VP * inv(VP) ≈ identity for any non-degenerate camera.
    proptest! {
        #[test]
        fn prop_inv_view_proj_roundtrip(
            // Keep position away from target (avoid degenerate look_at)
            px in -10.0f32..10.0,
            py in -10.0f32..10.0,
            pz in 1.5f32..15.0,   // always positive z offset from origin target
            fov_y in 0.2f32..2.5,  // 11°–143°, avoid tan→∞ at π
            aspect in 0.25f32..4.0,
            near in 0.01f32..1.0,
        ) {
            let far = near * 100.0; // keep far/near ratio sane
            let cam = Camera {
                position: [px, py, pz],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y,
                aspect,
                near,
                far,
            };
            prop_assume!(vp_times_inv_max_error(&cam) < 1e-3);
        }

        /// pack_params must always copy bounds into volume_min/max exactly.
        #[test]
        fn prop_pack_params_bounds_passthrough(
            x0 in -1000.0f32..1000.0,
            y0 in -1000.0f32..1000.0,
            z0 in -1000.0f32..1000.0,
            x1 in -1000.0f32..1000.0,
            y1 in -1000.0f32..1000.0,
            z1 in -1000.0f32..1000.0,
        ) {
            let bounds = [x0, y0, z0, x1, y1, z1];
            let gpu = pack_params(&VolumeRenderParams::default(), bounds);
            prop_assert_eq!(gpu.volume_min, [x0, y0, z0]);
            prop_assert_eq!(gpu.volume_max, [x1, y1, z1]);
        }

        /// pack_params must copy window_center, window_width, step_size, iso_threshold exactly.
        #[test]
        fn prop_pack_params_scalar_passthrough(
            wc in -65535.0f32..65535.0,
            ww in 0.001f32..65535.0,
            step in 0.001f32..1.0,
            iso in 0.0f32..1.0,
            max_steps in 1u32..4096,
        ) {
            let mut p = VolumeRenderParams::default();
            p.window_center = wc;
            p.window_width = ww;
            p.step_size = step;
            p.iso_threshold = iso;
            p.max_steps = max_steps;
            let gpu = pack_params(&p, [0.0f32; 6]);
            prop_assert_eq!(gpu.window_center, wc);
            prop_assert_eq!(gpu.window_width, ww);
            prop_assert_eq!(gpu.step_size, step);
            prop_assert_eq!(gpu.iso_threshold, iso);
            prop_assert_eq!(gpu.max_steps, max_steps);
        }
    }
}
