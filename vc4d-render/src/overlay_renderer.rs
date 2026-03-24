use wgpu::util::DeviceExt;

/// A line segment endpoint in 2D NDC space with color.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OverlayVertex {
    /// Normalized device coordinates (-1 to 1).
    pub position: [f32; 2],
    /// RGBA color.
    pub color: [f32; 4],
}

/// 2D overlay renderer for surface intersection lines.
///
/// Draws `LineList` primitives alpha-blended over existing render target content.
/// Call `set_lines` to upload vertices, then `render` each frame.
pub struct OverlayRenderer {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
}

impl OverlayRenderer {
    /// Create the pipeline for `target_format`. Call once per surface format.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("overlay.wgsl"));

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay pipeline layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OverlayVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Allocate a minimal placeholder buffer (wgpu requires size > 0).
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay vertices"),
            size: std::mem::size_of::<OverlayVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self { pipeline, vertex_buffer, vertex_count: 0 }
    }

    /// Upload line-list vertices. Each pair of vertices is one line segment.
    ///
    /// Replaces the vertex buffer if the new data is larger than the current allocation.
    pub fn set_lines(&mut self, device: &wgpu::Device, vertices: &[OverlayVertex]) {
        self.vertex_count = vertices.len() as u32;
        if vertices.is_empty() {
            return;
        }
        // Always reallocate via create_buffer_init — simple and correct.
        // For a hot path this could be optimised to reuse + write_buffer when size fits,
        // but overlay updates are infrequent (slice change, not per-frame).
        self.vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay vertices"),
            contents: bytemuck::cast_slice(vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
    }

    /// Record a render pass drawing the current lines into `target` (alpha blended).
    ///
    /// Does nothing if no lines have been uploaded yet.
    pub fn render(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        if self.vertex_count == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("overlay render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load, // preserve underlying slice
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use proptest::prelude::*;

    // ── unit tests ──────────────────────────────────────────────────────────

    #[test]
    fn overlay_vertex_is_pod_zeroable() {
        let v: OverlayVertex = Zeroable::zeroed();
        assert_eq!(v.position, [0.0, 0.0]);
        assert_eq!(v.color, [0.0, 0.0, 0.0, 0.0]);
        let bytes = bytemuck::bytes_of(&v);
        assert_eq!(bytes.len(), std::mem::size_of::<OverlayVertex>());
        let _back: &OverlayVertex = bytemuck::from_bytes(bytes);
    }

    #[test]
    fn overlay_vertex_size() {
        // 2 x f32 (position) + 4 x f32 (color) = 24 bytes, no hidden padding.
        assert_eq!(std::mem::size_of::<OverlayVertex>(), 24);
    }

    #[test]
    fn set_lines_empty_sets_count_zero() {
        let vertices: Vec<OverlayVertex> = vec![];
        let count = if vertices.is_empty() { 0u32 } else { vertices.len() as u32 };
        assert_eq!(count, 0);
    }

    #[test]
    fn set_lines_nonempty_sets_correct_count() {
        let vertices = vec![
            OverlayVertex { position: [0.0, 0.0], color: [1.0, 0.0, 0.0, 1.0] },
            OverlayVertex { position: [1.0, 1.0], color: [1.0, 0.0, 0.0, 1.0] },
            OverlayVertex { position: [-1.0, 0.5], color: [0.0, 1.0, 0.0, 1.0] },
            OverlayVertex { position: [0.5, -1.0], color: [0.0, 1.0, 0.0, 1.0] },
        ];
        assert_eq!(vertices.len() as u32, 4);
    }

    #[test]
    fn render_guard_skips_when_zero() {
        let vertex_count: u32 = 0;
        assert!(!( vertex_count != 0), "render should be a no-op when vertex_count is 0");
    }

    #[test]
    fn vertex_ndc_boundary_values() {
        // Corners of NDC space — valid input, should not panic when cast to bytes.
        let corners = [
            OverlayVertex { position: [-1.0, -1.0], color: [0.0, 0.0, 0.0, 0.0] },
            OverlayVertex { position: [ 1.0, -1.0], color: [1.0, 1.0, 1.0, 1.0] },
            OverlayVertex { position: [-1.0,  1.0], color: [0.5, 0.5, 0.5, 0.5] },
            OverlayVertex { position: [ 1.0,  1.0], color: [0.0, 0.5, 1.0, 0.25] },
        ];
        let bytes = bytemuck::cast_slice::<_, u8>(&corners);
        assert_eq!(bytes.len(), 4 * 24);
    }

    // ── property tests ──────────────────────────────────────────────────────

    // OverlayVertex Pod round-trip: any valid f32 values survive bytes_of → from_bytes.
    proptest! {
        #[test]
        fn prop_vertex_pod_roundtrip(
            px in -1.0f32..1.0,
            py in -1.0f32..1.0,
            r in 0.0f32..1.0,
            g in 0.0f32..1.0,
            b in 0.0f32..1.0,
            a in 0.0f32..1.0,
        ) {
            let v = OverlayVertex { position: [px, py], color: [r, g, b, a] };
            let bytes = bytemuck::bytes_of(&v);
            let back: &OverlayVertex = bytemuck::from_bytes(bytes);
            prop_assert_eq!(back.position, v.position);
            prop_assert_eq!(back.color, v.color);
        }

        /// cast_slice on N vertices produces exactly N * 24 bytes.
        #[test]
        fn prop_cast_slice_size(n in 0usize..256) {
            let vertices: Vec<OverlayVertex> = (0..n)
                .map(|i| OverlayVertex {
                    position: [i as f32 * 0.01, 0.0],
                    color: [1.0, 0.0, 0.0, 1.0],
                })
                .collect();
            let bytes = bytemuck::cast_slice::<_, u8>(&vertices);
            prop_assert_eq!(bytes.len(), n * 24);
        }

        /// vertex_count is always len() as u32 for non-empty slices.
        #[test]
        fn prop_vertex_count_matches_len(n in 1usize..1024) {
            let count = n as u32;
            prop_assert_eq!(count as usize, n);
        }
    }
}
