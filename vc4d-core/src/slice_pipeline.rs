/// Full slice extraction + rendering pipeline.
/// Handles: chunk fetching, assembly, interpolation, window/level, compositing.
use std::sync::Arc;

use crate::chunk::{ChunkData, ChunkKey, ChunkStore};
use crate::error::{Result, Vc4dError};
use crate::volume::VolumeInfo;

/// Sampling method for slice extraction.
#[derive(Clone, Debug)]
pub enum SampleMethod {
    Nearest,
    Bilinear,
}

/// Parameters for slice rendering.
pub struct SliceParams {
    pub z: u64,
    pub level: u8,
    pub window_center: f32,
    pub window_width: f32,
    pub colormap: Option<String>,
    pub sample_method: SampleMethod,
}

/// A rendered 2D slice ready for display.
pub struct RenderedSlice {
    /// RGBA8 pixels, row-major.
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Actual pyramid level used.
    pub level: u8,
    pub z: u64,
}

/// Full slice extraction + rendering pipeline.
pub struct SlicePipeline {
    store: Box<dyn ChunkStore>,
    volume_info: VolumeInfo,
}

impl SlicePipeline {
    pub fn new(store: Box<dyn ChunkStore>, info: VolumeInfo) -> Self {
        Self { store, volume_info: info }
    }

    /// Render a complete slice. Fetches all necessary chunks, assembles,
    /// applies window/level, returns RGBA pixels.
    pub fn render_slice(&self, params: &SliceParams) -> Result<RenderedSlice> {
        let (raw, width, height) = self.extract_raw_slice(params.z, params.level)?;
        let pixels = apply_window_level_colormap(
            &raw,
            &self.volume_info.dtype,
            params.window_center,
            params.window_width,
            params.colormap.as_deref(),
        );
        Ok(RenderedSlice { pixels, width, height, level: params.level, z: params.z })
    }

    /// Render with progressive quality — starts at the coarsest available level,
    /// then refines toward the requested level, calling `on_update` each step.
    pub fn render_progressive(
        &self,
        params: &SliceParams,
        mut on_update: impl FnMut(&RenderedSlice),
    ) -> Result<()> {
        let max_level = self.volume_info.num_levels.saturating_sub(1);
        let start_level = max_level;
        let end_level = params.level.min(max_level);

        // Coarsest first, then refine.
        let levels: Vec<u8> = if start_level >= end_level {
            (end_level..=start_level).rev().collect()
        } else {
            vec![end_level]
        };

        for level in levels {
            // Map z from the requested level's coordinate space to this level.
            let scale = 1u64 << (level.saturating_sub(params.level));
            let level_z = if level >= params.level {
                params.z / scale.max(1)
            } else {
                // finer than requested: shouldn't happen given clamping above
                params.z
            };
            // Clamp z to valid range for this level.
            let level_shape = self.volume_info.shape[0] >> level;
            let level_z = level_z.min(level_shape.saturating_sub(1));

            let coarse_params = SliceParams {
                z: level_z,
                level,
                window_center: params.window_center,
                window_width: params.window_width,
                colormap: params.colormap.clone(),
                sample_method: SampleMethod::Nearest,
            };
            let slice = self.render_slice(&coarse_params)?;
            on_update(&slice);
        }

        Ok(())
    }

    /// Extract raw voxel data for a slice (no rendering, just assembly).
    ///
    /// Returns `(bytes, width, height)` where bytes are the raw voxels
    /// (one element per pixel, element_size bytes each).
    pub fn extract_raw_slice(&self, z: u64, level: u8) -> Result<(Vec<u8>, u32, u32)> {
        let info = &self.volume_info;
        let cs = info.chunk_shape; // [chunk_z, chunk_y, chunk_x]

        // Shape of the volume at this pyramid level.
        let scale = 1u64 << level;
        let vol_z = info.shape[0].div_ceil(scale);
        let vol_y = info.shape[1].div_ceil(scale);
        let vol_x = info.shape[2].div_ceil(scale);

        if z >= vol_z {
            return Err(Vc4dError::InvalidCoordinates(format!(
                "z={z} out of range for level={level} (max {})",
                vol_z.saturating_sub(1)
            )));
        }

        let width = vol_x as u32;
        let height = vol_y as u32;

        // Which chunk z-index contains this z-slice?
        let chunk_z_idx = (z / cs[0] as u64) as u32;
        let local_z = (z % cs[0] as u64) as u32;

        // Number of chunks along y and x.
        let num_chunks_y = (vol_y as u32).div_ceil(cs[1]);
        let num_chunks_x = (vol_x as u32).div_ceil(cs[2]);

        let element_size = element_size_for_dtype(&info.dtype);
        let mut output = vec![0u8; width as usize * height as usize * element_size];

        for cy in 0..num_chunks_y {
            for cx in 0..num_chunks_x {
                let key = ChunkKey { level, z: chunk_z_idx, y: cy, x: cx };
                let chunk = self.store.get(key).ok_or(Vc4dError::ChunkNotFound {
                    level,
                    z: chunk_z_idx,
                    y: cy,
                    x: cx,
                })?;

                copy_z_plane_into(
                    &chunk,
                    local_z,
                    cy,
                    cx,
                    cs,
                    width,
                    height,
                    element_size,
                    &mut output,
                );
            }
        }

        Ok((output, width, height))
    }
}

/// Copy a z-plane from a chunk into the output image buffer.
fn copy_z_plane_into(
    chunk: &Arc<ChunkData>,
    local_z: u32,
    chunk_y: u32,
    chunk_x: u32,
    chunk_shape: [u32; 3], // nominal chunk size from VolumeInfo
    img_width: u32,
    img_height: u32,
    element_size: usize,
    output: &mut [u8],
) {
    let ch = chunk.shape[1]; // actual chunk height (may be smaller at edges)
    let cw = chunk.shape[2]; // actual chunk width
    let cz = chunk.shape[0];

    if local_z >= cz {
        return; // z-plane not in this chunk (edge chunk with fewer z-slices)
    }

    let out_y_base = chunk_y * chunk_shape[1];
    let out_x_base = chunk_x * chunk_shape[2];

    // Stride of one z-plane within the chunk.
    let plane_stride = (ch * cw) as usize * element_size;
    let row_stride = cw as usize * element_size;
    let plane_start = local_z as usize * plane_stride;

    for row in 0..ch {
        let out_y = out_y_base + row;
        if out_y >= img_height {
            break;
        }
        for col in 0..cw {
            let out_x = out_x_base + col;
            if out_x >= img_width {
                break;
            }
            let src_offset = plane_start + row as usize * row_stride + col as usize * element_size;
            let dst_offset =
                (out_y as usize * img_width as usize + out_x as usize) * element_size;

            if src_offset + element_size <= chunk.bytes.len()
                && dst_offset + element_size <= output.len()
            {
                output[dst_offset..dst_offset + element_size]
                    .copy_from_slice(&chunk.bytes[src_offset..src_offset + element_size]);
            }
        }
    }
}

/// Returns the number of bytes per voxel for a dtype string.
fn element_size_for_dtype(dtype: &str) -> usize {
    match dtype {
        "uint8" | "int8" => 1,
        "uint16" | "int16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "float64" | "uint64" | "int64" => 8,
        _ => 1,
    }
}

/// Apply window/level normalisation and optional colormap, producing RGBA8 output.
///
/// Formula: `t = clamp((raw - center + width/2) / width, 0, 1)`
fn apply_window_level_colormap(
    raw: &[u8],
    dtype: &str,
    center: f32,
    width: f32,
    colormap: Option<&str>,
) -> Vec<u8> {
    let element_size = element_size_for_dtype(dtype);
    let n_pixels = raw.len() / element_size;
    let mut rgba = vec![0u8; n_pixels * 4];

    let half_width = width * 0.5;
    let inv_width = if width.abs() < f32::EPSILON { 1.0 } else { 1.0 / width };

    for i in 0..n_pixels {
        let raw_val = read_as_f32(raw, i, element_size, dtype);
        let t = ((raw_val - center + half_width) * inv_width).clamp(0.0, 1.0);
        let [r, g, b] = apply_colormap(t, colormap);
        rgba[i * 4] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = 255;
    }

    rgba
}

/// Read a single voxel from the raw byte buffer as f32.
#[inline(always)]
fn read_as_f32(raw: &[u8], idx: usize, element_size: usize, dtype: &str) -> f32 {
    let offset = idx * element_size;
    if offset + element_size > raw.len() {
        return 0.0;
    }
    let bytes = &raw[offset..offset + element_size];
    match dtype {
        "uint8" => bytes[0] as f32,
        "int8" => bytes[0] as i8 as f32,
        "uint16" => u16::from_le_bytes([bytes[0], bytes[1]]) as f32,
        "int16" => i16::from_le_bytes([bytes[0], bytes[1]]) as f32,
        "uint32" => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        "int32" => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        "float32" => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => bytes[0] as f32,
    }
}

/// Map a normalized value t in [0, 1] to an RGB triplet using the named colormap.
/// Falls back to grayscale when colormap is None or unrecognised.
#[inline(always)]
fn apply_colormap(t: f32, colormap: Option<&str>) -> [u8; 3] {
    match colormap {
        None | Some("gray") | Some("grayscale") => {
            let v = (t * 255.0).round() as u8;
            [v, v, v]
        }
        Some("viridis") => viridis(t),
        Some("hot") => hot(t),
        Some("jet") => jet(t),
        _ => {
            let v = (t * 255.0).round() as u8;
            [v, v, v]
        }
    }
}

/// Approximate Viridis colormap (sampled control points).
fn viridis(t: f32) -> [u8; 3] {
    // Control points sampled from the official matplotlib viridis table.
    const POINTS: &[[f32; 3]] = &[
        [0.267, 0.005, 0.329],
        [0.283, 0.141, 0.458],
        [0.253, 0.265, 0.530],
        [0.207, 0.372, 0.553],
        [0.164, 0.471, 0.558],
        [0.128, 0.567, 0.551],
        [0.135, 0.659, 0.518],
        [0.267, 0.749, 0.441],
        [0.478, 0.821, 0.318],
        [0.741, 0.873, 0.150],
        [0.993, 0.906, 0.144],
    ];
    lerp_colormap(t, POINTS)
}

/// Hot colormap: black → red → yellow → white.
fn hot(t: f32) -> [u8; 3] {
    const POINTS: &[[f32; 3]] = &[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ];
    lerp_colormap(t, POINTS)
}

/// Jet colormap.
fn jet(t: f32) -> [u8; 3] {
    const POINTS: &[[f32; 3]] = &[
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 1.0, 0.5],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ];
    lerp_colormap(t, POINTS)
}

/// Linearly interpolate a colormap defined by equally-spaced control points.
fn lerp_colormap(t: f32, points: &[[f32; 3]]) -> [u8; 3] {
    let n = points.len();
    if n == 0 {
        return [0, 0, 0];
    }
    if n == 1 {
        return float_rgb_to_u8(points[0]);
    }
    let scaled = t.clamp(0.0, 1.0) * (n - 1) as f32;
    let lo = scaled.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = scaled - lo as f32;
    let r = points[lo][0] + frac * (points[hi][0] - points[lo][0]);
    let g = points[lo][1] + frac * (points[hi][1] - points[lo][1]);
    let b = points[lo][2] + frac * (points[hi][2] - points[lo][2]);
    float_rgb_to_u8([r, g, b])
}

#[inline(always)]
fn float_rgb_to_u8(rgb: [f32; 3]) -> [u8; 3] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{ChunkData, ChunkKey, MemoryChunkStore};
    use crate::volume::VolumeInfo;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// Build a VolumeInfo with single level, 4x4x4 volume, 4x4x4 chunks, uint8.
    fn make_info() -> VolumeInfo {
        VolumeInfo {
            id: "test".into(),
            name: "test".into(),
            shape: [4, 4, 4],
            chunk_shape: [4, 4, 4],
            num_levels: 1,
            voxel_size: 1.0,
            dtype: "uint8".into(),
        }
    }

    /// Build a single 4×4×4 chunk with voxel value = z*16 + y*4 + x.
    fn make_chunk_4x4x4() -> Arc<ChunkData> {
        let mut bytes = vec![0u8; 64];
        for z in 0usize..4 {
            for y in 0usize..4 {
                for x in 0usize..4 {
                    bytes[z * 16 + y * 4 + x] = (z * 16 + y * 4 + x) as u8;
                }
            }
        }
        Arc::new(ChunkData { bytes, shape: [4, 4, 4], element_size: 1 })
    }

    fn make_store(chunk: Arc<ChunkData>) -> MemoryChunkStore {
        let mut map = HashMap::new();
        map.insert(ChunkKey { level: 0, z: 0, y: 0, x: 0 }, chunk);
        MemoryChunkStore::from_map(map)
    }

    #[test]
    fn extract_raw_slice_correct_dimensions() {
        let info = make_info();
        let store = make_store(make_chunk_4x4x4());
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let (raw, w, h) = pipeline.extract_raw_slice(0, 0).unwrap();
        assert_eq!(w, 4);
        assert_eq!(h, 4);
        assert_eq!(raw.len(), 16);
    }

    #[test]
    fn extract_raw_slice_correct_values() {
        let info = make_info();
        let store = make_store(make_chunk_4x4x4());
        let pipeline = SlicePipeline::new(Box::new(store), info);

        // z=0 plane: voxel[0][y][x] = y*4 + x
        let (raw, _w, _h) = pipeline.extract_raw_slice(0, 0).unwrap();
        for y in 0usize..4 {
            for x in 0usize..4 {
                assert_eq!(raw[y * 4 + x], (y * 4 + x) as u8, "y={y} x={x}");
            }
        }

        // z=2 plane: voxel[2][y][x] = 32 + y*4 + x
        let (raw2, _w, _h) = pipeline.extract_raw_slice(2, 0).unwrap();
        for y in 0usize..4 {
            for x in 0usize..4 {
                assert_eq!(raw2[y * 4 + x], (32 + y * 4 + x) as u8, "y={y} x={x}");
            }
        }
    }

    #[test]
    fn extract_raw_slice_z_out_of_range_errors() {
        let info = make_info();
        let store = make_store(make_chunk_4x4x4());
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let result = pipeline.extract_raw_slice(4, 0);
        assert!(result.is_err());
    }

    #[test]
    fn render_slice_pixel_count() {
        let info = make_info();
        let store = make_store(make_chunk_4x4x4());
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };
        let slice = pipeline.render_slice(&params).unwrap();
        assert_eq!(slice.width, 4);
        assert_eq!(slice.height, 4);
        assert_eq!(slice.pixels.len(), 4 * 4 * 4); // RGBA
        assert_eq!(slice.level, 0);
        assert_eq!(slice.z, 0);
    }

    #[test]
    fn render_slice_window_level_values() {
        // 4×4×4 chunk where z=0 plane has all voxels = 128 (midpoint).
        let mut bytes = vec![0u8; 64];
        for y in 0usize..4 {
            for x in 0usize..4 {
                bytes[y * 4 + x] = 128;
            }
        }
        let chunk = Arc::new(ChunkData { bytes, shape: [4, 4, 4], element_size: 1 });
        let store = make_store(chunk);
        let info = make_info();
        let pipeline = SlicePipeline::new(Box::new(store), info);

        // window_center=128, window_width=256 → t = (128 - 128 + 128) / 256 = 0.5
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };
        let slice = pipeline.render_slice(&params).unwrap();

        // Expected grayscale: round(0.5 * 255) = 128
        let expected_gray = (0.5f32 * 255.0).round() as u8;
        for i in 0..16 {
            assert_eq!(slice.pixels[i * 4], expected_gray, "pixel {i} R");
            assert_eq!(slice.pixels[i * 4 + 1], expected_gray, "pixel {i} G");
            assert_eq!(slice.pixels[i * 4 + 2], expected_gray, "pixel {i} B");
            assert_eq!(slice.pixels[i * 4 + 3], 255, "pixel {i} A");
        }
    }

    #[test]
    fn render_slice_window_level_clamp_min() {
        // All voxels = 0; with center=128, width=256 → t=0 → gray=0.
        let bytes = vec![0u8; 64];
        let chunk = Arc::new(ChunkData { bytes, shape: [4, 4, 4], element_size: 1 });
        let store = make_store(chunk);
        let info = make_info();
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };
        let slice = pipeline.render_slice(&params).unwrap();
        for i in 0..16 {
            assert_eq!(slice.pixels[i * 4], 0, "pixel {i}");
        }
    }

    #[test]
    fn render_slice_window_level_clamp_max() {
        // All voxels = 255; with center=128, width=256 → t=1 → gray=255.
        let bytes = vec![255u8; 64];
        let chunk = Arc::new(ChunkData { bytes, shape: [4, 4, 4], element_size: 1 });
        let store = make_store(chunk);
        let info = make_info();
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };
        let slice = pipeline.render_slice(&params).unwrap();
        for i in 0..16 {
            assert!(slice.pixels[i * 4] >= 254, "pixel {i}: expected >=254, got {}", slice.pixels[i * 4]);
        }
    }

    #[test]
    fn render_progressive_calls_multiple_times() {
        // Multi-level volume: 4×4×4 at level 0, conceptually 2×2×2 at level 1.
        // We need a chunk for each level that will be requested.
        let chunk0 = make_chunk_4x4x4();

        // Level 1 chunk: 2×2×2 volume, single chunk.
        let bytes1 = vec![100u8; 8];
        let chunk1 = Arc::new(ChunkData { bytes: bytes1, shape: [2, 2, 2], element_size: 1 });

        let mut map = HashMap::new();
        map.insert(ChunkKey { level: 0, z: 0, y: 0, x: 0 }, chunk0);
        map.insert(ChunkKey { level: 1, z: 0, y: 0, x: 0 }, chunk1);
        let store = MemoryChunkStore::from_map(map);

        let info = VolumeInfo {
            id: "test".into(),
            name: "test".into(),
            shape: [4, 4, 4],
            chunk_shape: [4, 4, 4],
            num_levels: 2, // 2 levels
            voxel_size: 1.0,
            dtype: "uint8".into(),
        };

        let pipeline = SlicePipeline::new(Box::new(store), info);
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };

        let mut call_count = 0usize;
        pipeline
            .render_progressive(&params, |_slice| {
                call_count += 1;
            })
            .unwrap();

        // Should be called at least twice (once per level: coarse → fine).
        assert!(call_count >= 2, "expected >= 2 progressive updates, got {call_count}");
    }

    #[test]
    fn render_progressive_single_level_calls_once() {
        let info = make_info(); // num_levels = 1
        let store = make_store(make_chunk_4x4x4());
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let params = SliceParams {
            z: 0,
            level: 0,
            window_center: 128.0,
            window_width: 256.0,
            colormap: None,
            sample_method: SampleMethod::Nearest,
        };
        let mut count = 0;
        pipeline.render_progressive(&params, |_| count += 1).unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn colormap_grayscale_identity() {
        // Gray colormap: t=0 → 0, t=1 → 255, t=0.5 → 128.
        assert_eq!(apply_colormap(0.0, None), [0, 0, 0]);
        assert_eq!(apply_colormap(1.0, None), [255, 255, 255]);
        let mid = apply_colormap(0.5, None);
        assert_eq!(mid[0], mid[1]);
        assert_eq!(mid[1], mid[2]);
    }

    #[test]
    fn colormap_viridis_endpoints() {
        let lo = apply_colormap(0.0, Some("viridis"));
        let hi = apply_colormap(1.0, Some("viridis"));
        // Viridis goes from dark purple to yellow — they should differ.
        assert_ne!(lo, hi);
    }

    #[test]
    fn window_level_formula_correct() {
        // Manually verify: raw=200, center=150, width=100
        // t = (200 - 150 + 50) / 100 = 100/100 = 1.0 → gray=255
        let raw = [200u8];
        let rgba = apply_window_level_colormap(&raw, "uint8", 150.0, 100.0, None);
        assert_eq!(rgba[0], 255);

        // raw=100, center=150, width=100 → t = (100 - 150 + 50) / 100 = 0 → gray=0
        let raw2 = [100u8];
        let rgba2 = apply_window_level_colormap(&raw2, "uint8", 150.0, 100.0, None);
        assert_eq!(rgba2[0], 0);

        // raw=150, center=150, width=100 → t = 50/100 = 0.5 → gray=128
        let raw3 = [150u8];
        let rgba3 = apply_window_level_colormap(&raw3, "uint8", 150.0, 100.0, None);
        let expected = (0.5f32 * 255.0).round() as u8;
        assert_eq!(rgba3[0], expected);
    }

    #[test]
    fn multi_chunk_assembly() {
        // 2×2 layout of 4×4×4 chunks → 8×8 image at a given z.
        // chunk (y=0, x=0): all zeros; chunk (y=0, x=1): all 255.
        // chunk (y=1, x=0): all 128; chunk (y=1, x=1): all 64.
        let mk = |v: u8| Arc::new(ChunkData { bytes: vec![v; 64], shape: [4, 4, 4], element_size: 1 });
        let mut map = HashMap::new();
        map.insert(ChunkKey { level: 0, z: 0, y: 0, x: 0 }, mk(0));
        map.insert(ChunkKey { level: 0, z: 0, y: 0, x: 1 }, mk(255));
        map.insert(ChunkKey { level: 0, z: 0, y: 1, x: 0 }, mk(128));
        map.insert(ChunkKey { level: 0, z: 0, y: 1, x: 1 }, mk(64));
        let store = MemoryChunkStore::from_map(map);

        let info = VolumeInfo {
            id: "test".into(),
            name: "test".into(),
            shape: [4, 8, 8], // 2 chunks per y and x axis
            chunk_shape: [4, 4, 4],
            num_levels: 1,
            voxel_size: 1.0,
            dtype: "uint8".into(),
        };
        let pipeline = SlicePipeline::new(Box::new(store), info);
        let (raw, w, h) = pipeline.extract_raw_slice(0, 0).unwrap();
        assert_eq!(w, 8);
        assert_eq!(h, 8);

        // Top-left 4×4 = 0.
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(raw[y * 8 + x], 0, "top-left y={y} x={x}");
            }
        }
        // Top-right 4×4 = 255.
        for y in 0..4 {
            for x in 4..8 {
                assert_eq!(raw[y * 8 + x], 255, "top-right y={y} x={x}");
            }
        }
        // Bottom-left = 128.
        for y in 4..8 {
            for x in 0..4 {
                assert_eq!(raw[y * 8 + x], 128, "bottom-left y={y} x={x}");
            }
        }
        // Bottom-right = 64.
        for y in 4..8 {
            for x in 4..8 {
                assert_eq!(raw[y * 8 + x], 64, "bottom-right y={y} x={x}");
            }
        }
    }
}
