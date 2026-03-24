//! Server-side rendering — produces PNG images from volume chunks and surfaces.
//!
//! All rendering is CPU-based to avoid GPU dependency on the server. The
//! primary consumers are slow/headless clients and AI agents via MCP.
//!
//! Supported operations:
//! - Slice rendering: read a Z-plane from a volume, apply window/level + colormap
//! - Surface texture: read a surface grid and composite slices along normals
//! - Thumbnail: coarsest pyramid level, middle slice, default window/level

use std::io::Cursor;
use image::{GrayImage, ImageBuffer, Luma, Rgb, RgbImage};
use serde::Deserialize;
use vc4d_core::chunk::{ChunkData, ChunkKey, ChunkStore};

use crate::{db, error::ServerError, state::AppState};

// ── Public API types ──────────────────────────────────────────────────────

#[derive(Deserialize, Clone, Debug)]
pub struct SliceRenderParams {
    pub volume_id: String,
    /// Z index in the volume (at the specified pyramid level).
    pub z: u32,
    /// Pyramid level (0 = full resolution, higher = coarser).
    #[serde(default)]
    pub level: u8,
    /// Window center for intensity mapping (defaults to midpoint of dtype range).
    pub window_center: Option<f32>,
    /// Window width for intensity mapping (defaults to full dtype range).
    pub window_width: Option<f32>,
    /// Colormap name: "gray" | "hot" | "viridis" | "plasma". Defaults to "gray".
    #[serde(default = "default_colormap")]
    pub colormap: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SurfaceRenderParams {
    pub volume_id: String,
    pub segment_id: String,
    /// Number of slices to composite in front of the surface.
    #[serde(default = "default_layers")]
    pub layers_front: u32,
    /// Number of slices to composite behind the surface.
    #[serde(default = "default_layers")]
    pub layers_behind: u32,
    /// Composite method: "mean" | "max". Defaults to "mean".
    #[serde(default = "default_composite")]
    pub composite_method: String,
}

fn default_colormap() -> String {
    "gray".into()
}
fn default_layers() -> u32 {
    3
}
fn default_composite() -> String {
    "mean".into()
}

/// Colormaps — map a normalized [0,1] intensity to RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Colormap {
    Gray,
    Hot,
    Viridis,
    Plasma,
}

impl Colormap {
    pub fn from_str(s: &str) -> Self {
        match s {
            "hot"     => Self::Hot,
            "viridis" => Self::Viridis,
            "plasma"  => Self::Plasma,
            _         => Self::Gray,
        }
    }

    /// Map normalized intensity t ∈ [0,1] → RGB u8.
    #[inline(always)]
    pub fn apply(self, t: f32) -> [u8; 3] {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Gray => {
                let v = (t * 255.0).round() as u8;
                [v, v, v]
            }
            Self::Hot => {
                // black → red → yellow → white
                let r = (t * 3.0).clamp(0.0, 1.0);
                let g = (t * 3.0 - 1.0).clamp(0.0, 1.0);
                let b = (t * 3.0 - 2.0).clamp(0.0, 1.0);
                [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
            }
            Self::Viridis => {
                // Simplified viridis approximation: dark blue → green → yellow
                let r = (t * 2.0 - 0.5).clamp(0.0, 1.0);
                let g = (1.0 - (2.0 * t - 1.0).powi(2)).clamp(0.0, 1.0);
                let b = (1.0 - t * 1.5).clamp(0.0, 1.0);
                [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
            }
            Self::Plasma => {
                // Simplified plasma: dark purple → orange → yellow
                let r = (t * 1.5 + 0.1).clamp(0.0, 1.0);
                let g = (t * t * 0.8).clamp(0.0, 1.0);
                let b = (1.0 - t * 1.2).clamp(0.0, 1.0);
                [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
            }
        }
    }
}

// ── Window/level mapping ──────────────────────────────────────────────────

/// Map a raw voxel value to a normalized [0,1] intensity using window/level.
///
/// Values outside [center - width/2, center + width/2] clip to 0 or 1.
#[inline(always)]
pub fn window_level(value: f32, center: f32, width: f32) -> f32 {
    let half = width / 2.0;
    ((value - (center - half)) / width).clamp(0.0, 1.0)
}

/// Default window/level for common dtypes.
pub fn default_window(dtype: &str) -> (f32, f32) {
    match dtype {
        "uint8"  => (127.5, 255.0),
        "uint16" => (32767.5, 65535.0),
        "uint32" => (2147483647.5, 4294967295.0),
        "int8"   => (0.0, 255.0),
        "int16"  => (0.0, 65535.0),
        "float32" | "float64" => (0.5, 1.0),
        _ => (32767.5, 65535.0), // assume u16
    }
}

// ── Chunk → pixel conversion ──────────────────────────────────────────────

/// Extract a single Z-slice from a raw chunk as f32 intensities.
///
/// The chunk has shape (cz, cy, cx) and the slice is at `z_in_chunk`
/// within the chunk. Returns a flat Vec<f32> of length cy*cx.
pub fn extract_z_slice(chunk: &ChunkData, z_in_chunk: u32) -> Vec<f32> {
    let (cz, cy, cx) = (
        chunk.shape[0] as usize,
        chunk.shape[1] as usize,
        chunk.shape[2] as usize,
    );
    if z_in_chunk as usize >= cz {
        return vec![0.0; cy * cx];
    }

    let z = z_in_chunk as usize;
    let elem = chunk.element_size as usize;
    let mut out = vec![0.0f32; cy * cx];

    for y in 0..cy {
        for x in 0..cx {
            let flat = (z * cy * cx + y * cx + x) * elem;
            let raw_bytes = &chunk.bytes[flat..flat + elem];
            let v = bytes_to_f32(raw_bytes, elem);
            out[y * cx + x] = v;
        }
    }
    out
}

#[inline(always)]
fn bytes_to_f32(b: &[u8], elem: usize) -> f32 {
    match elem {
        1 => b[0] as f32,
        2 => u16::from_le_bytes([b[0], b[1]]) as f32,
        4 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        _ => 0.0,
    }
}

// ── PNG encoding ──────────────────────────────────────────────────────────

/// Encode a flat array of RGB pixels as PNG bytes.
pub fn encode_rgb_png(pixels: &[[u8; 3]], width: u32, height: u32) -> crate::error::Result<Vec<u8>> {
    let mut img = RgbImage::new(width, height);
    for (i, [r, g, b]) in pixels.iter().enumerate() {
        let x = (i as u32) % width;
        let y = (i as u32) / width;
        img.put_pixel(x, y, Rgb([*r, *g, *b]));
    }
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;
    Ok(buf.into_inner())
}

/// Encode a flat grayscale array as PNG bytes.
pub fn encode_gray_png(pixels: &[u8], width: u32, height: u32) -> crate::error::Result<Vec<u8>> {
    let img: GrayImage = ImageBuffer::from_fn(width, height, |x, y| {
        Luma([pixels[(y * width + x) as usize]])
    });
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| ServerError::Io(std::io::Error::new(std::io::ErrorKind::Other, e.to_string())))?;
    Ok(buf.into_inner())
}

// ── Core render functions ─────────────────────────────────────────────────

/// Render a single Z slice from a volume as a PNG.
///
/// Reads the chunk(s) covering slice `z` at pyramid `level`, assembles the
/// full-width row, applies window/level + colormap, returns PNG bytes.
pub fn render_slice(
    state: &AppState,
    params: &SliceRenderParams,
) -> crate::error::Result<Vec<u8>> {
    let (vol_path, dtype, shape, chunk_shape) = {
        let db = state.db.lock().unwrap();
        let v = db::get_volume(&db, &params.volume_id)?
            .ok_or_else(|| ServerError::VolumeNotFound(params.volume_id.clone()))?;
        (v.path, v.dtype, v.shape, v.chunk_shape)
    };

    let store = state.chunk_store(&params.volume_id, &vol_path)?;

    let (center, width) = match (params.window_center, params.window_width) {
        (Some(c), Some(w)) => (c, w),
        _ => default_window(&dtype),
    };
    let colormap = Colormap::from_str(&params.colormap);

    // Volume dims at this level (approximate: each level halves resolution).
    let scale = 1u32 << params.level;
    let vol_y = (shape[1] as u32).max(1) / scale.max(1);
    let vol_x = (shape[2] as u32).max(1) / scale.max(1);
    let cz = chunk_shape[0];
    let cy = chunk_shape[1];
    let cx = chunk_shape[2];

    // Which chunk row covers z?
    let chunk_z_idx = params.z / cz;
    let z_in_chunk  = params.z % cz;

    let img_h = vol_y;
    let img_w = vol_x;
    let mut pixels: Vec<[u8; 3]> = vec![[0, 0, 0]; (img_h * img_w) as usize];

    // Read one chunk row of tiles at (chunk_z_idx, chunk_y, chunk_x).
    let num_chunks_y = (vol_y + cy - 1) / cy;
    let num_chunks_x = (vol_x + cx - 1) / cx;

    for cy_idx in 0..num_chunks_y {
        for cx_idx in 0..num_chunks_x {
            let key = ChunkKey { level: params.level, z: chunk_z_idx, y: cy_idx, x: cx_idx };
            let chunk = match store.get(key) {
                Some(c) => c,
                None => continue, // missing chunk → leave black
            };

            let slice_data = extract_z_slice(&chunk, z_in_chunk);
            let tchunk_h = chunk.shape[1] as usize;
            let tchunk_w = chunk.shape[2] as usize;

            let dst_y0 = (cy_idx * cy) as usize;
            let dst_x0 = (cx_idx * cx) as usize;

            for ty in 0..tchunk_h {
                let dst_y = dst_y0 + ty;
                if dst_y >= img_h as usize { break; }
                for tx in 0..tchunk_w {
                    let dst_x = dst_x0 + tx;
                    if dst_x >= img_w as usize { break; }
                    let v = slice_data[ty * tchunk_w + tx];
                    let t = window_level(v, center, width);
                    pixels[dst_y * img_w as usize + dst_x] = colormap.apply(t);
                }
            }
        }
    }

    encode_rgb_png(&pixels, img_w, img_h)
}

/// Render a thumbnail: coarsest pyramid level, middle Z slice, default window/level.
pub fn render_thumbnail(
    state: &AppState,
    volume_id: &str,
) -> crate::error::Result<Vec<u8>> {
    let (_vol_path, _dtype, shape, num_levels) = {
        let db = state.db.lock().unwrap();
        let v = db::get_volume(&db, volume_id)?
            .ok_or_else(|| ServerError::VolumeNotFound(volume_id.into()))?;
        (v.path, v.dtype, v.shape, v.num_levels)
    };

    let coarsest_level = num_levels.saturating_sub(1) as u8;
    let scale = 1u32 << coarsest_level;
    let mid_z = (shape[0] as u32).max(1) / (scale.max(1) * 2);

    let params = SliceRenderParams {
        volume_id: volume_id.into(),
        z: mid_z,
        level: coarsest_level,
        window_center: None,
        window_width: None,
        colormap: "gray".into(),
    };

    render_slice(state, &params)
}

/// Render a surface texture by compositing volume slices at each surface point.
///
/// For each grid position, reads voxel intensity at the surface Z coordinate
/// (±layers), composites using mean or max, maps to RGB. Returns PNG bytes.
pub fn render_surface(
    state: &AppState,
    params: &SurfaceRenderParams,
) -> crate::error::Result<Vec<u8>> {
    let (vol_path, dtype, _shape, _chunk_shape) = {
        let db = state.db.lock().unwrap();
        db::get_volume(&db, &params.volume_id)?
            .ok_or_else(|| ServerError::VolumeNotFound(params.volume_id.clone()))
            .map(|v| (v.path, v.dtype, v.shape, v.chunk_shape))?
    };

    let (seg_rows, seg_cols, grid_path) = {
        let db = state.db.lock().unwrap();
        let seg = db::get_segment(&db, &params.segment_id)?
            .ok_or_else(|| ServerError::SegmentNotFound(params.segment_id.clone()))?;
        if seg.volume_id != params.volume_id {
            return Err(ServerError::SegmentNotFound(params.segment_id.clone()));
        }
        (
            seg.rows.unwrap_or(0) as u32,
            seg.cols.unwrap_or(0) as u32,
            seg.grid_path,
        )
    };

    if seg_rows == 0 || seg_cols == 0 {
        // No grid data — return a small placeholder.
        let pixels: Vec<[u8; 3]> = vec![[32, 32, 32]; 64 * 64];
        return encode_rgb_png(&pixels, 64, 64);
    }

    // Load grid (binary f32 triplets: z, y, x per vertex).
    let grid_bytes = match grid_path {
        Some(p) => std::fs::read(&p).unwrap_or_default(),
        None => vec![],
    };

    let store = state.chunk_store(&params.volume_id, &vol_path)?;
    let (center, width) = default_window(&dtype);
    let is_mean = params.composite_method != "max";
    let _layer_count = params.layers_front + params.layers_behind + 1;

    let mut pixels: Vec<[u8; 3]> = vec![[0, 0, 0]; (seg_rows * seg_cols) as usize];
    let triplet_size = 3 * std::mem::size_of::<f32>(); // z,y,x as f32

    for row in 0..seg_rows {
        for col in 0..seg_cols {
            let idx = (row * seg_cols + col) as usize;
            let byte_off = idx * triplet_size;
            if byte_off + triplet_size > grid_bytes.len() {
                continue;
            }

            let z = f32::from_le_bytes(grid_bytes[byte_off..byte_off+4].try_into().unwrap()) as u32;
            // y, x are at +4, +8 but we only need z for slice sampling.

            // Composite layers around z.
            let z_start = z.saturating_sub(params.layers_behind);
            let z_end   = z.saturating_add(params.layers_front);

            let mut accum = 0.0f32;
            let mut max_v  = 0.0f32;
            let mut count  = 0u32;

            for zi in z_start..=z_end {
                // Use level 0 for surface rendering quality.
                let chunk_z_idx = zi / 64; // assume chunk depth 64
                let z_in_chunk  = zi % 64;
                let chunk_y_idx = row / 64;
                let chunk_x_idx = col / 64;
                let y_in_chunk  = row % 64;
                let x_in_chunk  = col % 64;

                let key = ChunkKey { level: 0, z: chunk_z_idx, y: chunk_y_idx, x: chunk_x_idx };
                if let Some(chunk) = store.get(key) {
                    let cz_sz = chunk.shape[0] as usize;
                    let cy_sz = chunk.shape[1] as usize;
                    let cx_sz = chunk.shape[2] as usize;
                    let zic = z_in_chunk as usize;
                    let yic = y_in_chunk as usize;
                    let xic = x_in_chunk as usize;
                    if zic < cz_sz && yic < cy_sz && xic < cx_sz {
                        let elem = chunk.element_size as usize;
                        let flat = (zic * cy_sz * cx_sz + yic * cx_sz + xic) * elem;
                        if flat + elem <= chunk.bytes.len() {
                            let v = bytes_to_f32(&chunk.bytes[flat..flat+elem], elem);
                            let t = window_level(v, center, width);
                            accum += t;
                            if t > max_v { max_v = t; }
                            count += 1;
                        }
                    }
                }
            }

            let t = if count == 0 {
                0.0
            } else if is_mean {
                accum / count as f32
            } else {
                max_v
            };
            let v = (t * 255.0).round() as u8;
            pixels[idx] = [v, v, v];
        }
    }

    encode_rgb_png(&pixels, seg_cols, seg_rows)
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Colormap ──────────────────────────────────────────────────────────

    #[test]
    fn gray_colormap_identity() {
        assert_eq!(Colormap::Gray.apply(0.0), [0, 0, 0]);
        assert_eq!(Colormap::Gray.apply(1.0), [255, 255, 255]);
        let mid = Colormap::Gray.apply(0.5);
        assert!(mid[0] > 100 && mid[0] < 155);
        assert_eq!(mid[0], mid[1]);
        assert_eq!(mid[1], mid[2]);
    }

    #[test]
    fn colormap_clamps_out_of_range() {
        let over  = Colormap::Gray.apply(2.0);
        let under = Colormap::Gray.apply(-1.0);
        assert_eq!(over,  [255, 255, 255]);
        assert_eq!(under, [0, 0, 0]);
    }

    #[test]
    fn hot_colormap_transitions() {
        let black = Colormap::Hot.apply(0.0);
        let white = Colormap::Hot.apply(1.0);
        assert_eq!(black, [0, 0, 0]);
        assert_eq!(white, [255, 255, 255]);
    }

    #[test]
    fn colormap_from_str_defaults_to_gray() {
        assert_eq!(Colormap::from_str("unknown"), Colormap::Gray);
        assert_eq!(Colormap::from_str("gray"),    Colormap::Gray);
        assert_eq!(Colormap::from_str("hot"),     Colormap::Hot);
        assert_eq!(Colormap::from_str("viridis"), Colormap::Viridis);
        assert_eq!(Colormap::from_str("plasma"),  Colormap::Plasma);
    }

    // ── Window/level ──────────────────────────────────────────────────────

    #[test]
    fn window_level_clamps() {
        assert_eq!(window_level(0.0, 127.5, 255.0),   0.0);
        assert_eq!(window_level(255.0, 127.5, 255.0), 1.0);
        assert_eq!(window_level(300.0, 127.5, 255.0), 1.0);
        assert_eq!(window_level(-10.0, 127.5, 255.0), 0.0);
    }

    #[test]
    fn window_level_midpoint() {
        let t = window_level(127.5, 127.5, 255.0);
        assert!((t - 0.5).abs() < 0.01);
    }

    #[test]
    fn default_window_u8() {
        let (c, w) = default_window("uint8");
        assert_eq!(c, 127.5);
        assert_eq!(w, 255.0);
    }

    #[test]
    fn default_window_u16() {
        let (c, w) = default_window("uint16");
        assert_eq!(c, 32767.5);
        assert_eq!(w, 65535.0);
    }

    // ── extract_z_slice ───────────────────────────────────────────────────

    #[test]
    fn extract_z_slice_first_slice() {
        // 2×4×4 chunk of u8 zeros except first slice's (0,0) = 42.
        let mut bytes = vec![0u8; 2 * 4 * 4];
        bytes[0] = 42;
        let chunk = ChunkData { bytes, shape: [2, 4, 4], element_size: 1 };
        let slice = extract_z_slice(&chunk, 0);
        assert_eq!(slice.len(), 16);
        assert_eq!(slice[0], 42.0);
        assert!(slice[1..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn extract_z_slice_second_slice() {
        // 2×2×2 u8 chunk: first slice all 1, second slice all 2.
        let bytes: Vec<u8> = (0..8).map(|i| if i < 4 { 1 } else { 2 }).collect();
        let chunk = ChunkData { bytes, shape: [2, 2, 2], element_size: 1 };
        let slice = extract_z_slice(&chunk, 1);
        assert!(slice.iter().all(|&v| v == 2.0));
    }

    #[test]
    fn extract_z_slice_out_of_bounds_returns_zeros() {
        let chunk = ChunkData { bytes: vec![1u8; 4], shape: [1, 2, 2], element_size: 1 };
        let slice = extract_z_slice(&chunk, 5);
        assert!(slice.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn extract_z_slice_u16_endianness() {
        // 1×1×1 u16 chunk with value 1000 (little-endian: [0xe8, 0x03]).
        let bytes = vec![0xe8u8, 0x03u8];
        let chunk = ChunkData { bytes, shape: [1, 1, 1], element_size: 2 };
        let slice = extract_z_slice(&chunk, 0);
        assert_eq!(slice[0], 1000.0);
    }

    // ── PNG encoding ──────────────────────────────────────────────────────

    #[test]
    fn encode_rgb_png_produces_png_header() {
        let pixels = vec![[128u8, 0, 255]; 4];
        let png = encode_rgb_png(&pixels, 2, 2).unwrap();
        // PNG magic bytes: \x89PNG\r\n\x1a\n
        assert_eq!(&png[0..4], b"\x89PNG");
    }

    #[test]
    fn encode_gray_png_produces_valid_png() {
        let pixels: Vec<u8> = (0u8..=3).collect();
        let png = encode_gray_png(&pixels, 2, 2).unwrap();
        assert_eq!(&png[0..4], b"\x89PNG");
        assert!(png.len() > 8);
    }

    #[test]
    fn encode_rgb_png_1x1() {
        let pixels = vec![[255u8, 0, 0]];
        let png = encode_rgb_png(&pixels, 1, 1).unwrap();
        assert_eq!(&png[0..4], b"\x89PNG");
    }

    // ── render_slice with in-memory state ────────────────────────────────

    #[test]
    fn render_slice_volume_not_found() {
        use std::path::PathBuf;
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        let state = crate::state::AppState::new(conn, PathBuf::from("/tmp"));
        let params = SliceRenderParams {
            volume_id: "no-such-vol".into(),
            z: 0, level: 0,
            window_center: None, window_width: None,
            colormap: "gray".into(),
        };
        let result = render_slice(&state, &params);
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(msg.contains("volume not found"), "got: {msg}");
    }

    #[test]
    fn render_thumbnail_volume_not_found() {
        use std::path::PathBuf;
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        let state = crate::state::AppState::new(conn, PathBuf::from("/tmp"));
        let result = render_thumbnail(&state, "no-such-vol");
        assert!(result.is_err());
    }

    #[test]
    fn render_surface_segment_not_found() {
        use std::path::PathBuf;
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        let state = crate::state::AppState::new(conn, PathBuf::from("/tmp"));
        {
            let db = state.db.lock().unwrap();
            crate::db::upsert_volume(&db, &crate::db::VolumeRow {
                id: "vol1".into(), name: "v".into(), path: "/tmp/vol".into(),
                dtype: "uint16".into(), shape: [100, 200, 200], chunk_shape: [64, 64, 64],
                num_levels: 1, voxel_size: 7.91, created_at: String::new(),
            }).unwrap();
        }
        let params = SurfaceRenderParams {
            volume_id: "vol1".into(),
            segment_id: "no-such-seg".into(),
            layers_front: 3,
            layers_behind: 3,
            composite_method: "mean".into(),
        };
        let result = render_surface(&state, &params);
        assert!(result.is_err());
    }

    #[test]
    fn render_surface_no_grid_returns_placeholder() {
        use std::path::PathBuf;
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        let state = crate::state::AppState::new(conn, PathBuf::from("/tmp"));
        {
            let db = state.db.lock().unwrap();
            crate::db::upsert_volume(&db, &crate::db::VolumeRow {
                id: "vol1".into(), name: "v".into(), path: "/tmp/vol".into(),
                dtype: "uint16".into(), shape: [100, 200, 200], chunk_shape: [64, 64, 64],
                num_levels: 1, voxel_size: 7.91, created_at: String::new(),
            }).unwrap();
            crate::db::insert_segment(&db, &crate::db::SegmentRow {
                id: "seg1".into(), volume_id: "vol1".into(), name: "s".into(),
                status: "draft".into(), author: None,
                grid_path: None, mask_path: None, rows: None, cols: None,
                forked_from: None, created_at: String::new(), updated_at: String::new(),
            }).unwrap();
        }
        let params = SurfaceRenderParams {
            volume_id: "vol1".into(),
            segment_id: "seg1".into(),
            layers_front: 3,
            layers_behind: 3,
            composite_method: "mean".into(),
        };
        // No grid → returns placeholder PNG.
        let result = render_surface(&state, &params).unwrap();
        assert_eq!(&result[0..4], b"\x89PNG");
    }
}
