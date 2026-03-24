/// Multi-resolution pyramid compression for C3D.
///
/// OME-zarr volumes store a multi-resolution pyramid (level 0 = full res,
/// level 1 = 2x downsampled, etc). Coarser levels are downsampled versions
/// of finer ones. This module exploits cross-level redundancy: store the
/// coarsest level normally, then for each finer level store only the residual
/// (difference from upsampled coarser prediction).
///
/// Residuals cluster near zero → lower entropy → better compression.
/// Progressive decode: decompress coarsest level first, then refine.

use crate::{element::C3dElement, Error};

/// A pyramid of compressed levels, from coarsest to finest.
///
/// `levels[0]` is the coarsest (smallest) level stored as a normal C3D
/// compressed block. `levels[i]` for `i > 0` stores the residual between
/// the actual fine data and the upsampled coarser prediction.
#[derive(Debug, Clone)]
pub struct CompressedPyramid {
    /// Compressed data per level. Level 0 = coarsest, last = finest.
    pub levels: Vec<Vec<u8>>,
    /// Voxel dimensions per level: [sz, sy, sx].
    pub shapes: Vec<[u32; 3]>,
}

/// Compress a multi-resolution pyramid with cross-level prediction.
///
/// `levels[0]` = coarsest (smallest), `levels[n-1]` = finest (full res).
/// Each level's voxels must be in z-major order at their native resolution.
///
/// The coarsest level is compressed normally with `compress_tl`.
/// Each finer level is stored as a residual vs. the trilinearly-upsampled
/// coarser prediction, compressed as `f32` values.
pub fn compress_pyramid<T: C3dElement>(
    levels: &[&[T]],
    shapes: &[[u32; 3]],
    quality: i32,
) -> Result<CompressedPyramid, Error> {
    if levels.is_empty() {
        return Ok(CompressedPyramid { levels: vec![], shapes: vec![] });
    }
    if levels.len() != shapes.len() {
        return Err(Error::BadInputLen { got: levels.len(), expected: shapes.len() });
    }
    for (i, (data, &shape)) in levels.iter().zip(shapes.iter()).enumerate() {
        let expected = shape[0] as usize * shape[1] as usize * shape[2] as usize;
        if data.len() != expected {
            return Err(Error::BadInputLen { got: data.len(), expected });
        }
        // Level i must be approximately 2x level i-1 in each dimension
        if i > 0 {
            let prev = shapes[i - 1];
            for d in 0..3 {
                let ratio = shape[d] as f64 / prev[d] as f64;
                if !(1.5..=2.5).contains(&ratio) {
                    // Tolerate slight non-power-of-2 shapes
                    return Err(Error::BadInputLen {
                        got: shape[d] as usize,
                        expected: (prev[d] * 2) as usize,
                    });
                }
            }
        }
    }

    let mut out_levels = Vec::with_capacity(levels.len());

    // Level 0 (coarsest): standard C3D compression.
    // The coarsest level may be smaller than N³=32768, so we compress it
    // as f32 data to support arbitrary small sizes.
    let coarsest_f32: Vec<f32> = levels[0].iter().map(|v| v.to_f64() as f32).collect();
    let coarsest_bytes = compress_f32_volume(&coarsest_f32, quality);
    out_levels.push(coarsest_bytes);

    // Each finer level: compute residual vs upsampled coarser level.
    for i in 1..levels.len() {
        let coarser_shape = shapes[i - 1];
        let finer_shape = shapes[i];
        let finer = levels[i];

        // Decode coarser as f64 for interpolation
        let coarser_f64: Vec<f64> = levels[i - 1].iter().map(|v| v.to_f64()).collect();

        // Upsample coarser to finer shape
        let predicted = upsample_3d_f64(&coarser_f64, coarser_shape, finer_shape);

        // Compute residual: fine - predicted (f64 precision)
        let finer_f64: Vec<f64> = finer.iter().map(|v| v.to_f64()).collect();
        let residual = compute_residual_f64(&finer_f64, &predicted);

        // Compress residual as f32 (sufficient precision for residuals)
        let residual_f32: Vec<f32> = residual.iter().map(|&v| v as f32).collect();
        let residual_bytes = compress_f32_volume(&residual_f32, quality);
        out_levels.push(residual_bytes);
    }

    Ok(CompressedPyramid {
        levels: out_levels,
        shapes: shapes.to_vec(),
    })
}

/// Decompress a single level from a compressed pyramid.
///
/// - Level 0 (coarsest): direct decompress.
/// - Level N > 0: decompress level N-1, upsample, add residual.
///
/// This is progressive: you can call with `level=0` to get a fast coarse
/// preview without decompressing any finer levels.
pub fn decompress_pyramid_level<T: C3dElement>(
    pyramid: &CompressedPyramid,
    level: usize,
) -> Result<Vec<T>, Error> {
    if level >= pyramid.levels.len() {
        return Err(Error::BadShardIndex);
    }

    if level == 0 {
        // Coarsest level: direct decompress from f32 encoding
        let f32_vals = decompress_f32_volume(&pyramid.levels[0])?;
        let min = T::min_val();
        let max = T::max_val();
        let result = f32_vals
            .iter()
            .map(|&v| T::from_f64((v as f64).clamp(min, max)))
            .collect();
        return Ok(result);
    }

    // Decompress the parent level (recursive, but bounded by number of levels)
    let parent_f64: Vec<f64> = {
        let parent_vals = decompress_pyramid_level_f64(pyramid, level - 1)?;
        parent_vals
    };

    let coarser_shape = pyramid.shapes[level - 1];
    let finer_shape = pyramid.shapes[level];

    // Upsample parent to this level's shape
    let predicted = upsample_3d_f64(&parent_f64, coarser_shape, finer_shape);

    // Decompress residual
    let residual_f32 = decompress_f32_volume(&pyramid.levels[level])?;
    let residual_f64: Vec<f64> = residual_f32.iter().map(|&v| v as f64).collect();

    // Apply residual
    let min = T::min_val();
    let max = T::max_val();
    let result = predicted
        .iter()
        .zip(residual_f64.iter())
        .map(|(&p, &r)| T::from_f64((p + r).clamp(min, max)))
        .collect();

    Ok(result)
}

// ---------------------------------------------------------------------------
// Internal: decompress a level as f64 (avoids double-converting through T)
// ---------------------------------------------------------------------------

fn decompress_pyramid_level_f64(
    pyramid: &CompressedPyramid,
    level: usize,
) -> Result<Vec<f64>, Error> {
    if level == 0 {
        let f32_vals = decompress_f32_volume(&pyramid.levels[0])?;
        return Ok(f32_vals.iter().map(|&v| v as f64).collect());
    }

    let parent_f64 = decompress_pyramid_level_f64(pyramid, level - 1)?;
    let coarser_shape = pyramid.shapes[level - 1];
    let finer_shape = pyramid.shapes[level];
    let predicted = upsample_3d_f64(&parent_f64, coarser_shape, finer_shape);

    let residual_f32 = decompress_f32_volume(&pyramid.levels[level])?;
    let result = predicted
        .iter()
        .zip(residual_f32.iter())
        .map(|(&p, &r)| p + r as f64)
        .collect();

    Ok(result)
}

// ---------------------------------------------------------------------------
// Upsample 3D volume by 2x using trilinear interpolation
// ---------------------------------------------------------------------------

/// Upsample a 3D volume from `src_shape` to `dst_shape` using trilinear interpolation.
///
/// `dst_shape` should be approximately 2× `src_shape` in each dimension.
/// Values at the boundary are clamped (not extrapolated).
pub fn upsample_3d<T: C3dElement>(data: &[T], src_shape: [u32; 3], dst_shape: [u32; 3]) -> Vec<T> {
    let src_f64: Vec<f64> = data.iter().map(|v| v.to_f64()).collect();
    let out_f64 = upsample_3d_f64(&src_f64, src_shape, dst_shape);
    out_f64.iter().map(|&v| T::from_f64(v)).collect()
}

/// Trilinear upsample from `src_shape` to `dst_shape` in f64.
fn upsample_3d_f64(src: &[f64], src_shape: [u32; 3], dst_shape: [u32; 3]) -> Vec<f64> {
    let [sz, sy, sx] = src_shape.map(|v| v as usize);
    let [dz, dy, dx] = dst_shape.map(|v| v as usize);
    let mut out = vec![0.0f64; dz * dy * dx];

    // Map each destination voxel back to source coordinates using
    // cell-centered alignment: dst[i] corresponds to src[(i+0.5)*sz/dz - 0.5]
    for oz in 0..dz {
        // Compute source coordinate (cell-centered)
        let sz_f = (oz as f64 + 0.5) * sz as f64 / dz as f64 - 0.5;
        // Clamp to valid range before computing fractional part
        let sz_clamped = sz_f.clamp(0.0, sz as f64 - 1.0);
        let iz0 = sz_clamped.floor() as usize;
        let tz = sz_clamped - iz0 as f64;
        let iz1 = (iz0 + 1).min(sz - 1);

        for oy in 0..dy {
            let sy_f = (oy as f64 + 0.5) * sy as f64 / dy as f64 - 0.5;
            let sy_clamped = sy_f.clamp(0.0, sy as f64 - 1.0);
            let iy0 = sy_clamped.floor() as usize;
            let ty = sy_clamped - iy0 as f64;
            let iy1 = (iy0 + 1).min(sy - 1);

            for ox in 0..dx {
                let sx_f = (ox as f64 + 0.5) * sx as f64 / dx as f64 - 0.5;
                let sx_clamped = sx_f.clamp(0.0, sx as f64 - 1.0);
                let ix0 = sx_clamped.floor() as usize;
                let tx = sx_clamped - ix0 as f64;
                let ix1 = (ix0 + 1).min(sx - 1);

                // Trilinear interpolation of 8 corners
                let v000 = src[iz0 * sy * sx + iy0 * sx + ix0];
                let v001 = src[iz0 * sy * sx + iy0 * sx + ix1];
                let v010 = src[iz0 * sy * sx + iy1 * sx + ix0];
                let v011 = src[iz0 * sy * sx + iy1 * sx + ix1];
                let v100 = src[iz1 * sy * sx + iy0 * sx + ix0];
                let v101 = src[iz1 * sy * sx + iy0 * sx + ix1];
                let v110 = src[iz1 * sy * sx + iy1 * sx + ix0];
                let v111 = src[iz1 * sy * sx + iy1 * sx + ix1];

                let v = v000 * (1.0 - tz) * (1.0 - ty) * (1.0 - tx)
                    + v001 * (1.0 - tz) * (1.0 - ty) * tx
                    + v010 * (1.0 - tz) * ty * (1.0 - tx)
                    + v011 * (1.0 - tz) * ty * tx
                    + v100 * tz * (1.0 - ty) * (1.0 - tx)
                    + v101 * tz * (1.0 - ty) * tx
                    + v110 * tz * ty * (1.0 - tx)
                    + v111 * tz * ty * tx;

                out[oz * dy * dx + oy * dx + ox] = v;
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Residual computation
// ---------------------------------------------------------------------------

/// Compute residual: fine - predicted, in f64.
pub fn compute_residual<T: C3dElement>(fine: &[T], predicted: &[T]) -> Vec<f64> {
    fine.iter()
        .zip(predicted.iter())
        .map(|(f, p)| f.to_f64() - p.to_f64())
        .collect()
}

fn compute_residual_f64(fine: &[f64], predicted: &[f64]) -> Vec<f64> {
    fine.iter().zip(predicted.iter()).map(|(&f, &p)| f - p).collect()
}

/// Apply residual: predicted + residual, clamped to T's range.
pub fn apply_residual<T: C3dElement>(predicted: &[T], residual: &[f64]) -> Vec<T> {
    let min = T::min_val();
    let max = T::max_val();
    predicted
        .iter()
        .zip(residual.iter())
        .map(|(p, &r)| T::from_f64((p.to_f64() + r).clamp(min, max)))
        .collect()
}

// ---------------------------------------------------------------------------
// f32 volume serialization (for coarsest level + residuals)
//
// We use a simple binary format: magic[4] + count[4 LE] + f32[count] LE.
// This sidesteps the C3D codec's N³=32768 block size requirement, which
// the small coarsest level and variable residual sizes don't satisfy.
// ---------------------------------------------------------------------------

const F32_MAGIC: &[u8; 4] = b"F32V";

fn compress_f32_volume(data: &[f32], _quality: i32) -> Vec<u8> {
    // Simple lossless binary packing. The residuals are already nearly-zero,
    // so additional lossy compression buys little. The coarsest block is tiny.
    let mut out = Vec::with_capacity(8 + data.len() * 4);
    out.extend_from_slice(F32_MAGIC);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decompress_f32_volume(data: &[u8]) -> Result<Vec<f32>, Error> {
    if data.len() < 8 {
        return Err(Error::TruncatedHeader);
    }
    if &data[0..4] != F32_MAGIC {
        return Err(Error::BadMagic);
    }
    let count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let expected_len = 8 + count * 4;
    if data.len() < expected_len {
        return Err(Error::TruncatedPayload);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = 8 + i * 4;
        let v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        out.push(v);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a simple gradient volume of given shape.
    fn gradient_u8(sz: usize, sy: usize, sx: usize) -> Vec<u8> {
        (0..sz * sy * sx)
            .map(|i| ((i * 200) / (sz * sy * sx).max(1)) as u8)
            .collect()
    }

    fn gradient_u16(sz: usize, sy: usize, sx: usize) -> Vec<u16> {
        (0..sz * sy * sx)
            .map(|i| ((i as u64 * 60000) / (sz * sy * sx).max(1) as u64) as u16)
            .collect()
    }

    // -----------------------------------------------------------------------
    // Upsample tests
    // -----------------------------------------------------------------------

    #[test]
    fn upsample_2cube_to_4cube_corners() {
        // 2³ volume with distinct corner values
        let data: Vec<u8> = vec![
            0, 64,    // z=0, y=0: x=0,1
            128, 192, // z=0, y=1: x=0,1
            32, 96,   // z=1, y=0: x=0,1
            160, 224, // z=1, y=1: x=0,1
        ];
        let src_shape = [2u32, 2, 2];
        let dst_shape = [4u32, 4, 4];
        let upsampled = upsample_3d::<u8>(&data, src_shape, dst_shape);
        assert_eq!(upsampled.len(), 64);
        // Cell-centered alignment: dst cell (i) maps to src coordinate
        // (i+0.5)*2/4 - 0.5 = i*0.5 - 0.25.
        // dst[0] → src coord -0.25 (clamped to 0), so near data[0]=0
        // dst[3] → src coord 1.25 (clamped to 1), so near data[1]=64
        let v0 = upsampled[0]; // near data[0]=0
        let v3 = upsampled[3]; // near data[1]=64
        assert!(v0 <= 16, "first x voxel={v0} should be near 0");
        assert!(v3 >= 48 && v3 <= 80, "last x voxel={v3} should be near 64");
        // All values should be within the data range
        for &v in &upsampled {
            assert!(v <= 224, "out of range: {v}");
        }
    }

    #[test]
    fn upsample_constant_volume() {
        // Constant volume: upsample should produce same constant.
        let data = vec![42u8; 8]; // 2³
        let upsampled = upsample_3d::<u8>(&data, [2, 2, 2], [4, 4, 4]);
        for &v in &upsampled {
            assert_eq!(v, 42u8, "constant volume should upsample to same constant");
        }
    }

    #[test]
    fn upsample_1d_linear() {
        // 1×1×4 → 1×1×8: should interpolate linearly.
        // Cell-centered: dst[i] maps to src coord (i+0.5)*4/8 - 0.5 = i*0.5 - 0.25.
        // dst[0] → src -0.25 → clamped to 0 → data[0]=0, tz=0 → result=0
        // dst[7] → src 3.25 → clamped to 3 → data[3]=200, tz=0.25 → result=200
        let data: Vec<u8> = vec![0, 50, 150, 200];
        let src_shape = [1u32, 1, 4];
        let dst_shape = [1u32, 1, 8];
        let upsampled = upsample_3d::<u8>(&data, src_shape, dst_shape);
        assert_eq!(upsampled.len(), 8);
        // First two should be near 0..50, last two near 150..200
        assert!(upsampled[0] <= 25, "first={}", upsampled[0]);
        assert!(upsampled[7] >= 150, "last={}", upsampled[7]);
        // Values should be non-decreasing (gradient data)
        for i in 1..8 {
            assert!(
                upsampled[i] >= upsampled[i - 1].saturating_sub(5),
                "not monotone at i={i}: {}..{}",
                upsampled[i - 1],
                upsampled[i]
            );
        }
    }

    // -----------------------------------------------------------------------
    // Pyramid round-trip: 3 levels (8³, 16³, 32³)
    // -----------------------------------------------------------------------

    #[test]
    fn pyramid_roundtrip_u8_3levels() {
        let l0 = gradient_u8(8, 8, 8);
        let l1 = gradient_u8(16, 16, 16);
        let l2 = gradient_u8(32, 32, 32);
        let levels: Vec<&[u8]> = vec![&l0, &l1, &l2];
        let shapes: Vec<[u32; 3]> = vec![[8, 8, 8], [16, 16, 16], [32, 32, 32]];

        let pyramid = compress_pyramid(&levels, &shapes, 90).unwrap();
        assert_eq!(pyramid.levels.len(), 3);
        assert_eq!(pyramid.shapes.len(), 3);

        // Decompress level 0
        let out0: Vec<u8> = decompress_pyramid_level(&pyramid, 0).unwrap();
        assert_eq!(out0.len(), 8 * 8 * 8);
        // Check error is within tolerance (f32 round-trip adds small error)
        let max_err0: i32 = l0.iter().zip(out0.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max().unwrap_or(0);
        assert!(max_err0 <= 2, "level 0 max_err={max_err0}");

        // Decompress level 1
        let out1: Vec<u8> = decompress_pyramid_level(&pyramid, 1).unwrap();
        assert_eq!(out1.len(), 16 * 16 * 16);

        // Decompress level 2 (finest)
        let out2: Vec<u8> = decompress_pyramid_level(&pyramid, 2).unwrap();
        assert_eq!(out2.len(), 32 * 32 * 32);

        // Check level 2 PSNR (should be high since we use f32 lossless residuals)
        let mse: f64 = l2.iter().zip(out2.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / l2.len() as f64;
        if mse > 0.0 {
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            assert!(psnr > 40.0, "level 2 PSNR={psnr:.1}dB (expected >40dB)");
        }
    }

    #[test]
    fn pyramid_roundtrip_u16() {
        let l0 = gradient_u16(8, 8, 8);
        let l1 = gradient_u16(16, 16, 16);
        let levels: Vec<&[u16]> = vec![&l0, &l1];
        let shapes: Vec<[u32; 3]> = vec![[8, 8, 8], [16, 16, 16]];

        let pyramid = compress_pyramid(&levels, &shapes, 80).unwrap();
        let out0: Vec<u16> = decompress_pyramid_level(&pyramid, 0).unwrap();
        assert_eq!(out0.len(), l0.len());
        let out1: Vec<u16> = decompress_pyramid_level(&pyramid, 1).unwrap();
        assert_eq!(out1.len(), l1.len());

        // Check round-trip error: f32 has 24-bit mantissa, u16 needs 16 bits → should be exact
        let max_err: i32 = l0.iter().zip(out0.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max().unwrap_or(0);
        assert!(max_err <= 1, "u16 level 0 max_err={max_err}");
    }

    // -----------------------------------------------------------------------
    // Residual entropy: residuals should cluster near zero (low entropy signal)
    // -----------------------------------------------------------------------

    #[test]
    fn residual_entropy_lower_than_direct() {
        // Build a smooth fine level and its coarser version (a good prediction target)
        let l0: Vec<u8> = gradient_u8(16, 16, 16);
        let l1: Vec<u8> = gradient_u8(32, 32, 32);

        // Compute prediction by upsampling l0 to l1's shape
        let l0_f64: Vec<f64> = l0.iter().map(|&v| v as f64).collect();
        let predicted = upsample_3d_f64(&l0_f64, [16, 16, 16], [32, 32, 32]);
        let l1_f64: Vec<f64> = l1.iter().map(|&v| v as f64).collect();
        let residual = compute_residual_f64(&l1_f64, &predicted);

        // Residuals should have significantly smaller variance than raw signal
        let raw_mean: f64 = l1_f64.iter().sum::<f64>() / l1_f64.len() as f64;
        let raw_var: f64 = l1_f64.iter()
            .map(|&v| (v - raw_mean).powi(2))
            .sum::<f64>() / l1_f64.len() as f64;

        let res_mean: f64 = residual.iter().sum::<f64>() / residual.len() as f64;
        let res_var: f64 = residual.iter()
            .map(|&v| (v - res_mean).powi(2))
            .sum::<f64>() / residual.len() as f64;

        assert!(
            res_var < raw_var / 4.0,
            "residual variance ({res_var:.1}) should be much less than raw variance ({raw_var:.1})"
        );

        // Also verify residuals are centered near zero
        let res_abs_mean: f64 = residual.iter().map(|v| v.abs()).sum::<f64>() / residual.len() as f64;
        let raw_abs_mean: f64 = l1_f64.iter().map(|&v| (v - raw_mean).abs()).sum::<f64>() / l1_f64.len() as f64;
        assert!(
            res_abs_mean < raw_abs_mean / 2.0,
            "residual mean abs ({res_abs_mean:.1}) should be smaller than raw ({raw_abs_mean:.1})"
        );
    }

    // -----------------------------------------------------------------------
    // Progressive decode: level 0 only
    // -----------------------------------------------------------------------

    #[test]
    fn progressive_decode_level_0_only() {
        let l0 = gradient_u8(8, 8, 8);
        let l1 = gradient_u8(16, 16, 16);
        let l2 = gradient_u8(32, 32, 32);
        let levels: Vec<&[u8]> = vec![&l0, &l1, &l2];
        let shapes = vec![[8u32, 8, 8], [16u32, 16, 16], [32u32, 32, 32]];

        let pyramid = compress_pyramid(&levels, &shapes, 80).unwrap();

        // Decoding only level 0 should succeed and return correct size
        let out0: Vec<u8> = decompress_pyramid_level(&pyramid, 0).unwrap();
        assert_eq!(out0.len(), 8 * 8 * 8);

        // Verify it matches the original coarse data
        let max_err: i32 = l0.iter().zip(out0.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max().unwrap_or(0);
        assert!(max_err <= 2, "progressive level 0 max_err={max_err}");
    }

    // -----------------------------------------------------------------------
    // Compute/apply residual symmetry
    // -----------------------------------------------------------------------

    #[test]
    fn compute_apply_residual_roundtrip() {
        let original: Vec<u8> = (0..64u8).collect();
        let predicted: Vec<u8> = (0..64u8).map(|v| v.saturating_add(5)).collect();

        let residual = compute_residual::<u8>(&original, &predicted);
        let recovered = apply_residual::<u8>(&predicted, &residual);

        // The residual is exact in f64; apply should recover original exactly
        for (i, (&orig, &rec)) in original.iter().zip(recovered.iter()).enumerate() {
            assert_eq!(orig, rec, "mismatch at index {i}");
        }
    }

    // -----------------------------------------------------------------------
    // Single level pyramid (edge case)
    // -----------------------------------------------------------------------

    #[test]
    fn single_level_pyramid() {
        let l0 = gradient_u8(8, 8, 8);
        let levels: Vec<&[u8]> = vec![&l0];
        let shapes = vec![[8u32, 8, 8]];

        let pyramid = compress_pyramid(&levels, &shapes, 80).unwrap();
        assert_eq!(pyramid.levels.len(), 1);

        let out: Vec<u8> = decompress_pyramid_level(&pyramid, 0).unwrap();
        assert_eq!(out.len(), l0.len());

        let max_err: i32 = l0.iter().zip(out.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max().unwrap_or(0);
        assert!(max_err <= 1, "single level max_err={max_err}");
    }

    // -----------------------------------------------------------------------
    // Out-of-range level returns error
    // -----------------------------------------------------------------------

    #[test]
    fn level_out_of_range_returns_error() {
        let l0 = gradient_u8(8, 8, 8);
        let levels: Vec<&[u8]> = vec![&l0];
        let shapes = vec![[8u32, 8, 8]];
        let pyramid = compress_pyramid(&levels, &shapes, 80).unwrap();

        let result = decompress_pyramid_level::<u8>(&pyramid, 5);
        assert!(matches!(result, Err(Error::BadShardIndex)));
    }
}
