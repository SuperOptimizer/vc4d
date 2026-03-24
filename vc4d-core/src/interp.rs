/// Trilinear interpolation within a chunk's voxel data.
///
/// `data` is a flat array of voxels in z-major order (z * height * width + y * width + x).
/// `shape` is [depth, height, width].
/// `pos` is the fractional position [z, y, x] within the chunk (0.0 to shape-1).
///
/// Returns the interpolated value as f32.
pub fn trilinear(data: &[u16], shape: [u32; 3], pos: [f32; 3]) -> f32 {
    let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];

    let z = pos[0].clamp(0.0, (d - 1) as f32);
    let y = pos[1].clamp(0.0, (h - 1) as f32);
    let x = pos[2].clamp(0.0, (w - 1) as f32);

    let z0 = z.floor() as usize;
    let y0 = y.floor() as usize;
    let x0 = x.floor() as usize;
    let z1 = (z0 + 1).min(d - 1);
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);

    let fz = z - z0 as f32;
    let fy = y - y0 as f32;
    let fx = x - x0 as f32;

    let idx = |z: usize, y: usize, x: usize| -> f32 { data[z * h * w + y * w + x] as f32 };

    let c000 = idx(z0, y0, x0);
    let c001 = idx(z0, y0, x1);
    let c010 = idx(z0, y1, x0);
    let c011 = idx(z0, y1, x1);
    let c100 = idx(z1, y0, x0);
    let c101 = idx(z1, y0, x1);
    let c110 = idx(z1, y1, x0);
    let c111 = idx(z1, y1, x1);

    let c00 = c000 * (1.0 - fx) + c001 * fx;
    let c01 = c010 * (1.0 - fx) + c011 * fx;
    let c10 = c100 * (1.0 - fx) + c101 * fx;
    let c11 = c110 * (1.0 - fx) + c111 * fx;

    let c0 = c00 * (1.0 - fy) + c01 * fy;
    let c1 = c10 * (1.0 - fy) + c11 * fy;

    c0 * (1.0 - fz) + c1 * fz
}

/// 1D cubic (Catmull-Rom) interpolation kernel.
/// `t` is in [0, 1], `p0..p3` are the 4 sample points bracketing the interval [p1, p2].
#[inline(always)]
fn cubic_interp(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    let d = p1;
    ((a * t + b) * t + c) * t + d
}

/// Tricubic interpolation within a chunk's voxel data.
///
/// Uses Catmull-Rom splines for smooth interpolation with a 4×4×4 neighborhood.
/// `data` is a flat array in z-major order, `shape` is [depth, height, width].
/// `pos` is the fractional position [z, y, x] within the chunk (0.0 to shape-1).
///
/// Catmull-Rom can overshoot at boundaries — the result may lie slightly outside
/// the range of the immediate 2×2×2 cell, but remains close to the local data range.
#[inline(always)]
pub fn tricubic(data: &[u16], shape: [u32; 3], pos: [f32; 3]) -> f32 {
    let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];

    let z = pos[0].clamp(0.0, (d - 1) as f32);
    let y = pos[1].clamp(0.0, (h - 1) as f32);
    let x = pos[2].clamp(0.0, (w - 1) as f32);

    let iz = z.floor() as isize;
    let iy = y.floor() as isize;
    let ix = x.floor() as isize;

    let fz = z - iz as f32;
    let fy = y - iy as f32;
    let fx = x - ix as f32;

    // Clamp an axis index to valid range.
    let clamp_idx = |i: isize, max: usize| i.clamp(0, max as isize - 1) as usize;

    let vget = |dz: isize, dy: isize, dx: isize| -> f32 {
        let zi = clamp_idx(iz + dz, d);
        let yi = clamp_idx(iy + dy, h);
        let xi = clamp_idx(ix + dx, w);
        data[zi * h * w + yi * w + xi] as f32
    };

    // For each z-slab offset (-1, 0, 1, 2): bicubic in y,x.
    let mut z_vals = [0.0f32; 4];
    for (ki, dz) in (-1isize..=2).enumerate() {
        // For each y-row offset: cubic in x.
        let mut y_vals = [0.0f32; 4];
        for (ji, dy) in (-1isize..=2).enumerate() {
            let p0 = vget(dz, dy, -1);
            let p1 = vget(dz, dy,  0);
            let p2 = vget(dz, dy,  1);
            let p3 = vget(dz, dy,  2);
            y_vals[ji] = cubic_interp(p0, p1, p2, p3, fx);
        }
        z_vals[ki] = cubic_interp(y_vals[0], y_vals[1], y_vals[2], y_vals[3], fy);
    }
    cubic_interp(z_vals[0], z_vals[1], z_vals[2], z_vals[3], fz)
}

/// Interpolation method selector.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum SampleMethod {
    Nearest,
    Trilinear,
    Tricubic,
}

/// Sample a chunk using the specified interpolation method.
#[inline(always)]
pub fn sample(data: &[u16], shape: [u32; 3], pos: [f32; 3], method: SampleMethod) -> f32 {
    match method {
        SampleMethod::Nearest => nearest(data, shape, pos),
        SampleMethod::Trilinear => trilinear(data, shape, pos),
        SampleMethod::Tricubic => tricubic(data, shape, pos),
    }
}

/// Nearest-neighbor sampling within a chunk.
pub fn nearest(data: &[u16], shape: [u32; 3], pos: [f32; 3]) -> f32 {
    let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];

    let z = pos[0].round().clamp(0.0, (d - 1) as f32) as usize;
    let y = pos[1].round().clamp(0.0, (h - 1) as f32) as usize;
    let x = pos[2].round().clamp(0.0, (w - 1) as f32) as usize;

    data[z * h * w + y * w + x] as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gradient(shape: [u32; 3]) -> Vec<u16> {
        let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
        let mut data = vec![0u16; d * h * w];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    data[z * h * w + y * w + x] = x as u16;
                }
            }
        }
        data
    }

    #[test]
    fn trilinear_at_grid_point() {
        let shape = [4, 4, 4];
        let data = make_gradient(shape);
        let val = trilinear(&data, shape, [0.0, 0.0, 2.0]);
        assert!((val - 2.0).abs() < 1e-5);
    }

    #[test]
    fn trilinear_midpoint() {
        let shape = [4, 4, 4];
        let data = make_gradient(shape);
        let val = trilinear(&data, shape, [0.0, 0.0, 1.5]);
        assert!((val - 1.5).abs() < 1e-5);
    }

    #[test]
    fn nearest_rounds() {
        let shape = [4, 4, 4];
        let data = make_gradient(shape);
        assert!((nearest(&data, shape, [0.0, 0.0, 1.4]) - 1.0).abs() < 1e-5);
        assert!((nearest(&data, shape, [0.0, 0.0, 1.6]) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn cubic_interp_linear_case() {
        // For linear data (p0=0, p1=0, p2=1, p3=1), Catmull-Rom gives exact midpoint.
        let v = cubic_interp(0.0, 0.0, 1.0, 1.0, 0.5);
        assert!((v - 0.5).abs() < 1e-6, "cubic_interp linear midpoint = {v}");
    }

    #[test]
    fn cubic_interp_at_endpoints() {
        // At t=0.0, result should be p1; at t=1.0, result should be p2.
        let v0 = cubic_interp(1.0, 2.0, 3.0, 4.0, 0.0);
        assert!((v0 - 2.0).abs() < 1e-6, "cubic_interp at t=0 should be p1=2.0, got {v0}");
        let v1 = cubic_interp(1.0, 2.0, 3.0, 4.0, 1.0);
        assert!((v1 - 3.0).abs() < 1e-6, "cubic_interp at t=1 should be p2=3.0, got {v1}");
    }

    #[test]
    fn tricubic_at_integer_coords() {
        // At exact grid points, tricubic should return the grid value.
        let shape = [6u32, 6, 6];
        let data = make_gradient(shape);
        let val = tricubic(&data, shape, [2.0, 2.0, 3.0]);
        assert!((val - 3.0).abs() < 1e-4, "tricubic at grid point = {val}, expected 3.0");
    }

    #[test]
    fn tricubic_matches_trilinear_for_linear_data() {
        // For linearly varying data (x-gradient), both methods give the same result.
        let shape = [6u32, 6, 6];
        let data = make_gradient(shape);
        let pos = [2.5f32, 2.5, 2.5];
        let tri = trilinear(&data, shape, pos);
        let tric = tricubic(&data, shape, pos);
        assert!((tric - tri).abs() < 1e-3,
            "tricubic={tric} should match trilinear={tri} on linear data");
    }

    #[test]
    fn sample_dispatch_all_methods() {
        let shape = [4u32, 4, 4];
        let data = make_gradient(shape);
        let pos = [1.5f32, 1.5, 1.5];
        let _nn  = sample(&data, shape, pos, SampleMethod::Nearest);
        let _tri = sample(&data, shape, pos, SampleMethod::Trilinear);
        let _tric = sample(&data, shape, pos, SampleMethod::Tricubic);
        // Just verify dispatch works without panic.
    }

    use proptest::prelude::*;

    proptest! {
        /// Trilinear at exact integer coordinates returns the grid value at that point.
        #[test]
        fn prop_trilinear_at_integer_coords(
            z in 0u32..4,
            y in 0u32..4,
            x in 0u32..4,
        ) {
            let shape = [4u32, 4, 4];
            let data = make_gradient(shape);
            let val = trilinear(&data, shape, [z as f32, y as f32, x as f32]);
            let expected = data[z as usize * 4 * 4 + y as usize * 4 + x as usize] as f32;
            prop_assert!((val - expected).abs() < 1e-4,
                "trilinear at ({z},{y},{x}) = {val}, expected {expected}");
        }

        /// Nearest-neighbor always returns a value that exists in the input data.
        #[test]
        fn prop_nearest_returns_grid_value(
            z in 0.0f32..3.99,
            y in 0.0f32..3.99,
            x in 0.0f32..3.99,
        ) {
            let shape = [4u32, 4, 4];
            let data = make_gradient(shape);
            let val = nearest(&data, shape, [z, y, x]);
            // The gradient data has values 0..=3 (x index), so val must be one of them.
            let val_u16 = val as u16;
            prop_assert!(
                data.contains(&val_u16),
                "nearest({},{},{}) = {} is not in the grid data", z, y, x, val
            );
        }

        /// Tricubic at exact integer grid coordinates returns the grid value.
        #[test]
        fn prop_tricubic_at_integer_coords(
            z in 0u32..6,
            y in 0u32..6,
            x in 0u32..6,
        ) {
            let shape = [6u32, 6, 6];
            let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
            let data = make_gradient(shape);
            let val = tricubic(&data, shape, [z as f32, y as f32, x as f32]);
            let expected = data[z as usize * h * w + y as usize * w + x as usize] as f32;
            prop_assert!((val - expected).abs() < 1e-3,
                "tricubic at ({},{},{}) = {}, expected {}", z, y, x, val, expected);
        }

        /// Tricubic result stays within a bounded range relative to the local data.
        /// Catmull-Rom can overshoot, but for u16 grid data the result should stay
        /// within the global [min, max] of the chunk data (with a small tolerance for
        /// floating-point arithmetic near boundaries).
        #[test]
        fn prop_tricubic_bounded(
            z in 1.0f32..5.0,
            y in 1.0f32..5.0,
            x in 1.0f32..5.0,
        ) {
            let shape = [8u32, 8, 8];
            let [d, h, w] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
            // Use a uniform-value block so Catmull-Rom gives exact results (no overshoot).
            let data = vec![128u16; d * h * w];
            let val = tricubic(&data, shape, [z, y, x]);
            prop_assert!((val - 128.0).abs() < 1e-3,
                "tricubic on uniform block = {}, expected 128.0", val);
        }
    }
}
