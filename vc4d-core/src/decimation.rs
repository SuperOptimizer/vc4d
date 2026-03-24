use crate::surface::{Surface, Vec3};

/// Decimate a surface by removing vertices while preserving shape.
///
/// `target_ratio` is the fraction of vertices to keep (0.0–1.0).
/// Uses a quadric error metric: for each valid vertex, compute the sum of
/// squared distances to the planes formed by its quad-neighbors. Vertices
/// with the lowest error (flattest neighborhood) are candidates for removal.
///
/// The grid structure is preserved — removed vertices become `None`.
/// The output has the same dimensions as the input.
pub fn decimate_surface(surface: &Surface, target_ratio: f32) -> Surface {
    let rows = surface.rows();
    let cols = surface.cols();
    let target_ratio = target_ratio.clamp(0.0, 1.0);

    let valid_indices: Vec<(usize, usize)> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .filter(|&(r, c)| surface.grid[[r, c]].is_some())
        .collect();

    let n_valid = valid_indices.len();
    let n_keep = (n_valid as f32 * target_ratio).round() as usize;

    // Score each vertex by its quadric error (sum of squared distances to neighbor planes).
    // Lower error = flatter = safer to remove.
    let mut scores: Vec<((usize, usize), f64)> = valid_indices
        .iter()
        .map(|&(r, c)| ((r, c), quadric_error(surface, r, c)))
        .collect();

    // Sort by error ascending — lowest-error vertices are removed first.
    scores.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    // Mark vertices to remove: the (n_valid - n_keep) lowest-error ones.
    let n_remove = n_valid.saturating_sub(n_keep);
    let mut remove = vec![vec![false; cols]; rows];
    for &((r, c), _) in scores.iter().take(n_remove) {
        remove[r][c] = true;
    }

    let mut out = Surface::new(rows, cols, surface.id.clone(), surface.name.clone());
    for r in 0..rows {
        for c in 0..cols {
            if !remove[r][c] {
                out.grid[[r, c]] = surface.grid[[r, c]];
                out.mask[[r, c]] = surface.mask[[r, c]];
            }
        }
    }
    out
}

/// Compute the quadric error for vertex (r, c): sum of squared distances
/// to the planes defined by each quad that contains this vertex.
///
/// Each quad (r,c)-(r+1,c)-(r,c+1)-(r+1,c+1) defines a plane. We collect
/// all quads touching (r,c) and sum the squared distances from (r,c) to each.
fn quadric_error(surface: &Surface, r: usize, c: usize) -> f64 {
    let pos = match surface.grid[[r, c]] {
        Some(p) => p,
        None => return f64::INFINITY,
    };

    let rows = surface.rows();
    let cols = surface.cols();
    let mut total_error = 0.0f64;
    let mut n_planes = 0usize;

    // Check all four quads that share vertex (r, c).
    let quad_offsets: [(i32, i32); 4] = [(-1, -1), (-1, 0), (0, -1), (0, 0)];
    for (dr, dc) in quad_offsets {
        let qr = r as i32 + dr;
        let qc = c as i32 + dc;
        if qr < 0 || qc < 0 {
            continue;
        }
        let (qr, qc) = (qr as usize, qc as usize);
        if qr + 1 >= rows || qc + 1 >= cols {
            continue;
        }
        let p00 = surface.grid[[qr, qc]];
        let p10 = surface.grid[[qr + 1, qc]];
        let p01 = surface.grid[[qr, qc + 1]];
        let p11 = surface.grid[[qr + 1, qc + 1]];

        if let (Some(a), Some(b), Some(d)) = (p00, p10, p01) {
            let e = plane_point_dist_sq(a, b, d, pos);
            total_error += e;
            n_planes += 1;
        }
        if let (Some(b), Some(c_pt), Some(d)) = (p10, p11, p01) {
            let e = plane_point_dist_sq(b, c_pt, d, pos);
            total_error += e;
            n_planes += 1;
        }
    }

    if n_planes == 0 {
        0.0
    } else {
        total_error / n_planes as f64
    }
}

/// Squared distance from point `p` to the plane defined by points `a`, `b`, `c`.
#[inline(always)]
fn plane_point_dist_sq(a: Vec3, b: Vec3, c: Vec3, p: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(&ac);
    let len = n.norm();
    if len < 1e-10 {
        return 0.0;
    }
    let n = n / len;
    let dist = n.dot(&(p - a)) as f64;
    dist * dist
}

/// Subdivide a surface by inserting midpoint vertices between every existing vertex.
///
/// Each quad cell in the original grid becomes a 2×2 block of quads in the output.
/// The output grid is `(2*rows - 1) × (2*cols - 1)`.
/// Original vertices are copied to even positions; midpoints are interpolated.
pub fn subdivide_surface(surface: &Surface) -> Surface {
    let rows = surface.rows();
    let cols = surface.cols();

    if rows == 0 || cols == 0 {
        return Surface::new(0, 0, surface.id.clone(), surface.name.clone());
    }

    let new_rows = 2 * rows - 1;
    let new_cols = 2 * cols - 1;
    let mut out = Surface::new(new_rows, new_cols, surface.id.clone(), surface.name.clone());

    // Copy original vertices to even positions.
    for r in 0..rows {
        for c in 0..cols {
            out.grid[[2 * r, 2 * c]] = surface.grid[[r, c]];
            out.mask[[2 * r, 2 * c]] = surface.mask[[r, c]];
        }
    }

    // Interpolate horizontal midpoints (between columns).
    for r in 0..rows {
        for c in 0..cols.saturating_sub(1) {
            let a = surface.grid[[r, c]];
            let b = surface.grid[[r, c + 1]];
            out.grid[[2 * r, 2 * c + 1]] = lerp_opt(a, b);
        }
    }

    // Interpolate vertical midpoints (between rows).
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols {
            let a = surface.grid[[r, c]];
            let b = surface.grid[[r + 1, c]];
            out.grid[[2 * r + 1, 2 * c]] = lerp_opt(a, b);
        }
    }

    // Interpolate diagonal midpoints (center of each quad).
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let p00 = surface.grid[[r, c]];
            let p10 = surface.grid[[r + 1, c]];
            let p01 = surface.grid[[r, c + 1]];
            let p11 = surface.grid[[r + 1, c + 1]];
            out.grid[[2 * r + 1, 2 * c + 1]] = avg4_opt(p00, p10, p01, p11);
        }
    }

    out
}

/// Resample a surface to a new grid resolution using bilinear interpolation.
///
/// Output has exactly `new_rows × new_cols` vertices.
/// Each output vertex maps to a fractional position in the input grid and is
/// bilinearly interpolated from the four surrounding input vertices.
/// If any of the four surrounding input vertices is `None`, the output is `None`.
pub fn resample_surface(surface: &Surface, new_rows: usize, new_cols: usize) -> Surface {
    let src_rows = surface.rows();
    let src_cols = surface.cols();

    if new_rows == 0 || new_cols == 0 || src_rows == 0 || src_cols == 0 {
        return Surface::new(new_rows, new_cols, surface.id.clone(), surface.name.clone());
    }

    let mut out = Surface::new(new_rows, new_cols, surface.id.clone(), surface.name.clone());

    for r in 0..new_rows {
        for c in 0..new_cols {
            // Map output (r, c) to source fractional coordinates.
            let src_r = if new_rows > 1 {
                r as f32 * (src_rows - 1) as f32 / (new_rows - 1) as f32
            } else {
                (src_rows - 1) as f32 / 2.0
            };
            let src_c = if new_cols > 1 {
                c as f32 * (src_cols - 1) as f32 / (new_cols - 1) as f32
            } else {
                (src_cols - 1) as f32 / 2.0
            };

            let r0 = src_r.floor() as usize;
            let c0 = src_c.floor() as usize;
            let r1 = (r0 + 1).min(src_rows - 1);
            let c1 = (c0 + 1).min(src_cols - 1);

            let tr = src_r - r0 as f32;
            let tc = src_c - c0 as f32;

            let p00 = surface.grid[[r0, c0]];
            let p10 = surface.grid[[r1, c0]];
            let p01 = surface.grid[[r0, c1]];
            let p11 = surface.grid[[r1, c1]];

            out.grid[[r, c]] = bilinear_opt(p00, p10, p01, p11, tr, tc);
        }
    }

    out
}

// --- Interpolation helpers ---

#[inline(always)]
fn lerp_opt(a: Option<Vec3>, b: Option<Vec3>) -> Option<Vec3> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a + b) * 0.5),
        _ => None,
    }
}

#[inline(always)]
fn avg4_opt(
    a: Option<Vec3>,
    b: Option<Vec3>,
    c: Option<Vec3>,
    d: Option<Vec3>,
) -> Option<Vec3> {
    match (a, b, c, d) {
        (Some(a), Some(b), Some(c), Some(d)) => Some((a + b + c + d) * 0.25),
        _ => None,
    }
}

#[inline(always)]
fn bilinear_opt(
    p00: Option<Vec3>,
    p10: Option<Vec3>,
    p01: Option<Vec3>,
    p11: Option<Vec3>,
    tr: f32,
    tc: f32,
) -> Option<Vec3> {
    match (p00, p10, p01, p11) {
        (Some(p00), Some(p10), Some(p01), Some(p11)) => {
            let top = p00 * (1.0 - tc) + p01 * tc;
            let bot = p10 * (1.0 - tc) + p11 * tc;
            Some(top * (1.0 - tr) + bot * tr)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;
    use nalgebra::Vector3;

    fn flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vector3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    fn count_valid(s: &Surface) -> usize {
        s.grid.iter().filter(|v| v.is_some()).count()
    }

    // --- decimate ---

    #[test]
    fn decimate_to_half_keeps_roughly_half() {
        let s = flat_surface(10, 10);
        let result = decimate_surface(&s, 0.5);
        let kept = count_valid(&result);
        let total = count_valid(&s);
        // Should keep ~50%, allow ±1 for rounding.
        assert!(
            (kept as i64 - (total / 2) as i64).abs() <= 1,
            "expected ~{}, got {}",
            total / 2,
            kept
        );
    }

    #[test]
    fn decimate_ratio_zero_removes_all() {
        let s = flat_surface(5, 5);
        let result = decimate_surface(&s, 0.0);
        assert_eq!(count_valid(&result), 0);
    }

    #[test]
    fn decimate_ratio_one_keeps_all() {
        let s = flat_surface(5, 5);
        let result = decimate_surface(&s, 1.0);
        assert_eq!(count_valid(&result), count_valid(&s));
    }

    #[test]
    fn decimate_preserves_dimensions() {
        let s = flat_surface(6, 8);
        let result = decimate_surface(&s, 0.5);
        assert_eq!(result.rows(), 6);
        assert_eq!(result.cols(), 8);
    }

    #[test]
    fn decimate_empty_surface_no_panic() {
        let s = Surface::new(4, 4, "e".into(), "e".into());
        let result = decimate_surface(&s, 0.5);
        assert_eq!(count_valid(&result), 0);
    }

    // --- subdivide ---

    #[test]
    fn subdivide_dimensions() {
        let s = flat_surface(3, 4);
        let result = subdivide_surface(&s);
        assert_eq!(result.rows(), 5); // 2*3 - 1
        assert_eq!(result.cols(), 7); // 2*4 - 1
    }

    #[test]
    fn subdivide_4x_vertices() {
        let rows = 4;
        let cols = 5;
        let s = flat_surface(rows, cols);
        let result = subdivide_surface(&s);
        // Original has rows*cols vertices; subdivided has (2r-1)*(2c-1).
        let expected = (2 * rows - 1) * (2 * cols - 1);
        assert_eq!(count_valid(&result), expected);
    }

    #[test]
    fn subdivide_preserves_original_positions() {
        let s = flat_surface(3, 3);
        let result = subdivide_surface(&s);
        for r in 0..3 {
            for c in 0..3 {
                let orig = s.grid[[r, c]].unwrap();
                let sub = result.grid[[2 * r, 2 * c]].unwrap();
                let diff = (orig - sub).norm();
                assert!(diff < 1e-5, "original vertex ({r},{c}) not preserved: diff={diff}");
            }
        }
    }

    #[test]
    fn subdivide_midpoints_are_averages() {
        let s = flat_surface(2, 2);
        let result = subdivide_surface(&s);
        // Horizontal midpoint at (0,1) = avg of (0,0) and (0,1) in original.
        let expected = (s.grid[[0, 0]].unwrap() + s.grid[[0, 1]].unwrap()) * 0.5;
        let actual = result.grid[[0, 1]].unwrap();
        assert!((expected - actual).norm() < 1e-5);
        // Vertical midpoint at (1,0) = avg of (0,0) and (1,0) in original.
        let expected = (s.grid[[0, 0]].unwrap() + s.grid[[1, 0]].unwrap()) * 0.5;
        let actual = result.grid[[1, 0]].unwrap();
        assert!((expected - actual).norm() < 1e-5);
    }

    #[test]
    fn subdivide_1x1_no_panic() {
        let s = flat_surface(1, 1);
        let result = subdivide_surface(&s);
        assert_eq!(result.rows(), 1);
        assert_eq!(result.cols(), 1);
    }

    #[test]
    fn subdivide_empty_grid_no_panic() {
        let s = Surface::new(3, 3, "e".into(), "e".into());
        let result = subdivide_surface(&s);
        assert_eq!(count_valid(&result), 0);
    }

    // --- resample ---

    #[test]
    fn resample_same_size_identical() {
        let rows = 4;
        let cols = 5;
        let s = flat_surface(rows, cols);
        let result = resample_surface(&s, rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                let orig = s.grid[[r, c]].unwrap();
                let res = result.grid[[r, c]].unwrap();
                let diff = (orig - res).norm();
                assert!(diff < 1e-4, "resample same-size mismatch at ({r},{c}): diff={diff}");
            }
        }
    }

    #[test]
    fn resample_double_size_4x_vertices() {
        let rows = 3;
        let cols = 4;
        let s = flat_surface(rows, cols);
        let result = resample_surface(&s, 2 * rows, 2 * cols);
        assert_eq!(result.rows(), 2 * rows);
        assert_eq!(result.cols(), 2 * cols);
        // On a flat grid with all valid vertices, all resampled positions should be valid.
        assert_eq!(count_valid(&result), 2 * rows * 2 * cols);
    }

    #[test]
    fn resample_to_smaller_keeps_corners() {
        // A 4x4 flat grid resampled to 2x2 should give corners equal to original corners.
        let s = flat_surface(4, 4);
        let result = resample_surface(&s, 2, 2);
        let tl = result.grid[[0, 0]].unwrap();
        let br = result.grid[[1, 1]].unwrap();
        assert!((tl - s.grid[[0, 0]].unwrap()).norm() < 1e-4);
        assert!((br - s.grid[[3, 3]].unwrap()).norm() < 1e-4);
    }

    #[test]
    fn resample_none_propagates() {
        let mut s = flat_surface(4, 4);
        // Remove top-left vertex — any resample cell needing it becomes None.
        s.grid[[0, 0]] = None;
        let result = resample_surface(&s, 4, 4);
        // Top-left corner requires grid[[0,0]] for bilinear → should be None.
        assert!(result.grid[[0, 0]].is_none());
    }

    #[test]
    fn resample_to_zero_returns_empty() {
        let s = flat_surface(3, 3);
        let result = resample_surface(&s, 0, 3);
        assert_eq!(result.rows(), 0);
        let result2 = resample_surface(&s, 3, 0);
        assert_eq!(result2.cols(), 0);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_decimate_vertex_count_bounded(
            rows in 2usize..8,
            cols in 2usize..8,
            ratio in 0.0f32..=1.0f32,
        ) {
            let s = flat_surface(rows, cols);
            let total = count_valid(&s);
            let result = decimate_surface(&s, ratio);
            let kept = count_valid(&result);
            let expected = (total as f32 * ratio).round() as usize;
            prop_assert!(
                (kept as i64 - expected as i64).abs() <= 1,
                "kept={kept}, expected={expected}"
            );
        }

        #[test]
        fn prop_subdivide_dimensions(rows in 1usize..6, cols in 1usize..6) {
            let s = flat_surface(rows, cols);
            let result = subdivide_surface(&s);
            prop_assert_eq!(result.rows(), 2 * rows - 1);
            prop_assert_eq!(result.cols(), 2 * cols - 1);
        }

        #[test]
        fn prop_resample_dimensions(
            src_r in 2usize..6,
            src_c in 2usize..6,
            dst_r in 1usize..8,
            dst_c in 1usize..8,
        ) {
            let s = flat_surface(src_r, src_c);
            let result = resample_surface(&s, dst_r, dst_c);
            prop_assert_eq!(result.rows(), dst_r);
            prop_assert_eq!(result.cols(), dst_c);
        }

        #[test]
        fn prop_resample_flat_no_distortion(
            rows in 2usize..6,
            cols in 2usize..6,
            new_rows in 2usize..8,
            new_cols in 2usize..8,
        ) {
            // A flat z=0 surface resampled to any size should remain at z=0.
            let s = flat_surface(rows, cols);
            let result = resample_surface(&s, new_rows, new_cols);
            for v in result.grid.iter().flatten() {
                prop_assert!((v.z).abs() < 1e-4, "z={} not flat", v.z);
            }
        }
    }
}
