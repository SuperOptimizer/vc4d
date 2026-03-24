use ndarray::Array2;

use crate::surface::{Surface, Vec3};

// ---------------------------------------------------------------------------
// SurfaceDiff
// ---------------------------------------------------------------------------

/// Difference metrics between two surfaces compared vertex-by-vertex.
pub struct SurfaceDiff {
    /// Mean vertex-to-vertex distance (paired by grid position).
    pub mean_distance: f64,
    /// Worst-case vertex-to-vertex distance.
    pub max_distance: f64,
    /// Root-mean-square vertex-to-vertex distance.
    pub rms_distance: f64,
    /// One-sided Hausdorff distance: max over a-vertices of min distance to any b-vertex.
    pub hausdorff_distance: f64,
    /// Fraction of grid positions where both surfaces have a valid vertex, in [0, 1].
    pub overlap_percent: f32,
    /// Number of paired vertices with distance > `threshold`.
    pub displaced_vertices: usize,
}

/// Compare two surfaces vertex-by-vertex at matching grid positions.
///
/// Surfaces must have the same shape. Positions where either surface has `None`
/// are excluded from paired metrics but counted against `overlap_percent`.
///
/// `threshold` (in world units) controls the `displaced_vertices` count.
pub fn compare_surfaces(a: &Surface, b: &Surface, threshold: f32) -> SurfaceDiff {
    assert_eq!(
        (a.rows(), a.cols()),
        (b.rows(), b.cols()),
        "compare_surfaces: surfaces must have the same shape"
    );

    let rows = a.rows();
    let cols = a.cols();
    let total = rows * cols;

    let mut sum_dist = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_dist = 0.0f64;
    let mut paired = 0usize;
    let mut displaced = 0usize;

    // Collect all valid b-vertices for Hausdorff.
    let b_verts: Vec<Vec3> = (0..rows)
        .flat_map(|r| (0..cols).filter_map(move |c| b.grid[[r, c]]))
        .collect();

    let mut hausdorff = 0.0f64;

    for r in 0..rows {
        for c in 0..cols {
            let (Some(va), Some(vb)) = (a.grid[[r, c]], b.grid[[r, c]]) else {
                continue;
            };
            let d = (va - vb).norm() as f64;
            sum_dist += d;
            sum_sq += d * d;
            if d > max_dist {
                max_dist = d;
            }
            if d > threshold as f64 {
                displaced += 1;
            }
            paired += 1;

            // Hausdorff: distance from va to nearest b-vertex.
            let min_b = b_verts
                .iter()
                .map(|&bv| (va - bv).norm() as f64)
                .fold(f64::INFINITY, f64::min);
            if min_b > hausdorff {
                hausdorff = min_b;
            }
        }
    }

    let (mean, rms) = if paired > 0 {
        (sum_dist / paired as f64, (sum_sq / paired as f64).sqrt())
    } else {
        (0.0, 0.0)
    };

    // Hausdorff falls back to 0 when there are no b-vertices.
    if hausdorff == f64::INFINITY {
        hausdorff = 0.0;
    }

    SurfaceDiff {
        mean_distance: mean,
        max_distance: max_dist,
        rms_distance: rms,
        hausdorff_distance: hausdorff,
        overlap_percent: if total > 0 { paired as f32 / total as f32 } else { 0.0 },
        displaced_vertices: displaced,
    }
}

// ---------------------------------------------------------------------------
// QualityScore
// ---------------------------------------------------------------------------

/// Geometric quality score for a surface.
pub struct QualityScore {
    /// Smoothness in [0, 1]: 1 = perfectly smooth (zero Laplacian), 0 = maximally rough.
    pub smoothness: f32,
    /// Regularity in [0, 1]: 1 = perfectly uniform grid spacing, 0 = highly irregular.
    pub regularity: f32,
    /// Completeness in [0, 1]: fraction of grid positions that hold a valid vertex.
    pub completeness: f32,
    /// Weighted overall score: 0.4 * smoothness + 0.3 * regularity + 0.3 * completeness.
    pub overall: f32,
}

/// Compute geometric quality metrics for a surface.
pub fn score_surface_quality(surface: &Surface) -> QualityScore {
    let rows = surface.rows();
    let cols = surface.cols();
    let total = rows * cols;

    // --- Completeness ---
    let valid: usize = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| surface.grid[[r, c]].is_some() as usize))
        .sum();
    let completeness = if total > 0 { valid as f32 / total as f32 } else { 0.0 };

    // --- Smoothness via discrete Laplacian magnitude ---
    // For each interior vertex with all 4 cardinal neighbours present,
    // compute |v - mean(neighbours)|. Normalise by the mean edge length so the
    // score is scale-independent.
    let mut lap_sum = 0.0f32;
    let mut lap_count = 0usize;
    let mut edge_sum = 0.0f32;
    let mut edge_count = 0usize;

    for r in 0..rows {
        for c in 0..cols {
            let Some(v) = surface.grid[[r, c]] else { continue };

            // Collect cardinal neighbors.
            let mut nbrs: Vec<Vec3> = Vec::with_capacity(4);
            if r > 0 { if let Some(n) = surface.grid[[r - 1, c]] { nbrs.push(n); } }
            if r + 1 < rows { if let Some(n) = surface.grid[[r + 1, c]] { nbrs.push(n); } }
            if c > 0 { if let Some(n) = surface.grid[[r, c - 1]] { nbrs.push(n); } }
            if c + 1 < cols { if let Some(n) = surface.grid[[r, c + 1]] { nbrs.push(n); } }

            if nbrs.len() == 4 {
                let mean = nbrs.iter().fold(Vec3::zeros(), |acc, &n| acc + n) / 4.0;
                lap_sum += (v - mean).norm();
                lap_count += 1;
            }

            // Accumulate edge lengths for normalization.
            for n in &nbrs {
                edge_sum += (v - n).norm();
                edge_count += 1;
            }
        }
    }

    let smoothness = if lap_count > 0 && edge_count > 0 {
        let mean_edge = edge_sum / edge_count as f32;
        let mean_lap = lap_sum / lap_count as f32;
        // Normalize: a perfect flat surface → lap=0 → score=1.
        // Clamp so noisy surfaces don't go below 0.
        (1.0 - (mean_lap / (mean_edge + f32::EPSILON)).min(1.0)).max(0.0)
    } else {
        1.0 // not enough neighbours to measure — treat as smooth
    };

    // --- Regularity: coefficient of variation of edge lengths ---
    // Low CV → uniform spacing → high regularity.
    let regularity = if edge_count > 1 {
        let mean_edge = edge_sum / edge_count as f32;
        let var: f32 = {
            let mut s = 0.0f32;
            for r in 0..rows {
                for c in 0..cols {
                    let Some(v) = surface.grid[[r, c]] else { continue };
                    let check = |nr: usize, nc: usize| {
                        surface.grid[[nr, nc]].map(|n| (v - n).norm())
                    };
                    let mut local = Vec::new();
                    if r + 1 < rows { if let Some(l) = check(r + 1, c) { local.push(l); } }
                    if c + 1 < cols { if let Some(l) = check(r, c + 1) { local.push(l); } }
                    for l in local {
                        let d = l - mean_edge;
                        s += d * d;
                    }
                }
            }
            s / edge_count as f32
        };
        let cv = var.sqrt() / (mean_edge + f32::EPSILON);
        // CV=0 → perfectly regular → score=1; clamp at 0.
        (1.0 - cv.min(1.0)).max(0.0)
    } else {
        1.0
    };

    let overall = 0.4 * smoothness + 0.3 * regularity + 0.3 * completeness;

    QualityScore { smoothness, regularity, completeness, overall }
}

// ---------------------------------------------------------------------------
// Vertex error map
// ---------------------------------------------------------------------------

/// Generate a per-vertex error map between two surfaces.
///
/// Returns an `Array2<Option<f32>>` with the same shape as the inputs.
/// Each cell contains the Euclidean distance between the two vertices at that
/// grid position, or `None` if either surface has no vertex there.
///
/// Panics if the two surfaces have different shapes.
pub fn vertex_error_map(a: &Surface, b: &Surface) -> Array2<Option<f32>> {
    assert_eq!(
        (a.rows(), a.cols()),
        (b.rows(), b.cols()),
        "vertex_error_map: surfaces must have the same shape"
    );
    let rows = a.rows();
    let cols = a.cols();
    let mut map = Array2::from_elem((rows, cols), None);
    for r in 0..rows {
        for c in 0..cols {
            if let (Some(va), Some(vb)) = (a.grid[[r, c]], b.grid[[r, c]]) {
                map[[r, c]] = Some((va - vb).norm());
            }
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    fn make_surface(rows: usize, cols: usize, pos: impl Fn(usize, usize) -> Vec3) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(pos(r, c));
            }
        }
        s
    }

    fn flat(rows: usize, cols: usize) -> Surface {
        make_surface(rows, cols, |r, c| Vec3::new(c as f32, r as f32, 0.0))
    }

    #[test]
    fn identical_surfaces_zero_diff() {
        let a = flat(8, 8);
        let b = flat(8, 8);
        let diff = compare_surfaces(&a, &b, 0.1);
        assert!(diff.mean_distance < 1e-6);
        assert!(diff.max_distance < 1e-6);
        assert!(diff.rms_distance < 1e-6);
        assert!(diff.hausdorff_distance < 1e-6);
        assert_eq!(diff.displaced_vertices, 0);
        assert!((diff.overlap_percent - 1.0).abs() < 1e-6);
    }

    #[test]
    fn uniform_shift_matches_shift_distance() {
        let a = flat(8, 8);
        // Shift all vertices by (0, 0, 5.0).
        let b = make_surface(8, 8, |r, c| Vec3::new(c as f32, r as f32, 5.0));
        let diff = compare_surfaces(&a, &b, 1.0);
        assert!((diff.mean_distance - 5.0).abs() < 1e-4,
            "mean_distance should be 5.0, got {}", diff.mean_distance);
        assert!((diff.max_distance - 5.0).abs() < 1e-4);
        assert!((diff.rms_distance - 5.0).abs() < 1e-4);
        assert_eq!(diff.displaced_vertices, 8 * 8); // all exceed threshold=1.0
    }

    #[test]
    fn threshold_counts_displaced_correctly() {
        let a = flat(4, 4);
        // Only corner (0,0) is displaced by 2.0; rest by 0.
        let mut b = flat(4, 4);
        b.grid[[0, 0]] = Some(Vec3::new(0.0, 0.0, 2.0));
        let diff = compare_surfaces(&a, &b, 1.0);
        assert_eq!(diff.displaced_vertices, 1);
    }

    #[test]
    fn overlap_percent_with_holes() {
        let a = flat(4, 4);
        let mut b = flat(4, 4);
        // Remove 4 vertices from b.
        for c in 0..4usize { b.grid[[0, c]] = None; }
        let diff = compare_surfaces(&a, &b, 0.1);
        // 12 of 16 positions are paired.
        assert!((diff.overlap_percent - 12.0 / 16.0).abs() < 1e-5);
    }

    #[test]
    fn vertex_error_map_correct_values() {
        let a = flat(4, 4);
        let b = make_surface(4, 4, |r, c| Vec3::new(c as f32, r as f32, 1.0));
        let map = vertex_error_map(&a, &b);
        for r in 0..4usize {
            for c in 0..4usize {
                let err = map[[r, c]].expect("all vertices present");
                assert!((err - 1.0).abs() < 1e-5, "error should be 1.0, got {err}");
            }
        }
    }

    #[test]
    fn vertex_error_map_none_where_missing() {
        let a = flat(4, 4);
        let mut b = flat(4, 4);
        b.grid[[2, 2]] = None;
        let map = vertex_error_map(&a, &b);
        assert!(map[[2, 2]].is_none());
        assert!(map[[0, 0]].is_some());
    }

    #[test]
    fn quality_flat_grid_is_high() {
        let s = flat(10, 10);
        let q = score_surface_quality(&s);
        assert!(q.completeness > 0.99, "completeness={}", q.completeness);
        assert!(q.smoothness > 0.95, "smoothness={}", q.smoothness);
        assert!(q.overall > 0.90, "overall={}", q.overall);
    }

    #[test]
    fn quality_random_noise_is_lower_than_flat() {
        let flat_q = score_surface_quality(&flat(10, 10));
        // Build a noisy surface with large per-vertex z perturbations.
        let noisy = make_surface(10, 10, |r, c| {
            // Alternate z between 0 and 5 in a checkerboard pattern.
            let z = if (r + c) % 2 == 0 { 0.0 } else { 5.0 };
            Vec3::new(c as f32, r as f32, z)
        });
        let noisy_q = score_surface_quality(&noisy);
        assert!(noisy_q.smoothness < flat_q.smoothness,
            "noisy smoothness {} should be < flat smoothness {}", noisy_q.smoothness, flat_q.smoothness);
        assert!(noisy_q.overall < flat_q.overall,
            "noisy overall {} should be < flat overall {}", noisy_q.overall, flat_q.overall);
    }

    #[test]
    fn quality_completeness_reflects_holes() {
        let mut s = flat(4, 4);
        // Remove half the vertices.
        for r in 0..4usize {
            for c in 0..4usize {
                if (r + c) % 2 == 0 { s.grid[[r, c]] = None; }
            }
        }
        let q = score_surface_quality(&s);
        assert!((q.completeness - 0.5).abs() < 0.1,
            "completeness should be ~0.5, got {}", q.completeness);
    }

    #[test]
    fn quality_empty_surface_does_not_panic() {
        let s = Surface::new(0, 0, "t".into(), "t".into());
        let q = score_surface_quality(&s);
        assert_eq!(q.completeness, 0.0);
    }

    #[test]
    fn compare_surfaces_empty_both() {
        let a = flat(4, 4);
        let mut b = flat(4, 4);
        for r in 0..4usize { for c in 0..4usize { b.grid[[r, c]] = None; } }
        let diff = compare_surfaces(&a, &b, 0.1);
        assert_eq!(diff.overlap_percent, 0.0);
        assert_eq!(diff.mean_distance, 0.0);
        assert_eq!(diff.displaced_vertices, 0);
    }

    #[test]
    #[should_panic]
    fn compare_surfaces_different_shapes_panics() {
        let a = flat(4, 4);
        let b = flat(5, 4);
        let _ = compare_surfaces(&a, &b, 0.1);
    }
}
