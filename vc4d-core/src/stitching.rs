use crate::error::{Result, Vc4dError};
use crate::surface::{Surface, Vec3};

/// Result of stitching two surfaces together.
#[derive(Debug)]
pub struct StitchResult {
    pub merged: Surface,
    /// Grid cells in the merged surface that fell within the overlap region.
    pub overlap_region: Vec<(u32, u32)>,
    /// Cells where both surfaces were present but differed significantly (gap > max_gap).
    pub conflict_vertices: Vec<(u32, u32)>,
}

/// Stitch two surfaces that overlap in space.
///
/// The algorithm:
/// 1. Search for nearby vertex pairs within `max_gap * 2` (the search radius).
/// 2. Build the merged surface: start with surface `a`'s grid.
/// 3. For cells where only `b` has a vertex, copy it in.
/// 4. For overlap cells (gap <= max_gap), blend with a distance-based weight
///    that transitions smoothly over `blend_radius` grid steps.
/// 5. Cells where the gap exceeds `max_gap` (but within search radius) are
///    added to `conflict_vertices` — both surfaces present but disagree too much.
///
/// Returns `Vc4dError::NoOverlap` if no vertex pair is found within `max_gap * 2`.
pub fn stitch_surfaces(
    a: &Surface,
    b: &Surface,
    blend_radius: u32,
    max_gap: f32,
) -> Result<StitchResult> {
    // Search with a larger radius so we can detect conflicts (gap > max_gap but nearby).
    let search_radius = max_gap * 2.0;
    let pairs = find_overlap(a, b, search_radius);
    if pairs.is_empty() {
        return Err(Vc4dError::NoOverlap(max_gap));
    }

    // Determine merged grid size: encompass both surfaces.
    let rows = a.rows().max(b.rows());
    let cols = a.cols().max(b.cols());
    let mut merged = Surface::new(rows, cols, a.id.clone(), a.name.clone());

    // Copy a into merged.
    for r in 0..a.rows() {
        for c in 0..a.cols() {
            merged.grid[[r, c]] = a.grid[[r, c]];
            merged.mask[[r, c]] = a.mask[[r, c]];
        }
    }

    // Copy b cells that a doesn't have.
    for r in 0..b.rows() {
        for c in 0..b.cols() {
            if merged.grid[[r, c]].is_none() {
                merged.grid[[r, c]] = b.grid[[r, c]];
                merged.mask[[r, c]] = b.mask[[r, c]];
            }
        }
    }

    // Build lookup: for each (ra, ca) that has a match in b, record (rb, cb, pos_b).
    // We use the first match per a-cell.
    let mut a_to_b: std::collections::HashMap<(u32, u32), (u32, u32)> =
        std::collections::HashMap::new();
    for &(ra, ca, rb, cb) in &pairs {
        a_to_b.entry((ra, ca)).or_insert((rb, cb));
    }

    let mut overlap_region = Vec::new();
    let mut conflict_vertices = Vec::new();

    for (&(ra, ca), &(rb, cb)) in &a_to_b {
        let pos_a = match a.grid[[ra as usize, ca as usize]] {
            Some(p) => p,
            None => continue,
        };
        let pos_b = match b.grid[[rb as usize, cb as usize]] {
            Some(p) => p,
            None => continue,
        };

        let gap = (pos_a - pos_b).norm();
        overlap_region.push((ra, ca));

        if gap > max_gap {
            conflict_vertices.push((ra, ca));
            // Keep a's position — don't blend conflicts.
            continue;
        }

        // Blend weight: 0.5 at the overlap boundary, transitions over blend_radius.
        // Use a simple fixed 0.5 blend at the matched cell, ramping from 0 → 0.5
        // based on proximity to the boundary. For simplicity: weight = 0.5 at the
        // pair itself, multiplied by a smooth falloff based on blend_radius.
        let weight = compute_blend_weight(ra, ca, a, blend_radius);
        merged.grid[[ra as usize, ca as usize]] = Some(blend_vertex(pos_a, pos_b, weight));
    }

    overlap_region.sort_unstable();
    overlap_region.dedup();
    conflict_vertices.sort_unstable();
    conflict_vertices.dedup();

    Ok(StitchResult { merged, overlap_region, conflict_vertices })
}

/// Compute a blend weight for a vertex at (r, c) in surface `a`.
/// Returns a value in [0, 1] representing how much of surface `b` to use.
/// At the boundary edge the weight approaches 0.5; further into `a`-only territory
/// it ramps down toward 0 over `blend_radius` steps.
fn compute_blend_weight(r: u32, c: u32, a: &Surface, blend_radius: u32) -> f32 {
    if blend_radius == 0 {
        return 0.5;
    }

    // Measure distance to the nearest None neighbor in a (approximates the boundary).
    let rows = a.rows();
    let cols = a.cols();
    let ri = r as usize;
    let ci = c as usize;

    let mut min_dist = blend_radius + 1;
    'outer: for dr in 0..=blend_radius as usize {
        for dc in 0..=blend_radius as usize {
            let dist = (dr + dc) as u32;
            if dist > blend_radius {
                continue;
            }
            for (sr, sc) in [
                (ri.wrapping_sub(dr), ci.wrapping_sub(dc)),
                (ri.wrapping_sub(dr), ci + dc),
                (ri + dr, ci.wrapping_sub(dc)),
                (ri + dr, ci + dc),
            ] {
                if sr < rows && sc < cols && a.grid[[sr, sc]].is_none() {
                    if dist < min_dist {
                        min_dist = dist;
                    }
                    if min_dist == 0 {
                        break 'outer;
                    }
                }
            }
        }
    }

    // At boundary (dist=0): weight 0.5. At blend_radius steps away: weight 0.0.
    let t = (min_dist as f32 / blend_radius as f32).clamp(0.0, 1.0);
    0.5 * (1.0 - t)
}

/// Detect overlap between two surfaces.
/// Returns (row_a, col_a, row_b, col_b) tuples for vertex pairs closer than `threshold`.
pub fn find_overlap(a: &Surface, b: &Surface, threshold: f32) -> Vec<(u32, u32, u32, u32)> {
    let threshold_sq = threshold * threshold;
    let mut result = Vec::new();

    for ra in 0..a.rows() {
        for ca in 0..a.cols() {
            let Some(pa) = a.grid[[ra, ca]] else { continue };
            for rb in 0..b.rows() {
                for cb in 0..b.cols() {
                    let Some(pb) = b.grid[[rb, cb]] else { continue };
                    if (pa - pb).norm_squared() <= threshold_sq {
                        result.push((ra as u32, ca as u32, rb as u32, cb as u32));
                    }
                }
            }
        }
    }

    result
}

/// Blend two vertex positions linearly.
/// weight=0 → use a, weight=1 → use b.
fn blend_vertex(a: Vec3, b: Vec3, weight: f32) -> Vec3 {
    a * (1.0 - weight) + b * weight
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    fn flat_surface(rows: usize, cols: usize, z: f32) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, z));
            }
        }
        s
    }

    /// Stitch two half-surfaces that share an edge → merged covers both halves.
    #[test]
    fn stitch_two_halves_produces_complete_surface() {
        // Surface a: rows 0..5, cols 0..5 at z=0
        let a = flat_surface(5, 5, 0.0);
        // Surface b: rows 0..5, cols 5..10 — but stored as cols 0..5 at offset
        // Simpler: just two surfaces at same z, one with left half and one with right half.
        let mut left = Surface::new(5, 10, "l".into(), "l".into());
        let mut right = Surface::new(5, 10, "r".into(), "r".into());
        for r in 0..5 {
            for c in 0..5 {
                left.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
            for c in 5..10 {
                right.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }

        // They share no vertices, but we can stitch by giving a large threshold.
        // The boundary is at col 4 (left) and col 5 (right) — distance 1.0.
        let result = stitch_surfaces(&left, &right, 2, 1.5).expect("stitch should succeed");

        // Merged should cover all cols 0..10.
        let mut all_filled = true;
        for r in 0..5 {
            for c in 0..10 {
                if result.merged.grid[[r, c]].is_none() {
                    all_filled = false;
                }
            }
        }
        assert!(all_filled, "merged surface should have all vertices filled");
    }

    /// find_overlap detects close vertices correctly.
    #[test]
    fn find_overlap_detects_close_vertices() {
        let a = flat_surface(3, 3, 0.0);
        // b is slightly offset — same positions
        let b = flat_surface(3, 3, 0.0);
        let pairs = find_overlap(&a, &b, 0.1);
        // Every vertex in a matches the same vertex in b (distance 0)
        assert_eq!(pairs.len(), 9, "all 9 vertices should be paired");
    }

    /// find_overlap returns empty when surfaces are far apart.
    #[test]
    fn find_overlap_no_match_when_far() {
        let a = flat_surface(3, 3, 0.0);
        let b = flat_surface(3, 3, 100.0); // far away in z
        let pairs = find_overlap(&a, &b, 1.0);
        assert!(pairs.is_empty(), "surfaces at z=0 and z=100 should not overlap");
    }

    /// No-overlap returns Err(NoOverlap).
    #[test]
    fn no_overlap_returns_error() {
        let a = flat_surface(3, 3, 0.0);
        let b = flat_surface(3, 3, 100.0);
        let result = stitch_surfaces(&a, &b, 2, 1.0);
        assert!(result.is_err());
        match result.unwrap_err() {
            Vc4dError::NoOverlap(_) => {}
            e => panic!("expected NoOverlap, got {:?}", e),
        }
    }

    /// blend_vertex at weight=0.5 is the midpoint.
    #[test]
    fn blend_midpoint() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(4.0, 4.0, 4.0);
        let mid = blend_vertex(a, b, 0.5);
        let expected = Vec3::new(2.0, 2.0, 2.0);
        assert!((mid - expected).norm() < 1e-5, "blend at 0.5 should be midpoint");
    }

    /// blend_vertex at weight=0 returns a.
    #[test]
    fn blend_weight_zero_returns_a() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(7.0, 8.0, 9.0);
        let result = blend_vertex(a, b, 0.0);
        assert!((result - a).norm() < 1e-5);
    }

    /// blend_vertex at weight=1 returns b.
    #[test]
    fn blend_weight_one_returns_b() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(7.0, 8.0, 9.0);
        let result = blend_vertex(a, b, 1.0);
        assert!((result - b).norm() < 1e-5);
    }

    /// Conflicting vertices are flagged when the matched pair gap exceeds max_gap.
    ///
    /// stitch_surfaces searches with radius = max_gap * 2, so pairs within [max_gap, max_gap*2]
    /// are found but flagged as conflicts rather than blended.
    #[test]
    fn conflicts_flagged_for_large_gap() {
        // Most vertices at z=0 (gap=0), one vertex in b at z=1.5 (gap=1.5).
        // With max_gap=1.0: search_radius=2.0 finds the z=1.5 vertex,
        // but gap=1.5 > max_gap=1.0 → conflict.
        let mut a = Surface::new(3, 3, "a".into(), "a".into());
        let mut b = Surface::new(3, 3, "b".into(), "b".into());
        for r in 0..3usize {
            for c in 0..3usize {
                a.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
                b.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        // Move b[1][1] so gap = 1.5 (within search_radius=2.0, exceeds max_gap=1.0).
        b.grid[[1, 1]] = Some(Vec3::new(1.0, 1.0, 1.5));

        let result = stitch_surfaces(&a, &b, 1, 1.0).expect("should stitch");
        assert!(
            result.conflict_vertices.contains(&(1, 1)),
            "vertex (1,1) with gap=1.5 > max_gap=1.0 should be a conflict"
        );
        assert!(!result.overlap_region.is_empty());
    }

    /// Merged surface has correct dimensions (max of both).
    #[test]
    fn merged_dimensions_are_max_of_both() {
        let a = flat_surface(4, 6, 0.0);
        let b = flat_surface(5, 4, 0.0);
        let result = stitch_surfaces(&a, &b, 1, 1.0).expect("stitch should succeed");
        assert_eq!(result.merged.rows(), 5);
        assert_eq!(result.merged.cols(), 6);
    }
}
