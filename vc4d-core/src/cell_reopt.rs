/// Cell reoptimization — auto-fix bad growth regions.
///
/// Identifies connected unapproved regions, generates correction points
/// from the approved boundary, and optionally runs a growth pass.
use crate::approval::ApprovalMask;
use crate::growth::{grow, GrowthConfig};
use crate::points::CorrectionSet;
use crate::surface::{Surface, Vec3};

/// Result of a cell reoptimization pass.
pub struct CellReoptResult {
    /// Vertices inside the unapproved region (flood-fill interior).
    pub region_vertices: Vec<(u32, u32)>,
    /// Approved vertices directly adjacent to the unapproved region.
    pub boundary_vertices: Vec<(u32, u32)>,
    /// Auto-generated correction points targeting the approved boundary.
    pub corrections: CorrectionSet,
}

/// Flood-fill from `(seed_row, seed_col)` to find the connected unapproved
/// region. 4-connectivity. Stops at approved vertices (those become boundary).
///
/// Returns `(region, boundary)` where:
/// - `region` — all non-approved vertices reachable from the seed.
/// - `boundary` — approved vertices adjacent to the region.
pub fn find_unapproved_region(
    mask: &ApprovalMask,
    seed_row: u32,
    seed_col: u32,
) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let rows = mask.rows();
    let cols = mask.cols();

    if rows == 0 || cols == 0 {
        return (vec![], vec![]);
    }

    let sr = seed_row as usize;
    let sc = seed_col as usize;
    if sr >= rows || sc >= cols {
        return (vec![], vec![]);
    }

    // If the seed itself is approved, no unapproved region to find.
    if mask.is_approved(seed_row, seed_col) {
        return (vec![], vec![]);
    }

    let mut visited = vec![false; rows * cols];
    let mut region: Vec<(u32, u32)> = Vec::new();
    let mut boundary_set: std::collections::BTreeSet<(u32, u32)> = Default::default();

    let mut queue = std::collections::VecDeque::new();
    queue.push_back((sr, sc));
    visited[sr * cols + sc] = true;

    while let Some((r, c)) = queue.pop_front() {
        region.push((r as u32, c as u32));

        // Check 4-connected neighbours.
        let neighbours: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for (dr, dc) in neighbours {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || nr >= rows as isize || nc >= cols as isize {
                continue;
            }
            let nr = nr as usize;
            let nc = nc as usize;
            if visited[nr * cols + nc] {
                continue;
            }
            if mask.is_approved(nr as u32, nc as u32) {
                // Approved neighbour → boundary.
                boundary_set.insert((nr as u32, nc as u32));
                // Don't enqueue; we don't expand through approved vertices.
                // Mark visited so we don't add it to boundary_set multiple times
                // (BTreeSet handles dedup, but still avoid re-processing).
            } else {
                visited[nr * cols + nc] = true;
                queue.push_back((nr, nc));
            }
        }
    }

    let boundary: Vec<(u32, u32)> = boundary_set.into_iter().collect();
    (region, boundary)
}

/// Auto-generate correction points for a region.
///
/// For each boundary vertex, the target position is the average of its
/// approved grid-neighbours' current 3D positions. This pulls the
/// re-grown surface toward the approved boundary geometry.
pub fn generate_corrections(
    surface: &Surface,
    mask: &ApprovalMask,
    boundary: &[(u32, u32)],
) -> CorrectionSet {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut cs = CorrectionSet::default();

    for &(r, c) in boundary {
        let ru = r as usize;
        let cu = c as usize;

        // Collect the 3D positions of approved 4-neighbours.
        let mut sum = Vec3::zeros();
        let mut count = 0u32;

        let neighbours: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for (dr, dc) in neighbours {
            let nr = ru as isize + dr;
            let nc = cu as isize + dc;
            if nr < 0 || nc < 0 || nr >= rows as isize || nc >= cols as isize {
                continue;
            }
            let nr = nr as usize;
            let nc = nc as usize;
            if mask.is_approved(nr as u32, nc as u32) {
                if let Some(pos) = surface.grid[[nr, nc]] {
                    sum += pos;
                    count += 1;
                }
            }
        }

        if count > 0 {
            let avg = sum / count as f32;
            cs.add(r, c, [avg.x, avg.y, avg.z]);
        } else if let Some(pos) = surface.grid[[ru, cu]] {
            // No approved neighbours with positions — use the vertex's own position.
            cs.add(r, c, [pos.x, pos.y, pos.z]);
        }
    }

    cs
}

/// Full cell reoptimization pipeline:
/// 1. Flood-fill the unapproved region from the seed.
/// 2. Generate corrections from the approved boundary.
/// 3. Run a growth pass over the surface.
pub fn reoptimize_cell(
    surface: &Surface,
    mask: &ApprovalMask,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    seed_row: u32,
    seed_col: u32,
    growth_config: &GrowthConfig,
) -> CellReoptResult {
    let (region_vertices, boundary_vertices) = find_unapproved_region(mask, seed_row, seed_col);
    let corrections = generate_corrections(surface, mask, &boundary_vertices);

    // Apply corrections to a mutable copy and grow.
    let mut working = clone_surface(surface);
    corrections.apply_to_surface(&mut working);
    let _grown = grow(&working, volume_sampler, growth_config);

    CellReoptResult { region_vertices, boundary_vertices, corrections }
}

fn clone_surface(s: &Surface) -> Surface {
    let mut out = Surface::new(s.rows(), s.cols(), s.id.clone(), s.name.clone());
    out.grid.clone_from(&s.grid);
    out.mask.clone_from(&s.mask);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::ApprovalMask;
    use crate::surface::{Surface, Vec3};

    fn flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    // ── find_unapproved_region ────────────────────────────────────────────────

    #[test]
    fn flood_fill_fully_unapproved_returns_whole_surface() {
        let mask = ApprovalMask::new(4, 5);
        let (region, boundary) = find_unapproved_region(&mask, 0, 0);
        assert_eq!(region.len(), 4 * 5, "expected all vertices in region");
        assert!(boundary.is_empty(), "no approved border → no boundary");
    }

    #[test]
    fn flood_fill_stops_at_approved_border() {
        // Approve the entire border of a 5×5 grid, leave interior unapproved.
        let rows = 5usize;
        let cols = 5usize;
        let mut mask = ApprovalMask::new(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                if r == 0 || r == rows - 1 || c == 0 || c == cols - 1 {
                    mask.approve_region(r as u32, c as u32, 0);
                }
            }
        }
        // Interior = 3×3 = 9 vertices
        let (region, boundary) = find_unapproved_region(&mask, 2, 2);
        assert_eq!(region.len(), 9, "interior should be 3×3 = 9, got {}", region.len());
        // Boundary should contain the inner ring of the border
        assert!(!boundary.is_empty(), "boundary should not be empty");
        for &(r, c) in &boundary {
            assert!(mask.is_approved(r, c), "boundary vertex ({r},{c}) must be approved");
        }
    }

    #[test]
    fn flood_fill_seed_already_approved_returns_empty() {
        let mut mask = ApprovalMask::new(4, 4);
        mask.approve_region(2, 2, 0);
        let (region, boundary) = find_unapproved_region(&mask, 2, 2);
        assert!(region.is_empty());
        assert!(boundary.is_empty());
    }

    #[test]
    fn flood_fill_out_of_bounds_seed_returns_empty() {
        let mask = ApprovalMask::new(3, 3);
        let (region, boundary) = find_unapproved_region(&mask, 10, 10);
        assert!(region.is_empty());
        assert!(boundary.is_empty());
    }

    #[test]
    fn flood_fill_zero_size_mask_returns_empty() {
        let mask = ApprovalMask::new(0, 0);
        let (region, boundary) = find_unapproved_region(&mask, 0, 0);
        assert!(region.is_empty());
        assert!(boundary.is_empty());
    }

    #[test]
    fn flood_fill_does_not_cross_approved_diagonal() {
        // Diagonal approved vertices don't block flood-fill (4-connectivity).
        // Approve a single vertex in the middle; fill from the corner.
        let mut mask = ApprovalMask::new(3, 3);
        mask.approve_region(1, 1, 0); // centre
        let (region, _boundary) = find_unapproved_region(&mask, 0, 0);
        // Corner (0,0) can reach (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), (2,2)
        // but NOT (1,1) which is approved — so 8 vertices.
        assert_eq!(region.len(), 8, "got {}", region.len());
    }

    #[test]
    fn boundary_vertices_are_approved() {
        let mut mask = ApprovalMask::new(5, 5);
        // Approve a 1-thick border.
        for i in 0..5u32 {
            mask.approve_region(0, i, 0);
            mask.approve_region(4, i, 0);
            mask.approve_region(i, 0, 0);
            mask.approve_region(i, 4, 0);
        }
        let (_region, boundary) = find_unapproved_region(&mask, 2, 2);
        for &(r, c) in &boundary {
            assert!(mask.is_approved(r, c), "boundary ({r},{c}) not approved");
        }
    }

    // ── generate_corrections ─────────────────────────────────────────────────

    #[test]
    fn corrections_placed_at_boundary_vertices() {
        let surface = flat_surface(4, 4);
        let mut mask = ApprovalMask::new(4, 4);
        // Approve the whole top row.
        for c in 0..4u32 { mask.approve_region(0, c, 0); }
        let boundary = vec![(0u32, 1u32), (0u32, 2u32)];
        let cs = generate_corrections(&surface, &mask, &boundary);
        // Each boundary vertex should have a correction.
        for &(r, c) in &boundary {
            assert!(
                cs.corrections.iter().any(|corr| corr.grid_row == r && corr.grid_col == c),
                "missing correction for ({r},{c})"
            );
        }
    }

    #[test]
    fn corrections_empty_boundary_gives_empty_set() {
        let surface = flat_surface(3, 3);
        let mask = ApprovalMask::new(3, 3);
        let cs = generate_corrections(&surface, &mask, &[]);
        assert!(cs.corrections.is_empty());
    }

    #[test]
    fn corrections_target_near_boundary() {
        // Simple 1D case: two approved columns on the left, one unapproved on the right.
        // Boundary is column 1 (approved, adjacent to unapproved col 2).
        // grid: col 0 = approved, col 1 = approved, col 2 = unapproved
        // Surface positions: (r, c, 0).
        let rows = 3usize;
        let cols = 3usize;
        let surface = flat_surface(rows, cols);
        let mut mask = ApprovalMask::new(rows, cols);
        for r in 0..rows as u32 {
            mask.approve_region(r, 0, 0);
            mask.approve_region(r, 1, 0);
        }
        let boundary = vec![(1u32, 1u32)]; // centre-left of col 1
        let cs = generate_corrections(&surface, &mask, &boundary);
        let corr = cs.corrections.iter().find(|c| c.grid_row == 1 && c.grid_col == 1).unwrap();
        // Target should be near the average of approved neighbours of (1,1):
        // (0,1), (2,1), (1,0) — all approved. Avg x ≈ (1+1+0)/3 = 0.67, y ≈ (0+2+1)/3 = 1.
        // col = x, row = y in our flat_surface.
        assert!(
            corr.target_position[0] >= 0.0 && corr.target_position[0] <= 2.0,
            "target x out of range: {:?}", corr.target_position
        );
    }

    // ── reoptimize_cell ───────────────────────────────────────────────────────

    #[test]
    fn reoptimize_returns_non_empty_result_for_unapproved_surface() {
        let surface = flat_surface(4, 4);
        let mask = ApprovalMask::new(4, 4);
        let sampler = |_pos: [f32; 3]| 0.0f32;
        let config = GrowthConfig::default();
        let result = reoptimize_cell(&surface, &mask, &sampler, 0, 0, &config);
        assert!(!result.region_vertices.is_empty(), "region should not be empty");
        assert_eq!(result.region_vertices.len(), 4 * 4);
    }

    #[test]
    fn reoptimize_with_approved_border_has_boundary_and_corrections() {
        let surface = flat_surface(5, 5);
        let mut mask = ApprovalMask::new(5, 5);
        for i in 0..5u32 {
            mask.approve_region(0, i, 0);
            mask.approve_region(4, i, 0);
            mask.approve_region(i, 0, 0);
            mask.approve_region(i, 4, 0);
        }
        let sampler = |_: [f32; 3]| 0.0f32;
        let config = GrowthConfig::default();
        let result = reoptimize_cell(&surface, &mask, &sampler, 2, 2, &config);
        assert!(!result.boundary_vertices.is_empty(), "should have boundary");
        assert!(!result.corrections.corrections.is_empty(), "should have corrections");
    }
}
