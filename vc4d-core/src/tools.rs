use crate::surface::{SegmentationTool, Surface, SurfaceEdit, Vec3, WorldPos};

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Brute-force scan for the nearest grid vertex to a world position.
pub fn find_nearest_vertex(surface: &Surface, pos: WorldPos) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32, f32)> = None;
    for r in 0..surface.rows() {
        for c in 0..surface.cols() {
            if let Some(v) = surface.grid[[r, c]] {
                let d = (v - pos.0).norm_squared();
                let better = best.map_or(true, |(_, _, bd)| d < bd);
                if better {
                    best = Some((r as u32, c as u32, d));
                }
            }
        }
    }
    best.map(|(r, c, _)| (r, c))
}

/// Returns all vertices within `radius` of the grid vertex at `(center_row, center_col)`.
/// Result is `(row, col, dist_sq)`.
pub fn vertices_within_radius(
    surface: &Surface,
    center_row: u32,
    center_col: u32,
    radius: f32,
) -> Vec<(u32, u32, f32)> {
    let center_pos = match surface.grid[[center_row as usize, center_col as usize]] {
        Some(p) => p,
        None => return Vec::new(),
    };
    let r_sq = radius * radius;
    let mut out = Vec::new();
    for r in 0..surface.rows() {
        for c in 0..surface.cols() {
            if let Some(v) = surface.grid[[r, c]] {
                let d = (v - center_pos).norm_squared();
                if d <= r_sq {
                    out.push((r as u32, c as u32, d));
                }
            }
        }
    }
    out
}

/// Gaussian falloff: exp(-dist_sq / (2 * sigma^2)).
pub fn gaussian_falloff(dist_sq: f32, sigma: f32) -> f32 {
    if sigma <= 0.0 {
        if dist_sq == 0.0 { 1.0 } else { 0.0 }
    } else {
        (-dist_sq / (2.0 * sigma * sigma)).exp()
    }
}

/// Estimate surface normal at `(row, col)` from cross product of grid neighbors.
/// Falls back to Z-up if neighbors are missing.
pub fn estimate_normal(surface: &Surface, row: u32, col: u32) -> Vec3 {
    estimate_normal_fn(surface, row, col)
}

// ---------------------------------------------------------------------------
// BrushTool
// ---------------------------------------------------------------------------

pub struct BrushTool {
    pub radius: f32,
    pub sigma: f32,
    /// Center vertex locked when pointer went down.
    center: Option<(u32, u32)>,
}

impl BrushTool {
    pub fn new(radius: f32, sigma: f32) -> Self {
        Self { radius, sigma, center: None }
    }
}

impl SegmentationTool for BrushTool {
    fn on_pointer_down(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit> {
        self.center = find_nearest_vertex(surface, pos);
        Vec::new()
    }

    fn on_pointer_move(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit> {
        let (cr, cc) = match self.center {
            Some(c) => c,
            None => return Vec::new(),
        };
        // Re-find the nearest vertex to current pointer to use as the brush origin.
        let (br, bc) = match find_nearest_vertex(surface, pos) {
            Some(v) => v,
            None => return Vec::new(),
        };
        let nearby = vertices_within_radius(surface, br, bc, self.radius);
        if nearby.is_empty() {
            return Vec::new();
        }
        let _ = (cr, cc); // center was locked; nearby is relative to current pos
        let mut vertices = Vec::with_capacity(nearby.len());
        let mut offsets = Vec::with_capacity(nearby.len());
        let mut falloff = Vec::with_capacity(nearby.len());
        for (r, c, d) in nearby {
            let f = gaussian_falloff(d, self.sigma);
            vertices.push((r, c));
            offsets.push([0.0f32, 0.0, 1.0]); // displace along Z
            falloff.push(f);
        }
        vec![SurfaceEdit::Displace { vertices, offsets, falloff }]
    }

    fn on_pointer_up(&mut self) -> Vec<SurfaceEdit> {
        self.center = None;
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// LineTool
// ---------------------------------------------------------------------------

pub struct LineTool {
    pub radius: f32,
    pub sigma: f32,
    start: Option<WorldPos>,
}

impl LineTool {
    pub fn new(radius: f32, sigma: f32) -> Self {
        Self { radius, sigma, start: None }
    }
}

/// Distance squared from point `p` to the segment `(a, b)`.
fn dist_sq_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.norm_squared();
    if len_sq < f32::EPSILON {
        return (p - a).norm_squared();
    }
    let t = ((p - a).dot(&ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p - closest).norm_squared()
}

impl SegmentationTool for LineTool {
    fn on_pointer_down(&mut self, pos: WorldPos, _surface: &Surface) -> Vec<SurfaceEdit> {
        self.start = Some(pos);
        Vec::new()
    }

    fn on_pointer_move(&mut self, _pos: WorldPos, _surface: &Surface) -> Vec<SurfaceEdit> {
        // Preview only — no edits during drag.
        Vec::new()
    }

    fn on_pointer_up(&mut self) -> Vec<SurfaceEdit> {
        // on_pointer_up doesn't receive a position or surface; callers must call
        // on_pointer_move with the final position first, then on_pointer_up.
        // We can't produce edits here without the surface. Clear state.
        self.start = None;
        Vec::new()
    }
}

impl LineTool {
    /// Finalise the line stroke. Call this instead of `on_pointer_up` when the
    /// caller has the final world position and surface available.
    pub fn finish(&mut self, end: WorldPos, surface: &Surface) -> Vec<SurfaceEdit> {
        let start = match self.start.take() {
            Some(s) => s,
            None => return Vec::new(),
        };
        let r_sq = self.radius * self.radius;
        let mut vertices = Vec::new();
        let mut offsets = Vec::new();
        let mut falloff = Vec::new();
        for r in 0..surface.rows() {
            for c in 0..surface.cols() {
                if let Some(v) = surface.grid[[r, c]] {
                    let d = dist_sq_to_segment(v, start.0, end.0);
                    if d <= r_sq {
                        let f = gaussian_falloff(d, self.sigma);
                        vertices.push((r as u32, c as u32));
                        offsets.push([0.0f32, 0.0, 1.0]);
                        falloff.push(f);
                    }
                }
            }
        }
        if vertices.is_empty() {
            return Vec::new();
        }
        vec![SurfaceEdit::Displace { vertices, offsets, falloff }]
    }
}

// ---------------------------------------------------------------------------
// PushPullTool
// ---------------------------------------------------------------------------

pub struct PushPullTool {
    pub radius: f32,
    pub sigma: f32,
    pub step: f32,
    center: Option<(u32, u32)>,
    normal: Option<Vec3>,
}

impl PushPullTool {
    pub fn new(radius: f32, sigma: f32, step: f32) -> Self {
        Self { radius, sigma, step, center: None, normal: None }
    }
}

impl SegmentationTool for PushPullTool {
    fn on_pointer_down(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit> {
        if let Some((r, c)) = find_nearest_vertex(surface, pos) {
            self.normal = Some(estimate_normal_fn(surface, r, c));
            self.center = Some((r, c));
        }
        Vec::new()
    }

    fn on_pointer_move(&mut self, _pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit> {
        let (cr, cc) = match self.center {
            Some(c) => c,
            None => return Vec::new(),
        };
        let normal = match self.normal {
            Some(n) => n,
            None => return Vec::new(),
        };
        let nearby = vertices_within_radius(surface, cr, cc, self.radius);
        if nearby.is_empty() {
            return Vec::new();
        }
        let mut vertices = Vec::with_capacity(nearby.len());
        let mut offsets = Vec::with_capacity(nearby.len());
        let mut falloff = Vec::with_capacity(nearby.len());
        for (r, c, d) in nearby {
            let f = gaussian_falloff(d, self.sigma);
            vertices.push((r, c));
            offsets.push([normal.x * self.step, normal.y * self.step, normal.z * self.step]);
            falloff.push(f);
        }
        vec![SurfaceEdit::Displace { vertices, offsets, falloff }]
    }

    fn on_pointer_up(&mut self) -> Vec<SurfaceEdit> {
        self.center = None;
        self.normal = None;
        Vec::new()
    }
}

/// Standalone version of estimate_normal (no `?` operator on non-Option return).
fn estimate_normal_fn(surface: &Surface, row: u32, col: u32) -> Vec3 {
    let r = row as usize;
    let c = col as usize;
    let rows = surface.rows();
    let cols = surface.cols();

    let get = |dr: isize, dc: isize| -> Option<Vec3> {
        let nr = r as isize + dr;
        let nc = c as isize + dc;
        if nr < 0 || nc < 0 || nr as usize >= rows || nc as usize >= cols {
            return None;
        }
        surface.grid[[nr as usize, nc as usize]]
    };

    let center = match get(0, 0) {
        Some(p) => p,
        None => return Vec3::new(0.0, 0.0, 1.0),
    };

    let right = get(0, 1).or_else(|| get(0, -1).map(|l| center * 2.0 - l));
    let up = get(-1, 0).or_else(|| get(1, 0).map(|d| center * 2.0 - d));

    match (right, up) {
        (Some(r_pos), Some(u_pos)) => {
            let dx = r_pos - center;
            let dy = u_pos - center;
            let n = dx.cross(&dy);
            if n.norm_squared() < f32::EPSILON {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                n.normalize()
            }
        }
        _ => Vec3::new(0.0, 0.0, 1.0),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    /// Build a flat 10×10 surface: grid[r][c] = (c as f32, r as f32, 0.0).
    fn flat_surface() -> Surface {
        let mut s = Surface::new(10, 10, "t".into(), "flat".into());
        for r in 0..10usize {
            for c in 0..10usize {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    #[test]
    fn gaussian_falloff_at_zero() {
        assert!((gaussian_falloff(0.0, 1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gaussian_falloff_decreases() {
        let f0 = gaussian_falloff(0.0, 1.0);
        let f1 = gaussian_falloff(1.0, 1.0);
        let f4 = gaussian_falloff(4.0, 1.0);
        assert!(f0 > f1 && f1 > f4);
    }

    #[test]
    fn gaussian_falloff_zero_sigma() {
        assert!((gaussian_falloff(0.0, 0.0) - 1.0).abs() < 1e-6);
        assert_eq!(gaussian_falloff(1.0, 0.0), 0.0);
    }

    #[test]
    fn brush_tool_move_produces_edits() {
        let s = flat_surface();
        let mut tool = BrushTool::new(2.0, 1.0);
        // Down at center (5,5) in world coords
        tool.on_pointer_down(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        let edits = tool.on_pointer_move(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        assert!(!edits.is_empty(), "brush move should produce edits");
        match &edits[0] {
            SurfaceEdit::Displace { vertices, falloff, .. } => {
                assert!(!vertices.is_empty());
                // Center vertex should have max falloff (dist=0 => falloff=1.0)
                let center_idx = vertices.iter().position(|&v| v == (5, 5));
                assert!(center_idx.is_some(), "center vertex should be included");
                let ci = center_idx.unwrap();
                assert!((falloff[ci] - 1.0).abs() < 1e-5);
                // Vertices farther away should have lower falloff
                for (i, &(r, c)) in vertices.iter().enumerate() {
                    if r != 5 || c != 5 {
                        assert!(falloff[i] < 1.0);
                    }
                }
            }
            _ => panic!("expected Displace edit"),
        }
    }

    #[test]
    fn brush_tool_up_clears_state() {
        let s = flat_surface();
        let mut tool = BrushTool::new(2.0, 1.0);
        tool.on_pointer_down(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        tool.on_pointer_up();
        // After up, move should produce no edits (center cleared)
        let edits = tool.on_pointer_move(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        assert!(edits.is_empty());
    }

    #[test]
    fn line_tool_finish_produces_band() {
        let s = flat_surface();
        let mut tool = LineTool::new(1.5, 1.0);
        // Draw from left edge to right edge along row 5
        tool.on_pointer_down(WorldPos(Vec3::new(0.0, 5.0, 0.0)), &s);
        let edits = tool.finish(WorldPos(Vec3::new(9.0, 5.0, 0.0)), &s);
        assert!(!edits.is_empty(), "line finish should produce edits");
        match &edits[0] {
            SurfaceEdit::Displace { vertices, .. } => {
                // Vertices should form a band around row 5
                let rows: std::collections::HashSet<u32> =
                    vertices.iter().map(|&(r, _)| r).collect();
                assert!(rows.contains(&5), "row 5 should be in the band");
                // Rows far from 5 should not be included
                assert!(!rows.contains(&0), "row 0 should not be in a radius-1.5 band");
                assert!(!rows.contains(&9), "row 9 should not be in a radius-1.5 band");
            }
            _ => panic!("expected Displace edit"),
        }
    }

    #[test]
    fn line_tool_move_returns_empty() {
        let s = flat_surface();
        let mut tool = LineTool::new(1.5, 1.0);
        tool.on_pointer_down(WorldPos(Vec3::new(0.0, 5.0, 0.0)), &s);
        let edits = tool.on_pointer_move(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        assert!(edits.is_empty(), "line move should return empty (preview only)");
    }

    #[test]
    fn push_pull_tool_move_produces_edits() {
        let s = flat_surface();
        let mut tool = PushPullTool::new(2.0, 1.0, 0.1);
        tool.on_pointer_down(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        let edits = tool.on_pointer_move(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        assert!(!edits.is_empty(), "push/pull move should produce edits");
        match &edits[0] {
            SurfaceEdit::Displace { vertices, offsets, falloff } => {
                assert!(!vertices.is_empty());
                // All offsets should be along the normal direction (scaled by step)
                for o in offsets {
                    // The offset vector should be non-zero
                    let mag = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
                    assert!(mag > 0.0, "offset should be non-zero");
                }
                // Center vertex falloff should be 1.0
                let ci = vertices.iter().position(|&v| v == (5, 5)).unwrap();
                assert!((falloff[ci] - 1.0).abs() < 1e-5);
            }
            _ => panic!("expected Displace edit"),
        }
    }

    #[test]
    fn push_pull_up_clears_state() {
        let s = flat_surface();
        let mut tool = PushPullTool::new(2.0, 1.0, 0.1);
        tool.on_pointer_down(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        tool.on_pointer_up();
        let edits = tool.on_pointer_move(WorldPos(Vec3::new(5.0, 5.0, 0.0)), &s);
        assert!(edits.is_empty());
    }

    #[test]
    fn estimate_normal_flat_surface() {
        let s = flat_surface();
        // On a flat XY surface, the normal should point in Z.
        let n = estimate_normal(&s, 5, 5);
        // The cross product of X and Y axes gives ±Z; just check it's mostly Z.
        assert!(n.z.abs() > 0.9, "normal on flat surface should be ~Z, got {:?}", n);
    }

    #[test]
    fn vertices_within_radius_count() {
        let s = flat_surface();
        // radius 1.5 from center (5,5) should hit (5,5), (5,4), (5,6), (4,5), (6,5)
        // diagonal distance is sqrt(2) ≈ 1.414 < 1.5, so diagonals also included
        let nearby = vertices_within_radius(&s, 5, 5, 1.5);
        // At minimum the cardinal neighbors + center = 5
        assert!(nearby.len() >= 5, "expected at least 5 vertices within radius 1.5");
        let has_center = nearby.iter().any(|&(r, c, _)| r == 5 && c == 5);
        assert!(has_center);
    }

    use proptest::prelude::*;

    proptest! {
        /// Gaussian falloff is always in [0.0, 1.0].
        #[test]
        fn prop_gaussian_falloff_in_range(
            dist_sq in 0.0f32..1e6,
            sigma in 0.0f32..100.0,
        ) {
            let f = gaussian_falloff(dist_sq, sigma);
            prop_assert!(f >= 0.0 && f <= 1.0,
                "gaussian_falloff({dist_sq}, {sigma}) = {f} out of [0,1]");
        }

        /// BrushTool: all edited vertices are within radius of the brush center.
        /// Uses a flat 8x8 surface where vertex positions equal grid coords.
        #[test]
        fn prop_brush_edits_within_radius(
            cx in 1usize..7,
            cy in 1usize..7,
            radius in 0.5f32..3.5,
        ) {
            let mut s = Surface::new(8, 8, "t".into(), "t".into());
            for r in 0..8usize {
                for c in 0..8usize {
                    s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
                }
            }
            let mut tool = BrushTool::new(radius, 1.0);
            let pos = WorldPos(Vec3::new(cx as f32, cy as f32, 0.0));
            tool.on_pointer_down(pos, &s);
            let edits = tool.on_pointer_move(pos, &s);

            if let Some(SurfaceEdit::Displace { vertices, .. }) = edits.first() {
                let center_world = Vec3::new(cx as f32, cy as f32, 0.0);
                for &(r, c) in vertices {
                    let v = s.grid[[r as usize, c as usize]].unwrap();
                    let dist = (v - center_world).norm();
                    prop_assert!(dist <= radius + 1e-4,
                        "vertex ({r},{c}) at dist {dist} exceeds radius {radius}");
                }
            }
        }
    }
}
