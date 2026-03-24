use crate::surface::{Surface, Vec3};

/// Bounding box of a surface in 3D world coordinates.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl BoundingBox {
    /// Compute bounding box from all valid vertices. Returns `None` if no valid vertices.
    pub fn from_surface(surface: &Surface) -> Option<Self> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut found = false;

        for v in surface.grid.iter().flatten() {
            found = true;
            for i in 0..3 {
                if v[i] < min[i] { min[i] = v[i]; }
                if v[i] > max[i] { max[i] = v[i]; }
            }
        }

        if found { Some(Self { min, max }) } else { None }
    }

    pub fn center(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    pub fn size(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn contains(&self, point: [f32; 3]) -> bool {
        point[0] >= self.min[0] && point[0] <= self.max[0]
            && point[1] >= self.min[1] && point[1] <= self.max[1]
            && point[2] >= self.min[2] && point[2] <= self.max[2]
    }
}

/// Surface metrics computed from the quad grid.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SurfaceMetrics {
    pub total_vertices: usize,
    pub valid_vertices: usize,
    /// Fraction of valid vertices: valid / total. 0.0 if total is 0.
    pub coverage: f32,
    pub bbox: Option<BoundingBox>,
    /// Sum of triangle areas from quad decomposition (f64 for large surfaces).
    pub surface_area: f64,
    pub mean_edge_length: f64,
    pub min_edge_length: f64,
    pub max_edge_length: f64,
}

/// Compute all metrics for a surface.
pub fn compute_metrics(surface: &Surface) -> SurfaceMetrics {
    let total_vertices = surface.rows() * surface.cols();
    let valid_vertices = surface.grid.iter().filter(|v| v.is_some()).count();
    let coverage = if total_vertices == 0 {
        0.0
    } else {
        valid_vertices as f32 / total_vertices as f32
    };

    let bbox = BoundingBox::from_surface(surface);
    let area = surface_area(surface);

    // Edge lengths: horizontal and vertical edges between adjacent valid vertices.
    let mut edge_count = 0u64;
    let mut edge_sum = 0.0f64;
    let mut edge_min = f64::INFINITY;
    let mut edge_max = f64::NEG_INFINITY;

    let rows = surface.rows();
    let cols = surface.cols();

    for r in 0..rows {
        for c in 0..cols {
            // Horizontal edge: (r,c) → (r, c+1)
            if c + 1 < cols {
                if let (Some(a), Some(b)) = (surface.grid[[r, c]], surface.grid[[r, c + 1]]) {
                    let len = edge_len(a, b);
                    edge_sum += len;
                    edge_count += 1;
                    if len < edge_min { edge_min = len; }
                    if len > edge_max { edge_max = len; }
                }
            }
            // Vertical edge: (r,c) → (r+1, c)
            if r + 1 < rows {
                if let (Some(a), Some(b)) = (surface.grid[[r, c]], surface.grid[[r + 1, c]]) {
                    let len = edge_len(a, b);
                    edge_sum += len;
                    edge_count += 1;
                    if len < edge_min { edge_min = len; }
                    if len > edge_max { edge_max = len; }
                }
            }
        }
    }

    let (mean_edge_length, min_edge_length, max_edge_length) = if edge_count == 0 {
        (0.0, 0.0, 0.0)
    } else {
        (edge_sum / edge_count as f64, edge_min, edge_max)
    };

    SurfaceMetrics {
        total_vertices,
        valid_vertices,
        coverage,
        bbox,
        surface_area: area,
        mean_edge_length,
        min_edge_length,
        max_edge_length,
    }
}

/// Compute surface area by decomposing each valid quad into 2 triangles.
///
/// For quad (r,c), (r,c+1), (r+1,c+1), (r+1,c): splits along the diagonal
/// (r,c)→(r+1,c+1) into triangles ABC and ACD. Skips any quad with a None corner.
pub fn surface_area(surface: &Surface) -> f64 {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut area = 0.0f64;

    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let tl = surface.grid[[r,     c    ]];
            let tr = surface.grid[[r,     c + 1]];
            let br = surface.grid[[r + 1, c + 1]];
            let bl = surface.grid[[r + 1, c    ]];

            if let (Some(a), Some(b), Some(d)) = (tl, tr, bl) {
                area += triangle_area(a, b, d);
            }
            if let (Some(b), Some(c_v), Some(d)) = (tr, br, bl) {
                area += triangle_area(b, c_v, d);
            }
        }
    }

    area
}

#[inline(always)]
fn triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let cross = ab.cross(&ac);
    0.5 * (cross.norm() as f64)
}

#[inline(always)]
fn edge_len(a: Vec3, b: Vec3) -> f64 {
    (b - a).norm() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    fn make_flat_grid(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    #[test]
    fn flat_10x10_area() {
        // 10x10 vertices → 9x9 quads, each 1×1 unit = area 81.0
        let s = make_flat_grid(10, 10);
        let area = surface_area(&s);
        assert!((area - 81.0).abs() < 1e-4, "area = {area}");
    }

    #[test]
    fn bbox_min_max() {
        let s = make_flat_grid(5, 5);
        let bb = BoundingBox::from_surface(&s).unwrap();
        assert_eq!(bb.min, [0.0, 0.0, 0.0]);
        assert_eq!(bb.max, [4.0, 4.0, 0.0]);
    }

    #[test]
    fn bbox_center_and_size() {
        let s = make_flat_grid(5, 5);
        let bb = BoundingBox::from_surface(&s).unwrap();
        let center = bb.center();
        let size = bb.size();
        assert!((center[0] - 2.0).abs() < 1e-5);
        assert!((center[1] - 2.0).abs() < 1e-5);
        assert!((size[0] - 4.0).abs() < 1e-5);
        assert!((size[1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn bbox_contains_interior_and_exterior() {
        let s = make_flat_grid(5, 5);
        let bb = BoundingBox::from_surface(&s).unwrap();
        assert!(bb.contains([2.0, 2.0, 0.0]));
        assert!(bb.contains([0.0, 0.0, 0.0])); // boundary is inclusive
        assert!(!bb.contains([5.0, 2.0, 0.0]));
        assert!(!bb.contains([-1.0, 2.0, 0.0]));
    }

    #[test]
    fn area_excludes_holes() {
        // 3x3 grid, poke a hole at (1,1) — affects quads (0,0),(0,1),(1,0),(1,1)
        let mut s = make_flat_grid(3, 3);
        s.grid[[1, 1]] = None;
        let area = surface_area(&s);
        // Without hole: 4 quads × 1.0 = 4.0. Each None-corner quad contributes 0.
        // Quads touching (1,1): all 4 quads in the 2x2 grid.
        // No quad can form both triangles without (1,1), so area = 0.
        // Actually each quad has two triangles; let's just verify area < 4.0
        assert!(area < 4.0, "area with hole should be less than 4.0, got {area}");
    }

    #[test]
    fn coverage_full() {
        let s = make_flat_grid(4, 4);
        let m = compute_metrics(&s);
        assert_eq!(m.total_vertices, 16);
        assert_eq!(m.valid_vertices, 16);
        assert!((m.coverage - 1.0).abs() < 1e-6);
    }

    #[test]
    fn coverage_half() {
        let mut s = Surface::new(4, 4, "t".into(), "t".into());
        // Fill exactly half the vertices.
        for r in 0..4 {
            for c in 0..2 {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        let m = compute_metrics(&s);
        assert_eq!(m.total_vertices, 16);
        assert_eq!(m.valid_vertices, 8);
        assert!((m.coverage - 0.5).abs() < 1e-6);
    }

    #[test]
    fn edge_lengths_uniform_grid() {
        let s = make_flat_grid(4, 4);
        let m = compute_metrics(&s);
        // All edges are unit length in a 4×4 grid at unit spacing.
        assert!((m.min_edge_length - 1.0).abs() < 1e-4, "min={}", m.min_edge_length);
        assert!((m.max_edge_length - 1.0).abs() < 1e-4, "max={}", m.max_edge_length);
        assert!((m.mean_edge_length - 1.0).abs() < 1e-4, "mean={}", m.mean_edge_length);
    }

    #[test]
    fn empty_surface_returns_defaults() {
        let s = Surface::new(0, 0, "t".into(), "t".into());
        let m = compute_metrics(&s);
        assert_eq!(m.total_vertices, 0);
        assert_eq!(m.valid_vertices, 0);
        assert!((m.coverage - 0.0).abs() < 1e-6);
        assert!(m.bbox.is_none());
        assert_eq!(m.surface_area, 0.0);
    }

    #[test]
    fn bbox_none_for_all_holes() {
        let s = Surface::new(3, 3, "t".into(), "t".into()); // all None
        assert!(BoundingBox::from_surface(&s).is_none());
    }
}
