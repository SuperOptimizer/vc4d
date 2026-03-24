/// Scroll umbilicus (center-line) model and winding number computation.
///
/// The umbilicus is the axial center of a rolled scroll. Winding numbers
/// measure how many times a surface point has wrapped around the center,
/// which determines its layer position in the scroll.

use ndarray::Array2;
use crate::{
    error::{Result, Vc4dError},
    surface::Surface,
};

// ---------------------------------------------------------------------------
// Vec3 helpers (avoid nalgebra dependency for simple math)
// ---------------------------------------------------------------------------

#[inline(always)]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline(always)]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn len_sq(v: [f32; 3]) -> f32 {
    dot(v, v)
}

#[inline(always)]
fn len(v: [f32; 3]) -> f32 {
    len_sq(v).sqrt()
}

#[inline(always)]
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l < 1e-12 { return [0.0, 0.0, 0.0]; }
    scale(v, 1.0 / l)
}

/// Build an orthonormal basis (u, v) perpendicular to `axis`.
/// `axis` must be normalized.
fn perp_basis(axis: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    // Pick a reference vector not parallel to axis
    let ref_vec = if axis[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    // u = axis × ref_vec, normalized
    let u = normalize(cross(axis, ref_vec));
    // v = axis × u (already unit length)
    let v = cross(axis, u);
    (u, v)
}

#[inline(always)]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// ---------------------------------------------------------------------------
// Umbilicus
// ---------------------------------------------------------------------------

/// The scroll's center-line, modeled as a polyline of 3D control points
/// ordered along the scroll axis (e.g., top to bottom).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Umbilicus {
    pub control_points: Vec<[f32; 3]>,
}

impl Umbilicus {
    pub fn new(points: Vec<[f32; 3]>) -> Self {
        Self { control_points: points }
    }

    /// Linear interpolation along the umbilicus at parameter t ∈ [0, 1].
    ///
    /// t=0 → first control point, t=1 → last control point.
    /// Intermediate values are interpolated proportionally by arc length.
    pub fn interpolate(&self, t: f32) -> [f32; 3] {
        let pts = &self.control_points;
        if pts.is_empty() { return [0.0, 0.0, 0.0]; }
        if pts.len() == 1 { return pts[0]; }

        let t = t.clamp(0.0, 1.0);

        // Compute cumulative arc lengths
        let mut lengths = Vec::with_capacity(pts.len());
        lengths.push(0.0f32);
        for i in 1..pts.len() {
            let seg = sub(pts[i], pts[i - 1]);
            lengths.push(lengths[i - 1] + len(seg));
        }
        let total = *lengths.last().unwrap();
        if total < 1e-12 { return pts[0]; }

        let target = t * total;

        // Find the segment containing `target`
        for i in 1..pts.len() {
            if lengths[i] >= target || i == pts.len() - 1 {
                let seg_len = lengths[i] - lengths[i - 1];
                let local_t = if seg_len < 1e-12 {
                    0.0
                } else {
                    (target - lengths[i - 1]) / seg_len
                };
                let a = pts[i - 1];
                let b = pts[i];
                return add(a, scale(sub(b, a), local_t));
            }
        }
        *pts.last().unwrap()
    }

    /// Find the nearest point on the umbilicus polyline to `pos`.
    /// Returns `(t, distance)` where t ∈ [0, 1].
    pub fn nearest(&self, pos: [f32; 3]) -> (f32, f32) {
        let pts = &self.control_points;
        if pts.is_empty() { return (0.0, f32::INFINITY); }
        if pts.len() == 1 {
            return (0.0, len(sub(pos, pts[0])));
        }

        // Compute total arc length for t normalization
        let mut seg_lengths = Vec::with_capacity(pts.len() - 1);
        let mut total_len = 0.0f32;
        for i in 1..pts.len() {
            let l = len(sub(pts[i], pts[i - 1]));
            seg_lengths.push(l);
            total_len += l;
        }
        if total_len < 1e-12 {
            return (0.0, len(sub(pos, pts[0])));
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best_t = 0.0f32;
        let mut arc_so_far = 0.0f32;

        for i in 0..pts.len() - 1 {
            let a = pts[i];
            let b = pts[i + 1];
            let ab = sub(b, a);
            let ap = sub(pos, a);
            let seg_len = seg_lengths[i];

            let local_t = if seg_len < 1e-12 {
                0.0
            } else {
                (dot(ap, ab) / (seg_len * seg_len)).clamp(0.0, 1.0)
            };

            let closest = add(a, scale(ab, local_t));
            let d_sq = len_sq(sub(pos, closest));

            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_t = (arc_so_far + local_t * seg_len) / total_len;
            }
            arc_so_far += seg_len;
        }

        (best_t, best_dist_sq.sqrt())
    }

    /// Compute the angular position (theta) of `pos` relative to the umbilicus.
    ///
    /// Algorithm:
    /// 1. Find the nearest segment on the umbilicus.
    /// 2. Project `pos` onto the plane perpendicular to the segment tangent at that point.
    /// 3. Compute atan2 of the projected coordinates → angle ∈ [0, 2π).
    pub fn theta(&self, pos: [f32; 3]) -> f32 {
        let pts = &self.control_points;
        if pts.len() < 2 {
            // Degenerate: use a fixed axis (z-axis)
            let center = if pts.is_empty() { [0.0, 0.0, 0.0] } else { pts[0] };
            let d = sub(pos, center);
            let angle = d[1].atan2(d[0]);
            return if angle < 0.0 { angle + std::f32::consts::TAU } else { angle };
        }

        // Find nearest segment and the closest point on it
        let mut best_dist_sq = f32::INFINITY;
        let mut best_axis = [0.0f32, 1.0, 0.0];
        let mut best_center = pts[0];

        for i in 0..pts.len() - 1 {
            let a = pts[i];
            let b = pts[i + 1];
            let ab = sub(b, a);
            let seg_len = len(ab);
            let ap = sub(pos, a);

            let local_t = if seg_len < 1e-12 {
                0.0
            } else {
                (dot(ap, ab) / (seg_len * seg_len)).clamp(0.0, 1.0)
            };

            let closest = add(a, scale(ab, local_t));
            let d_sq = len_sq(sub(pos, closest));

            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_center = closest;
                best_axis = if seg_len > 1e-12 { normalize(ab) } else { [0.0, 1.0, 0.0] };
            }
        }

        // Project pos - center onto the plane perpendicular to best_axis
        let radial = sub(pos, best_center);
        // Remove component along axis: radial_perp = radial - dot(radial, axis)*axis
        let along = dot(radial, best_axis);
        let radial_perp = sub(radial, scale(best_axis, along));

        // Build consistent 2D basis in the perpendicular plane
        let (u, v) = perp_basis(best_axis);
        let x = dot(radial_perp, u);
        let y = dot(radial_perp, v);

        let angle = y.atan2(x);
        if angle < 0.0 { angle + std::f32::consts::TAU } else { angle }
    }

    /// Winding number of `pos` relative to the umbilicus.
    ///
    /// `winding = theta / (2π)`. A full wrap = 1.0 winding unit.
    pub fn winding_number(&self, pos: [f32; 3]) -> f32 {
        self.theta(pos) / std::f32::consts::TAU
    }

    /// Compute winding numbers for all vertices on a surface.
    /// Returns a grid of the same shape as the surface, with `None` for
    /// unset vertices.
    pub fn surface_windings(&self, surface: &Surface) -> Array2<Option<f32>> {
        let (rows, cols) = surface.grid.dim();
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            surface.grid[[r, c]].map(|v| self.winding_number([v.x, v.y, v.z]))
        })
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Deserialize from JSON bytes.
    pub fn from_json(data: &[u8]) -> Result<Self> {
        serde_json::from_slice(data).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{PI, TAU};

    fn straight_umbilicus() -> Umbilicus {
        // Straight line along z-axis from (0,0,0) to (0,0,10)
        Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 10.0]])
    }

    #[test]
    fn interpolate_midpoint() {
        let u = straight_umbilicus();
        let mid = u.interpolate(0.5);
        assert!((mid[2] - 5.0).abs() < 1e-4, "midpoint z should be 5.0, got {}", mid[2]);
        assert!(mid[0].abs() < 1e-6);
        assert!(mid[1].abs() < 1e-6);
    }

    #[test]
    fn interpolate_endpoints() {
        let u = straight_umbilicus();
        let start = u.interpolate(0.0);
        let end = u.interpolate(1.0);
        assert!((start[2] - 0.0).abs() < 1e-5);
        assert!((end[2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn interpolate_clamps_outside_range() {
        let u = straight_umbilicus();
        let before = u.interpolate(-0.5);
        let after = u.interpolate(1.5);
        // Should be clamped to endpoints
        assert!((before[2] - 0.0).abs() < 1e-5);
        assert!((after[2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn interpolate_single_point() {
        let u = Umbilicus::new(vec![[3.0, 4.0, 5.0]]);
        let p = u.interpolate(0.5);
        assert_eq!(p, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn nearest_on_segment() {
        let u = straight_umbilicus();
        // Point directly beside z=7.5
        let (t, dist) = u.nearest([1.0, 0.0, 7.5]);
        // Nearest point is (0,0,7.5), distance = 1.0, t = 7.5/10.0 = 0.75
        assert!((dist - 1.0).abs() < 1e-4, "dist should be 1.0, got {dist}");
        assert!((t - 0.75).abs() < 1e-4, "t should be 0.75, got {t}");
    }

    #[test]
    fn nearest_past_endpoint() {
        let u = straight_umbilicus();
        // Point past the end (z=15)
        let (t, _dist) = u.nearest([0.0, 0.0, 15.0]);
        // Clamped to last point
        assert!((t - 1.0).abs() < 1e-4, "t should be 1.0 (clamped), got {t}");
    }

    #[test]
    fn theta_four_quadrants() {
        // Umbilicus along y-axis (0,0,0)→(0,10,0). Axis = (0,1,0).
        // Perpendicular plane is xz. Using perp_basis with axis=[0,1,0]:
        //   ref_vec = [1,0,0] (since axis[0]=0 < 0.9)
        //   u = normalize([0,1,0] × [1,0,0]) = normalize([0*0-0*0, 0*1-0*0, 0*0-1*1])
        //     = normalize([0, 0, -1]) = [0, 0, -1]
        //   v = [0,1,0] × [0,0,-1] = [1*(-1)-0*0, 0*0-0*(-1), 0*0-1*0] = [-1, 0, 0]
        // So x=dot(perp, u)=dot(perp,[0,0,-1])=-perp_z
        //    y=dot(perp, v)=dot(perp,[-1,0,0])=-perp_x
        // Point at (r, mid_y, 0): perp=(r,0,0), x=0, y=-r → angle=atan2(-r,0)=-π/2 → +3π/2
        // Point at (-r, mid_y, 0): perp=(-r,0,0), x=0, y=r → angle=atan2(r,0)=π/2
        // Point at (0, mid_y, r): perp=(0,0,r), x=-r, y=0 → angle=atan2(0,-r)=π
        // Point at (0, mid_y, -r): perp=(0,0,-r), x=r, y=0 → angle=atan2(0,r)=0
        // They are all different from each other — that's the main guarantee
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        let mid_y = 5.0;
        let r = 3.0f32;

        let t1 = u.theta([r, mid_y, 0.0]);
        let t2 = u.theta([-r, mid_y, 0.0]);
        let t3 = u.theta([0.0, mid_y, r]);
        let t4 = u.theta([0.0, mid_y, -r]);

        // All four angles are distinct
        let angles = [t1, t2, t3, t4];
        for i in 0..4 {
            for j in i+1..4 {
                assert!((angles[i] - angles[j]).abs() > 0.1,
                    "angles[{i}]={} and angles[{j}]={} should differ", angles[i], angles[j]);
            }
        }

        // All in [0, 2π)
        for &a in &angles {
            assert!(a >= 0.0 && a < TAU, "angle {a} not in [0, 2π)");
        }
    }

    #[test]
    fn theta_wraps_at_2pi() {
        // Two points just either side of the 0/2π boundary should have angles
        // near 0 and near 2π respectively (their difference should be < small epsilon).
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        let mid_y = 5.0;
        // For axis [0,1,0]: angle=0 when at (0, mid_y, -r)
        let t_zero = u.theta([0.0, mid_y, -3.0]);
        // A tiny rotation toward positive x: angle becomes small but positive
        let eps = 1e-3f32;
        let t_tiny = u.theta([eps, mid_y, -3.0]);

        // t_zero should be very small (near 0) or near TAU; t_tiny should be near 0
        let diff = if t_zero > PI { TAU - t_zero } else { t_zero };
        assert!(diff < 0.1 || (t_tiny - 0.0).abs() < 0.1,
            "theta near 0: t_zero={t_zero:.4}, t_tiny={t_tiny:.4}");
    }

    #[test]
    fn winding_number_fraction() {
        // A point at theta = π should have winding number ≈ 0.5
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        // From the basis analysis: theta=π corresponds to (0, mid_y, r) where r>0
        let w = u.winding_number([0.0, 5.0, 3.0]);
        assert!((w - 0.5).abs() < 0.05, "winding at θ=π should be ≈0.5, got {w}");
    }

    #[test]
    fn winding_number_range() {
        // All winding numbers from theta() should be in [0, 1)
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        let positions = [
            [1.0f32, 5.0, 0.0],
            [-1.0, 5.0, 0.0],
            [0.0, 5.0, 1.0],
            [0.0, 5.0, -1.0],
            [0.7, 5.0, 0.7],
            [-0.7, 5.0, -0.7],
        ];
        for p in &positions {
            let w = u.winding_number(*p);
            assert!(w >= 0.0 && w < 1.0, "winding {w} not in [0, 1) for pos {p:?}");
        }
    }

    #[test]
    fn json_roundtrip() {
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let json = u.to_json().unwrap();
        let recovered = Umbilicus::from_json(&json).unwrap();
        assert_eq!(recovered.control_points.len(), 3);
        for i in 0..3 {
            for j in 0..3 {
                assert!((recovered.control_points[i][j] - u.control_points[i][j]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn from_json_invalid_returns_error() {
        assert!(Umbilicus::from_json(b"not json").is_err());
    }

    #[test]
    fn empty_umbilicus_interpolate() {
        let u = Umbilicus::new(vec![]);
        let p = u.interpolate(0.5);
        assert_eq!(p, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn surface_windings_shape_matches_surface() {
        use crate::surface::Surface;
        use nalgebra::Vector3;

        let mut surface = Surface::new(4, 4, "s1".into(), "test".into());
        // Place some vertices around the umbilicus
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        for r in 0..4 {
            for c in 0..4 {
                surface.grid[[r, c]] = Some(Vector3::new(1.0, 5.0, 0.0));
            }
        }
        let windings = u.surface_windings(&surface);
        assert_eq!(windings.dim(), (4, 4));
        // All set vertices should have Some(winding)
        for r in 0..4 {
            for c in 0..4 {
                assert!(windings[[r, c]].is_some());
            }
        }
    }

    #[test]
    fn surface_windings_none_for_unset_vertices() {
        use crate::surface::Surface;
        let surface = Surface::new(3, 3, "s1".into(), "test".into());
        let u = Umbilicus::new(vec![[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]]);
        let windings = u.surface_windings(&surface);
        assert!(windings.iter().all(|w| w.is_none()));
    }
}
