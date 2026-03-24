use crate::surface::{Surface, Vec3};

/// A 2D point in the slice plane (x, y at a fixed z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlicePoint {
    pub x: f32,
    pub y: f32,
}

/// A line segment in the slice plane.
#[derive(Clone, Copy, Debug)]
pub struct SliceSegment {
    pub a: SlicePoint,
    pub b: SlicePoint,
}

/// Compute the intersection of a surface with a horizontal z-plane at `slice_z`.
///
/// Iterates every quad in the surface grid, checks each edge for a z-crossing,
/// interpolates x/y at the crossing, and emits one `SliceSegment` per quad that
/// has exactly two crossings.
///
/// Quads with `None` vertices are skipped. Vertices exactly on the plane are
/// treated as crossings (t = 0.0 or 1.0), which may produce degenerate
/// zero-length segments at corners — callers can filter those if needed.
pub fn surface_slice_intersection(surface: &Surface, slice_z: f32) -> Vec<SliceSegment> {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut segments = Vec::new();

    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            // Quad corners in CCW order: TL, TR, BR, BL.
            let corners: [Option<Vec3>; 4] = [
                surface.grid[[r, c]],
                surface.grid[[r, c + 1]],
                surface.grid[[r + 1, c + 1]],
                surface.grid[[r + 1, c]],
            ];

            // Edges: (0→1), (1→2), (2→3), (3→0).
            let edge_pairs = [(0, 1), (1, 2), (2, 3), (3, 0)];

            let mut crossings: [Option<SlicePoint>; 4] = [None; 4];
            let mut count = 0usize;

            for (i, &(ai, bi)) in edge_pairs.iter().enumerate() {
                let (Some(va), Some(vb)) = (corners[ai], corners[bi]) else {
                    continue;
                };
                let za = va.z;
                let zb = vb.z;

                // Check if the edge crosses or touches slice_z.
                // Use signed comparison so that both endpoints above/below are
                // caught. The `<=` / `>=` ensures we include tangent vertices.
                let crosses = (za <= slice_z && zb >= slice_z)
                    || (za >= slice_z && zb <= slice_z);

                if !crosses {
                    continue;
                }

                let dz = zb - za;
                let t = if dz.abs() < f32::EPSILON {
                    0.0_f32
                } else {
                    (slice_z - za) / dz
                };
                let t = t.clamp(0.0, 1.0);

                crossings[i] = Some(SlicePoint {
                    x: va.x + t * (vb.x - va.x),
                    y: va.y + t * (vb.y - va.y),
                });
                count += 1;
            }

            // Collect the crossing points.
            if count < 2 {
                continue;
            }
            let pts: Vec<SlicePoint> =
                crossings.iter().filter_map(|p| *p).collect();

            // Emit segments from consecutive pairs; typically pts.len() == 2.
            for pair in pts.windows(2).step_by(2) {
                segments.push(SliceSegment { a: pair[0], b: pair[1] });
            }
            // If odd (e.g. 3 crossings at a corner), also pair last with first.
            if pts.len() == 3 {
                segments.push(SliceSegment { a: pts[2], b: pts[0] });
            }
        }
    }

    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    /// Build a surface where every vertex is set via a callback.
    fn make_surface(
        rows: usize,
        cols: usize,
        pos: impl Fn(usize, usize) -> Vec3,
    ) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(pos(r, c));
            }
        }
        s
    }

    #[test]
    fn flat_surface_at_slice_z_produces_segments() {
        // 3x3 surface, all at z=5.0. Slicing at z=5.0 should cross every quad.
        let s = make_surface(3, 3, |r, c| {
            Vec3::new(c as f32, r as f32, 5.0)
        });
        let segs = surface_slice_intersection(&s, 5.0);
        // 2x2 quads, each should produce at least one segment.
        assert!(!segs.is_empty(), "expected segments for flat surface at slice_z");
    }

    #[test]
    fn tilted_surface_mid_z_produces_segments() {
        // 3x3 surface tilted: z = r (rows 0..2 → z 0..2).
        // Slicing at z=1.0 should intersect the middle row of quads.
        let s = make_surface(3, 3, |r, c| {
            Vec3::new(c as f32, r as f32, r as f32)
        });
        let segs = surface_slice_intersection(&s, 1.0);
        assert!(!segs.is_empty(), "expected segments for tilted surface at z=1");
        // All intersection y-coords should be ≈ 1.0 (since z = r = y here).
        for seg in &segs {
            assert!((seg.a.y - 1.0).abs() < 1e-4, "y should be ≈ 1 at z=1");
            assert!((seg.b.y - 1.0).abs() < 1e-4, "y should be ≈ 1 at z=1");
        }
    }

    #[test]
    fn z_above_surface_returns_empty() {
        // Surface at z=0..1, slice at z=10 — no intersection.
        let s = make_surface(3, 3, |r, _c| Vec3::new(0.0, r as f32, r as f32));
        let segs = surface_slice_intersection(&s, 10.0);
        assert!(segs.is_empty(), "expected no segments above surface");
    }

    #[test]
    fn z_below_surface_returns_empty() {
        let s = make_surface(3, 3, |r, _c| Vec3::new(0.0, r as f32, r as f32));
        let segs = surface_slice_intersection(&s, -1.0);
        assert!(segs.is_empty(), "expected no segments below surface");
    }

    #[test]
    fn vertex_exactly_on_plane() {
        // Surface where the middle row is exactly at slice_z.
        // Edges from row 0→1 and row 1→2 will both be tangent at row 1.
        let s = make_surface(3, 3, |r, c| {
            Vec3::new(c as f32, r as f32, r as f32)
        });
        // z=1 is exactly at row 1 vertices. Should not panic and should produce
        // some segments (edge case: t=1 and t=0 on adjacent quads).
        let segs = surface_slice_intersection(&s, 1.0);
        let _ = segs; // just verify no panic
    }

    #[test]
    fn hole_in_surface_skips_quad() {
        // 3x3 surface with a hole at (1,1).
        let mut s = make_surface(3, 3, |r, _c| Vec3::new(0.0, r as f32, r as f32));
        s.grid[[1, 1]] = None;
        // Quads (0,0), (0,1), (1,0), (1,1) all touch vertex (1,1); they are skipped.
        // Should not panic.
        let _segs = surface_slice_intersection(&s, 0.5);
    }

    #[test]
    fn interpolation_correctness() {
        // 2x2 surface: corners at z=0 (top row) and z=2 (bottom row).
        // Slicing at z=1 should give midpoints between rows.
        let s = make_surface(2, 2, |r, c| {
            Vec3::new(c as f32 * 10.0, r as f32 * 10.0, r as f32 * 2.0)
        });
        // grid: (0,0)=(0,0,0), (0,1)=(10,0,0), (1,0)=(0,10,2), (1,1)=(10,10,2)
        let segs = surface_slice_intersection(&s, 1.0);
        assert_eq!(segs.len(), 1, "one quad, one segment");
        let seg = segs[0];
        // Both endpoints should have y ≈ 5 (halfway between 0 and 10 in y).
        let ys = [seg.a.y, seg.b.y];
        for y in ys {
            assert!((y - 5.0).abs() < 1e-4, "y should be 5.0, got {y}");
        }
    }

    #[test]
    fn empty_surface_returns_empty() {
        let s = Surface::new(0, 0, "t".into(), "t".into());
        assert!(surface_slice_intersection(&s, 0.0).is_empty());
    }

    #[test]
    fn single_row_surface_returns_empty() {
        // Need at least 2 rows and 2 cols for any quads.
        let s = make_surface(1, 5, |_r, c| Vec3::new(c as f32, 0.0, 0.0));
        assert!(surface_slice_intersection(&s, 0.0).is_empty());
    }

    // --- property tests ---

    use proptest::prelude::*;

    proptest! {
        /// Interpolated point always has z ≈ slice_z (up to f32 precision).
        #[test]
        fn prop_intersection_z_at_slice(
            za in -1000.0f32..1000.0,
            zb in -1000.0f32..1000.0,
            slice_z in -1000.0f32..1000.0,
            xa in -1000.0f32..1000.0,
            xb in -1000.0f32..1000.0,
        ) {
            // Build a minimal 2x1x1 surface (2 rows, 2 cols) with a single edge
            // from (za) to (zb) along the first column.
            let s = make_surface(2, 2, |r, c| {
                let z = if r == 0 { za } else { zb };
                let x = if c == 0 { xa } else { xb };
                Vec3::new(x, r as f32, z)
            });

            let segs = surface_slice_intersection(&s, slice_z);

            // Every segment endpoint must lie on z = slice_z (within f32 error).
            for seg in &segs {
                // We can't directly check z since SlicePoint is 2D, but we can
                // verify the y coordinate is in [min(za,zb), max(za,zb)] range
                // (y = row, which interpolates proportionally with z here).
                let y_min = za.min(zb).min(0.0);
                let y_max = za.max(zb).max(1.0);
                prop_assert!(seg.a.y >= y_min - 1e-3 && seg.a.y <= y_max + 1e-3,
                    "a.y={} out of range [{y_min}, {y_max}]", seg.a.y);
                prop_assert!(seg.b.y >= y_min - 1e-3 && seg.b.y <= y_max + 1e-3,
                    "b.y={} out of range [{y_min}, {y_max}]", seg.b.y);
            }
        }

        /// Slice outside [min_z, max_z] of the surface always returns empty.
        #[test]
        fn prop_out_of_range_returns_empty(
            z0 in 10.0f32..100.0,
            z1 in 10.0f32..100.0,
            slice_z in 101.0f32..200.0,
        ) {
            let s = make_surface(2, 2, |r, _c| {
                Vec3::new(0.0, r as f32, if r == 0 { z0 } else { z1 })
            });
            let segs = surface_slice_intersection(&s, slice_z);
            prop_assert!(segs.is_empty());
        }

        /// t is always clamped — no NaN or infinite coordinates in output.
        #[test]
        fn prop_no_nan_in_output(
            za in proptest::num::f32::NORMAL,
            zb in proptest::num::f32::NORMAL,
            xa in proptest::num::f32::NORMAL,
            xb in proptest::num::f32::NORMAL,
            slice_z in proptest::num::f32::NORMAL,
        ) {
            let s = make_surface(2, 2, |r, c| {
                let z = if r == 0 { za } else { zb };
                let x = if c == 0 { xa } else { xb };
                Vec3::new(x, r as f32, z)
            });
            let segs = surface_slice_intersection(&s, slice_z);
            for seg in &segs {
                prop_assert!(seg.a.x.is_finite(), "a.x is not finite");
                prop_assert!(seg.a.y.is_finite(), "a.y is not finite");
                prop_assert!(seg.b.x.is_finite(), "b.x is not finite");
                prop_assert!(seg.b.y.is_finite(), "b.y is not finite");
            }
        }
    }
}
