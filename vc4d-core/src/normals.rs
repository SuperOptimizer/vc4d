use ndarray::Array2;

use crate::surface::{Surface, Vec3};

/// Estimate surface normals from the quad grid using cross products of neighbors.
/// Returns an Array2 of normals matching the surface grid dimensions.
/// Vertices without enough neighbors get zero normals.
pub fn estimate_normals(surface: &Surface) -> Array2<Option<Vec3>> {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut normals: Array2<Option<Vec3>> = Array2::from_elem((rows, cols), None);

    for r in 0..rows {
        for c in 0..cols {
            let Some(center) = surface.grid[[r, c]] else { continue };

            // tangent_u: horizontal (column axis), one-sided at edges
            let tangent_u = {
                let left = if c > 0 { surface.grid[[r, c - 1]] } else { None };
                let right = if c + 1 < cols { surface.grid[[r, c + 1]] } else { None };
                match (left, right) {
                    (Some(l), Some(rr)) => Some(rr - l),
                    (None, Some(rr)) => Some(rr - center),
                    (Some(l), None) => Some(center - l),
                    (None, None) => None,
                }
            };

            // tangent_v: vertical (row axis), one-sided at edges
            let tangent_v = {
                let up = if r > 0 { surface.grid[[r - 1, c]] } else { None };
                let down = if r + 1 < rows { surface.grid[[r + 1, c]] } else { None };
                match (up, down) {
                    (Some(u), Some(d)) => Some(d - u),
                    (None, Some(d)) => Some(d - center),
                    (Some(u), None) => Some(center - u),
                    (None, None) => None,
                }
            };

            if let (Some(tu), Some(tv)) = (tangent_u, tangent_v) {
                let n = tu.cross(&tv);
                let norm = n.norm();
                if norm > f32::EPSILON {
                    normals[[r, c]] = Some(n / norm);
                }
            }
        }
    }

    normals
}

/// Generate 3D sample coordinates along surface normals.
/// Returns one Array2 per layer; each entry is `surface_pos + normal * offset * step`
/// where offset ranges from `-layers_front` to `+layers_behind` (inclusive).
pub fn normal_sample_coords(
    surface: &Surface,
    normals: &Array2<Option<Vec3>>,
    layers_front: u32,
    layers_behind: u32,
    step: f32,
) -> Vec<Array2<Option<Vec3>>> {
    let rows = surface.rows();
    let cols = surface.cols();
    let total = (layers_front + layers_behind + 1) as usize;
    let mut layers: Vec<Array2<Option<Vec3>>> =
        (0..total).map(|_| Array2::from_elem((rows, cols), None)).collect();

    for r in 0..rows {
        for c in 0..cols {
            let Some(pos) = surface.grid[[r, c]] else { continue };
            let Some(n) = normals[[r, c]] else { continue };

            for (li, layer) in layers.iter_mut().enumerate() {
                let offset = li as f32 - layers_front as f32;
                layer[[r, c]] = Some(pos + n * (offset * step));
            }
        }
    }

    layers
}

/// Laplacian smoothing: each vertex moves toward the average of its grid neighbors.
/// `iterations` passes, `strength` in [0, 1] controls blend weight.
pub fn smooth_surface(surface: &mut Surface, iterations: u32, strength: f32) {
    let rows = surface.rows();
    let cols = surface.cols();
    let strength = strength.clamp(0.0, 1.0);

    for _ in 0..iterations {
        // Collect smoothed positions without aliasing (snapshot then write).
        let mut next = surface.grid.clone();
        for r in 0..rows {
            for c in 0..cols {
                let Some(pos) = surface.grid[[r, c]] else { continue };

                let neighbors: Vec<Vec3> = [
                    if r > 0 { surface.grid[[r - 1, c]] } else { None },
                    if r + 1 < rows { surface.grid[[r + 1, c]] } else { None },
                    if c > 0 { surface.grid[[r, c - 1]] } else { None },
                    if c + 1 < cols { surface.grid[[r, c + 1]] } else { None },
                ]
                .into_iter()
                .flatten()
                .collect();

                if neighbors.is_empty() {
                    continue;
                }

                let avg = neighbors.iter().fold(Vec3::zeros(), |acc, &v| acc + v)
                    / neighbors.len() as f32;

                next[[r, c]] = Some(pos + (avg - pos) * strength);
            }
        }
        surface.grid = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;
    use proptest::prelude::*;

    fn flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    #[test]
    fn flat_surface_normals_point_up() {
        let s = flat_surface(5, 5);
        let normals = estimate_normals(&s);
        for r in 0..5 {
            for c in 0..5 {
                let n = normals[[r, c]].expect("flat surface should have normals everywhere");
                // Cross product of x-axis and y-axis tangents → ±z
                assert!(n[2].abs() > 0.99, "expected z-axis normal, got {:?}", n);
            }
        }
    }

    #[test]
    fn none_vertices_have_none_normals() {
        let mut s = Surface::new(3, 3, "t".into(), "t".into());
        // Leave all vertices as None
        let normals = estimate_normals(&s);
        for r in 0..3 {
            for c in 0..3 {
                assert!(normals[[r, c]].is_none());
            }
        }
        // Single vertex in center also has None (no neighbors)
        s.grid[[1, 1]] = Some(Vec3::new(0.0, 0.0, 0.0));
        let normals2 = estimate_normals(&s);
        assert!(normals2[[1, 1]].is_none(), "isolated vertex should give None normal");
    }

    #[test]
    fn tilted_plane_uniform_normals() {
        // Plane tilted 45° in x-z: z = x
        let rows = 4;
        let cols = 4;
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, c as f32));
            }
        }
        let normals = estimate_normals(&s);
        // All inner vertices should have the same normal direction
        let ref_n = normals[[1, 1]].expect("should have normal");
        for r in 1..rows - 1 {
            for c in 1..cols - 1 {
                let n = normals[[r, c]].expect("inner vertex has normal");
                let dot = ref_n.dot(&n).abs();
                assert!(dot > 0.999, "tilted plane normals should be uniform, got dot={}", dot);
            }
        }
    }

    #[test]
    fn normal_sample_at_layer_zero_equals_surface() {
        let s = flat_surface(4, 4);
        let normals = estimate_normals(&s);
        let layers = normal_sample_coords(&s, &normals, 2, 2, 1.0);
        // Layer index 2 = layers_front → offset 0 → should equal surface position
        let layer0 = &layers[2];
        for r in 0..4 {
            for c in 0..4 {
                let sp = s.grid[[r, c]].unwrap();
                let lp = layer0[[r, c]].unwrap();
                let diff = (sp - lp).norm();
                assert!(diff < 1e-5, "layer 0 should equal surface at ({},{})", r, c);
            }
        }
    }

    #[test]
    fn normal_sample_offset_plus_one() {
        let s = flat_surface(4, 4);
        let normals = estimate_normals(&s);
        let step = 1.5_f32;
        // layers_front=0, layers_behind=1 → layer[0]=surface, layer[1]=surface+normal*step
        let layers = normal_sample_coords(&s, &normals, 0, 1, step);
        for r in 0..4 {
            for c in 0..4 {
                let sp = s.grid[[r, c]].unwrap();
                let n = normals[[r, c]].unwrap();
                let expected = sp + n * step;
                let actual = layers[1][[r, c]].unwrap();
                let diff = (expected - actual).norm();
                assert!(diff < 1e-5, "offset+1 mismatch at ({},{})", r, c);
            }
        }
    }

    #[test]
    fn smoothing_reduces_variance() {
        let rows = 5;
        let cols = 5;
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        // Checkerboard z-bump
        for r in 0..rows {
            for c in 0..cols {
                let z = if (r + c) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, z));
            }
        }
        // Compute z-variance before
        let z_vals: Vec<f32> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .filter_map(|(r, c)| s.grid[[r, c]].map(|v| v[2]))
            .collect();
        let mean_before = z_vals.iter().sum::<f32>() / z_vals.len() as f32;
        let var_before =
            z_vals.iter().map(|&z| (z - mean_before).powi(2)).sum::<f32>() / z_vals.len() as f32;

        smooth_surface(&mut s, 5, 0.5);

        let z_vals2: Vec<f32> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| (r, c)))
            .filter_map(|(r, c)| s.grid[[r, c]].map(|v| v[2]))
            .collect();
        let mean_after = z_vals2.iter().sum::<f32>() / z_vals2.len() as f32;
        let var_after = z_vals2
            .iter()
            .map(|&z| (z - mean_after).powi(2))
            .sum::<f32>()
            / z_vals2.len() as f32;

        assert!(
            var_after < var_before,
            "smoothing should reduce variance: before={}, after={}",
            var_before,
            var_after
        );
    }

    proptest! {
        /// Normal vectors are always unit-length (or None).
        #[test]
        fn prop_normals_are_unit_length(
            rows in 2usize..8,
            cols in 2usize..8,
        ) {
            let s = flat_surface(rows, cols);
            let normals = estimate_normals(&s);
            for r in 0..rows {
                for c in 0..cols {
                    if let Some(n) = normals[[r, c]] {
                        let len = n.norm();
                        prop_assert!((len - 1.0).abs() < 1e-5, "normal not unit length: {}", len);
                    }
                }
            }
        }

        /// sample_coords layer count = layers_front + layers_behind + 1.
        #[test]
        fn prop_layer_count(
            layers_front in 0u32..5,
            layers_behind in 0u32..5,
        ) {
            let s = flat_surface(3, 3);
            let normals = estimate_normals(&s);
            let layers = normal_sample_coords(&s, &normals, layers_front, layers_behind, 1.0);
            prop_assert_eq!(layers.len(), (layers_front + layers_behind + 1) as usize);
        }

        /// No NaN values in any sample coordinate.
        #[test]
        fn prop_no_nan_in_sample_coords(
            layers_front in 0u32..3,
            layers_behind in 0u32..3,
            step in 0.1f32..5.0f32,
        ) {
            let s = flat_surface(4, 4);
            let normals = estimate_normals(&s);
            let layers = normal_sample_coords(&s, &normals, layers_front, layers_behind, step);
            for layer in &layers {
                for opt in layer.iter() {
                    if let Some(v) = opt {
                        prop_assert!(!v[0].is_nan() && !v[1].is_nan() && !v[2].is_nan());
                    }
                }
            }
        }
    }
}
