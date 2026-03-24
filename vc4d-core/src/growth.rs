use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::extrapolation::GrowDirection;
use crate::normals;
use crate::surface::{Surface, Vec3};

/// Configuration for surface growth.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrowthConfig {
    pub steps: u32,
    pub step_size: f32,
    pub smoothness_weight: f32,
    pub gradient_weight: f32,
    pub direction: GrowDirection,
    pub max_displacement: f32,
}

impl Default for GrowthConfig {
    fn default() -> Self {
        Self {
            steps: 1,
            step_size: 1.0,
            smoothness_weight: 0.1,
            gradient_weight: 1.0,
            direction: GrowDirection::All,
            max_displacement: 5.0,
        }
    }
}

/// Grow a surface by multiple steps.
pub fn grow(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    config: &GrowthConfig,
) -> Surface {
    let mut result = clone_surface(surface);
    for _ in 0..config.steps {
        let normals = normals::estimate_normals(&result);
        result = grow_step(&result, volume_sampler, &normals, config);
    }
    result
}

/// Grow a surface by one step using gradient-guided optimization.
/// For each edge vertex:
///   1. Sample volume along the normal direction at offsets [-2, -1, 0, +1, +2] * step_size
///   2. Find the offset with highest gradient magnitude
///   3. Displace the vertex toward the gradient maximum, clamped to max_displacement
/// Then apply one pass of Laplacian smoothing.
pub fn grow_step(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    normals: &Array2<Option<Vec3>>,
    config: &GrowthConfig,
) -> Surface {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut result = clone_surface(surface);

    // Identify edge vertices (those adjacent to at least one None entry).
    for r in 0..rows {
        for c in 0..cols {
            let Some(pos) = surface.grid[[r, c]] else { continue };
            let Some(normal) = normals[[r, c]] else { continue };

            if !is_edge_vertex(surface, r, c) {
                continue;
            }

            // Sample at offsets [-2, -1, 0, +1, +2] * step_size along the normal.
            let offsets: [f32; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
            let best_offset = find_best_offset(pos, normal, &offsets, config.step_size, volume_sampler, config);

            let displacement = best_offset.clamp(-config.max_displacement, config.max_displacement);
            result.grid[[r, c]] = Some(pos + normal * displacement);
        }
    }

    normals::smooth_surface(&mut result, 1, config.smoothness_weight.clamp(0.0, 1.0));
    result
}

/// Returns true if the vertex at (r, c) is adjacent to at least one None cell
/// (i.e., it's on the boundary of the surface).
fn is_edge_vertex(surface: &Surface, r: usize, c: usize) -> bool {
    let rows = surface.rows();
    let cols = surface.cols();

    let neighbors = [
        if r > 0 { surface.grid[[r - 1, c]] } else { None },
        if r + 1 < rows { surface.grid[[r + 1, c]] } else { None },
        if c > 0 { surface.grid[[r, c - 1]] } else { None },
        if c + 1 < cols { surface.grid[[r, c + 1]] } else { None },
    ];

    // Edge if any neighbor is None OR if on the grid boundary
    r == 0 || r + 1 == rows || c == 0 || c + 1 == cols
        || neighbors.iter().any(|n| n.is_none())
}

/// Find the best displacement offset along the normal by evaluating the vertex cost.
/// Tie-breaks in favor of zero displacement (no movement).
fn find_best_offset(
    pos: Vec3,
    normal: Vec3,
    offsets: &[f32],
    step_size: f32,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    config: &GrowthConfig,
) -> f32 {
    let mut best_offset = 0.0f32;
    let zero_cost = {
        let grad = sample_gradient(pos, normal, volume_sampler);
        -(grad.abs() as f64) * config.gradient_weight as f64
    };
    let mut best_cost = zero_cost;

    for &offset_factor in offsets {
        if offset_factor == 0.0 {
            continue;
        }
        let displacement = offset_factor * step_size;
        let candidate = pos + normal * displacement;
        let grad = sample_gradient(candidate, normal, volume_sampler);
        let grad_cost = -(grad.abs() as f64) * config.gradient_weight as f64;

        // Only move if strictly better (prefer no movement on ties)
        if grad_cost < best_cost {
            best_cost = grad_cost;
            best_offset = displacement;
        }
    }

    best_offset
}

/// Sample the volume gradient along the normal at a position.
fn sample_gradient(
    pos: Vec3,
    normal: Vec3,
    sampler: &impl Fn([f32; 3]) -> f32,
) -> f32 {
    let step = 0.5;
    let v_plus = sampler((pos + normal * step).into());
    let v_minus = sampler((pos - normal * step).into());
    (v_plus - v_minus) / (2.0 * step)
}

fn clone_surface(surface: &Surface) -> Surface {
    Surface {
        grid: surface.grid.clone(),
        mask: surface.mask.clone(),
        id: surface.id.clone(),
        name: surface.name.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    fn flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "t".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    fn bright_layer_sampler(pos: [f32; 3]) -> f32 {
        // Bright layer at z=3.0: Gaussian peak
        let z = pos[2];
        (-(z - 3.0).powi(2) / 0.5).exp()
    }

    fn zero_sampler(_pos: [f32; 3]) -> f32 {
        0.0
    }

    fn config_default() -> GrowthConfig {
        GrowthConfig {
            steps: 1,
            step_size: 1.0,
            smoothness_weight: 0.1,
            gradient_weight: 1.0,
            direction: GrowDirection::All,
            max_displacement: 5.0,
        }
    }

    /// steps=0 returns same surface (no change)
    #[test]
    fn steps_zero_returns_same_surface() {
        let s = flat_surface(5, 5);
        let config = GrowthConfig { steps: 0, ..config_default() };
        let result = grow(&s, &bright_layer_sampler, &config);
        for r in 0..5 {
            for c in 0..5 {
                let orig = s.grid[[r, c]].unwrap();
                let res = result.grid[[r, c]].unwrap();
                let diff = (orig - res).norm();
                assert!(diff < 1e-5, "steps=0 should not move vertex at ({},{})", r, c);
            }
        }
    }

    /// gradient_weight=0 → no movement (cost function ignores gradient, best_offset stays 0)
    #[test]
    fn gradient_weight_zero_no_movement() {
        let s = flat_surface(5, 5);
        let config = GrowthConfig {
            gradient_weight: 0.0,
            smoothness_weight: 0.0,
            ..config_default()
        };
        let result = grow(&s, &bright_layer_sampler, &config);
        for r in 0..5 {
            for c in 0..5 {
                let orig = s.grid[[r, c]].unwrap();
                let res = result.grid[[r, c]].unwrap();
                let diff = (orig - res).norm();
                assert!(diff < 1e-4, "gradient_weight=0 should not move vertex at ({},{}), diff={}", r, c, diff);
            }
        }
    }

    /// Grow a flat surface toward a bright layer → edge vertices move toward z=3
    #[test]
    fn grow_toward_bright_layer() {
        let s = flat_surface(5, 5);
        let config = GrowthConfig {
            smoothness_weight: 0.0,
            ..config_default()
        };
        let result = grow(&s, &bright_layer_sampler, &config);

        // Edge vertices should move toward z=3 (positive z direction since surface normals point +z)
        let mut any_moved = false;
        for r in 0..5 {
            for c in 0..5 {
                if is_edge_vertex(&s, r, c) {
                    let orig = s.grid[[r, c]].unwrap();
                    let res = result.grid[[r, c]].unwrap();
                    if (res[2] - orig[2]).abs() > 1e-5 {
                        any_moved = true;
                        // Should move toward z=3 (positive)
                        assert!(res[2] > orig[2], "edge vertex should move toward bright layer at z=3");
                    }
                }
            }
        }
        assert!(any_moved, "at least one edge vertex should have moved");
    }

    /// max_displacement clamps extreme displacements
    #[test]
    fn max_displacement_clamps() {
        let s = flat_surface(5, 5);
        let config = GrowthConfig {
            max_displacement: 0.5,
            step_size: 5.0,
            smoothness_weight: 0.0,
            ..config_default()
        };
        let result = grow(&s, &bright_layer_sampler, &config);
        for r in 0..5 {
            for c in 0..5 {
                let orig = s.grid[[r, c]].unwrap();
                let res = result.grid[[r, c]].unwrap();
                let displacement = (res - orig).norm();
                // After smoothing, displacement might spread slightly, but shouldn't be large
                assert!(
                    displacement <= 1.0,
                    "displacement at ({},{}) = {} exceeds reasonable bound after clamping",
                    r, c, displacement
                );
            }
        }
    }

    /// smoothness_weight=1 keeps surface flat (smoothing dominates)
    #[test]
    fn high_smoothness_keeps_surface_flat() {
        let s = flat_surface(7, 7);
        let config = GrowthConfig {
            smoothness_weight: 1.0,
            gradient_weight: 0.1,
            steps: 3,
            ..config_default()
        };
        let result = grow(&s, &bright_layer_sampler, &config);

        // Compute z-variance — should be small with high smoothness
        let z_vals: Vec<f32> = (0..7)
            .flat_map(|r| (0..7).map(move |c| (r, c)))
            .filter_map(|(r, c)| result.grid[[r, c]].map(|v| v[2]))
            .collect();
        let mean = z_vals.iter().sum::<f32>() / z_vals.len() as f32;
        let variance = z_vals.iter().map(|&z| (z - mean).powi(2)).sum::<f32>() / z_vals.len() as f32;
        assert!(variance < 1.0, "high smoothness should keep surface relatively flat, variance={}", variance);
    }

    /// Edge detection: only boundary vertices are candidates for growth
    #[test]
    fn only_edge_vertices_are_candidates() {
        let s = flat_surface(5, 5);
        // Interior vertices (1..4, 1..4) should not be edge vertices for a fully filled surface
        for r in 1..4 {
            for c in 1..4 {
                assert!(
                    !is_edge_vertex(&s, r, c),
                    "interior vertex ({},{}) should not be an edge vertex",
                    r, c
                );
            }
        }
        // Boundary vertices should be edge vertices
        for r in 0..5 {
            assert!(is_edge_vertex(&s, r, 0), "left edge ({},0) should be edge", r);
            assert!(is_edge_vertex(&s, r, 4), "right edge ({},4) should be edge", r);
        }
        for c in 0..5 {
            assert!(is_edge_vertex(&s, 0, c), "top edge (0,{}) should be edge", c);
            assert!(is_edge_vertex(&s, 4, c), "bottom edge (4,{}) should be edge", c);
        }
    }

    /// Interior vertices don't move (only edge vertices are candidates)
    #[test]
    fn interior_vertices_unchanged() {
        let s = flat_surface(7, 7);
        let config = GrowthConfig {
            smoothness_weight: 0.0,
            ..config_default()
        };
        let result = grow(&s, &bright_layer_sampler, &config);
        // Interior vertices should not be directly displaced (only edge vertices are)
        for r in 1..6 {
            for c in 1..6 {
                let orig = s.grid[[r, c]].unwrap();
                let res = result.grid[[r, c]].unwrap();
                // With no smoothing, interior vertices stay put
                let diff = (orig - res).norm();
                assert!(
                    diff < 1e-5,
                    "interior vertex ({},{}) moved by {} with smoothness=0",
                    r, c, diff
                );
            }
        }
    }

    /// Vertices adjacent to None are treated as edge vertices
    #[test]
    fn none_neighbors_make_edge_vertex() {
        let mut s = flat_surface(5, 5);
        // Poke a hole at (2,3) - vertex (2,2) becomes an edge vertex
        s.grid[[2, 3]] = None;
        assert!(is_edge_vertex(&s, 2, 2), "vertex adjacent to None should be edge vertex");
    }

    /// grow preserves grid dimensions
    #[test]
    fn grow_preserves_dimensions() {
        let s = flat_surface(6, 8);
        let config = config_default();
        let result = grow(&s, &zero_sampler, &config);
        assert_eq!(result.rows(), s.rows());
        assert_eq!(result.cols(), s.cols());
    }
}
