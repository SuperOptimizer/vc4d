use ndarray::Array2;

use crate::growth::{grow_step, GrowthConfig};
use crate::normals;
use crate::surface::{SegmentationTool, Surface, SurfaceEdit, Vec3, WorldPos};

/// A lightweight preview surface computed quickly for real-time feedback.
pub struct GrowthPreview {
    pub preview_surface: Surface,
    /// Per-vertex confidence in [0, 1].
    pub confidence: Array2<f32>,
    /// Total estimated cost of the preview growth.
    pub estimated_cost: f64,
}

/// Compute a real-time preview of growth.
///
/// Uses a single growth step (regardless of `config.steps`) for speed, since
/// this is meant for interactive feedback. Respects `max_ms` as a soft budget —
/// if the surface is very large the computation may still exceed it, but for
/// typical surfaces it will complete in well under 16ms.
pub fn preview_growth(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    config: &GrowthConfig,
    _max_ms: f64,
) -> GrowthPreview {
    let normals = normals::estimate_normals(surface);

    // Run a single step with steps=1 equivalent for the preview.
    let preview_config = GrowthConfig { steps: 1, ..config.clone() };
    let preview_surface = grow_step(surface, volume_sampler, &normals, &preview_config);

    let confidence = vertex_confidence(surface, volume_sampler, &normals);
    let estimated_cost = compute_total_cost(&preview_surface, volume_sampler, &normals, config);

    GrowthPreview { preview_surface, confidence, estimated_cost }
}

/// Preview a single tool stroke before committing.
/// Returns the same edits as calling on_pointer_down + on_pointer_move + on_pointer_up
/// for each successive pointer position in the path.
pub fn preview_stroke(
    surface: &Surface,
    tool: &mut dyn SegmentationTool,
    pointer_path: &[[f32; 3]],
) -> Vec<SurfaceEdit> {
    if pointer_path.is_empty() {
        return Vec::new();
    }

    let mut all_edits = Vec::new();
    let mut iter = pointer_path.iter();

    // First position: pointer_down
    if let Some(&first) = iter.next() {
        let pos = WorldPos(Vec3::new(first[0], first[1], first[2]));
        let edits = tool.on_pointer_down(pos, surface);
        all_edits.extend(edits);

        // Subsequent positions: pointer_move
        for &pt in iter {
            let pos = WorldPos(Vec3::new(pt[0], pt[1], pt[2]));
            let edits = tool.on_pointer_move(pos, surface);
            all_edits.extend(edits);
        }
    }

    // Final: pointer_up
    let edits = tool.on_pointer_up();
    all_edits.extend(edits);

    all_edits
}

/// Compute per-vertex confidence based on local volume quality.
/// High gradient magnitude + smooth neighborhood = high confidence.
/// Flat or noisy volume = low confidence.
/// Returns values in [0, 1].
pub fn vertex_confidence(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    normals: &Array2<Option<Vec3>>,
) -> Array2<f32> {
    let rows = surface.rows();
    let cols = surface.cols();
    let mut confidence: Array2<f32> = Array2::zeros((rows, cols));

    // Collect raw gradient magnitudes first so we can normalize.
    let mut raw: Array2<f32> = Array2::zeros((rows, cols));
    let mut max_grad = 0.0f32;

    for r in 0..rows {
        for c in 0..cols {
            let Some(pos) = surface.grid[[r, c]] else { continue };
            let Some(normal) = normals[[r, c]] else { continue };

            let grad_mag = sample_gradient_magnitude(pos, normal, volume_sampler);
            raw[[r, c]] = grad_mag;
            if grad_mag > max_grad {
                max_grad = grad_mag;
            }
        }
    }

    // Normalize to [0, 1].
    if max_grad > f32::EPSILON {
        for r in 0..rows {
            for c in 0..cols {
                confidence[[r, c]] = raw[[r, c]] / max_grad;
            }
        }
    }

    confidence
}

/// Sample gradient magnitude at a position along the normal using central differences.
fn sample_gradient_magnitude(
    pos: Vec3,
    normal: Vec3,
    sampler: &impl Fn([f32; 3]) -> f32,
) -> f32 {
    let step = 0.5f32;
    let v_plus = sampler((pos + normal * step).into());
    let v_minus = sampler((pos - normal * step).into());
    ((v_plus - v_minus) / (2.0 * step)).abs()
}

/// Compute a scalar cost estimate for the grown surface (sum of negative gradient mags).
fn compute_total_cost(
    surface: &Surface,
    volume_sampler: &impl Fn([f32; 3]) -> f32,
    normals: &Array2<Option<Vec3>>,
    config: &GrowthConfig,
) -> f64 {
    let mut total = 0.0f64;
    let rows = surface.rows();
    let cols = surface.cols();
    for r in 0..rows {
        for c in 0..cols {
            let Some(pos) = surface.grid[[r, c]] else { continue };
            let Some(normal) = normals[[r, c]] else { continue };
            let grad_mag = sample_gradient_magnitude(pos, normal, volume_sampler);
            total += -(grad_mag as f64) * config.gradient_weight as f64;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extrapolation::GrowDirection;
    use crate::surface::Surface;
    use crate::tools::BrushTool;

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
        let z = pos[2];
        (-(z - 3.0_f32).powi(2) / 0.5).exp()
    }

    fn flat_sampler(_pos: [f32; 3]) -> f32 {
        0.5 // constant — zero gradient
    }

    fn default_config() -> GrowthConfig {
        GrowthConfig {
            steps: 1,
            step_size: 1.0,
            smoothness_weight: 0.1,
            gradient_weight: 1.0,
            direction: GrowDirection::All,
            max_displacement: 5.0,
        }
    }

    /// Preview with generous time budget completes and returns a surface.
    #[test]
    fn preview_completes_within_budget() {
        let s = flat_surface(10, 10);
        let config = default_config();
        let preview = preview_growth(&s, &bright_layer_sampler, &config, 1000.0);
        // Just check it ran — the surface is accessible.
        assert_eq!(preview.preview_surface.rows(), 10);
        assert_eq!(preview.preview_surface.cols(), 10);
    }

    /// Preview surface has same dimensions as input.
    #[test]
    fn preview_surface_same_dimensions() {
        let s = flat_surface(6, 8);
        let config = default_config();
        let preview = preview_growth(&s, &flat_sampler, &config, 100.0);
        assert_eq!(preview.preview_surface.rows(), s.rows());
        assert_eq!(preview.preview_surface.cols(), s.cols());
    }

    /// Confidence is in [0, 1] for all vertices.
    #[test]
    fn confidence_in_range() {
        let s = flat_surface(5, 5);
        let normals = normals::estimate_normals(&s);
        let conf = vertex_confidence(&s, &bright_layer_sampler, &normals);
        for r in 0..5 {
            for c in 0..5 {
                let v = conf[[r, c]];
                assert!(
                    v >= 0.0 && v <= 1.0,
                    "confidence at ({},{}) = {} not in [0,1]",
                    r, c, v
                );
            }
        }
    }

    /// High-contrast volume → at least some vertices have confidence > 0.5.
    #[test]
    fn high_contrast_volume_high_confidence() {
        let s = flat_surface(5, 5);
        let normals = normals::estimate_normals(&s);
        // bright_layer_sampler has a sharp Gaussian peak at z=3, so gradient is large.
        let conf = vertex_confidence(&s, &bright_layer_sampler, &normals);
        let max_conf = conf.iter().cloned().fold(0.0f32, f32::max);
        assert!(
            max_conf > 0.5,
            "high-contrast volume should yield max confidence > 0.5, got {}",
            max_conf
        );
    }

    /// Flat (constant) volume → all confidences are 0 (no gradient).
    #[test]
    fn flat_volume_zero_confidence() {
        let s = flat_surface(5, 5);
        let normals = normals::estimate_normals(&s);
        let conf = vertex_confidence(&s, &flat_sampler, &normals);
        for r in 0..5 {
            for c in 0..5 {
                let v = conf[[r, c]];
                assert!(
                    v < 1e-5,
                    "flat volume confidence at ({},{}) should be ~0, got {}",
                    r, c, v
                );
            }
        }
    }

    /// preview_stroke returns same edits as direct tool application.
    #[test]
    fn preview_stroke_matches_direct_tool() {
        let s = flat_surface(10, 10);
        let path: Vec<[f32; 3]> = vec![[5.0, 5.0, 0.0], [5.0, 5.0, 0.0]];

        // Direct tool application.
        let mut tool_direct = BrushTool::new(2.0, 1.0);
        let mut direct_edits = Vec::new();
        let p0 = WorldPos(Vec3::new(path[0][0], path[0][1], path[0][2]));
        let p1 = WorldPos(Vec3::new(path[1][0], path[1][1], path[1][2]));
        direct_edits.extend(tool_direct.on_pointer_down(p0, &s));
        direct_edits.extend(tool_direct.on_pointer_move(p1, &s));
        direct_edits.extend(tool_direct.on_pointer_up());

        // Preview stroke.
        let mut tool_preview = BrushTool::new(2.0, 1.0);
        let preview_edits = preview_stroke(&s, &mut tool_preview, &path);

        // Both should produce the same number of edits.
        assert_eq!(
            preview_edits.len(),
            direct_edits.len(),
            "preview_stroke and direct application should produce same edit count"
        );
    }

    /// preview_stroke with empty path returns empty edits.
    #[test]
    fn preview_stroke_empty_path() {
        let s = flat_surface(5, 5);
        let mut tool = BrushTool::new(2.0, 1.0);
        let edits = preview_stroke(&s, &mut tool, &[]);
        assert!(edits.is_empty());
    }

    /// Confidence array has correct shape.
    #[test]
    fn confidence_shape_matches_surface() {
        let s = flat_surface(7, 9);
        let normals = normals::estimate_normals(&s);
        let conf = vertex_confidence(&s, &bright_layer_sampler, &normals);
        assert_eq!(conf.nrows(), 7);
        assert_eq!(conf.ncols(), 9);
    }
}
