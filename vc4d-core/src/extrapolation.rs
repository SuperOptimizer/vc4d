use serde::{Deserialize, Serialize};

use crate::surface::{Surface, Vec3};

/// Which edges to grow.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum GrowDirection {
    Up,    // decrease row index (grow toward row 0)
    Down,  // increase row index
    Left,  // decrease col index
    Right, // increase col index
    All,   // grow all four edges
}

/// Extrapolation method for extending a surface.
#[derive(Clone, Copy, Debug)]
pub enum ExtrapolationMethod {
    /// Extend by linear extrapolation from the last two edge vertices.
    Linear,
    /// Extend by quadratic fit through the last three vertices.
    Quadratic,
}

// ---------------------------------------------------------------------------
// 1D extrapolation helpers
// ---------------------------------------------------------------------------

/// Linear extrapolation: project `steps` new positions beyond `p1`,
/// given the direction from `p0` to `p1`.
fn extrapolate_linear(p0: Vec3, p1: Vec3, steps: u32) -> Vec<Option<Vec3>> {
    let delta = p1 - p0;
    (1..=steps).map(|s| Some(p1 + delta * s as f32)).collect()
}

/// Quadratic extrapolation: fit a quadratic through p0, p1, p2 (evenly spaced,
/// at parameter t = 0, 1, 2) and evaluate at t = 3, 4, …, 2+steps.
fn extrapolate_quadratic(p0: Vec3, p1: Vec3, p2: Vec3, steps: u32) -> Vec<Option<Vec3>> {
    // Quadratic through three points at t=0,1,2:
    //   a = 0.5*p0 - p1 + 0.5*p2
    //   b = -1.5*p0 + 2*p1 - 0.5*p2
    //   c = p0
    //   q(t) = a*t^2 + b*t + c
    let a = p0 * 0.5 - p1 + p2 * 0.5;
    let b = p0 * (-1.5) + p1 * 2.0 - p2 * 0.5;
    let c = p0;
    (1..=steps)
        .map(|s| {
            let t = (2 + s) as f32;
            Some(a * t * t + b * t + c)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Per-direction growth helpers
// ---------------------------------------------------------------------------

/// Collect vertices along a column (fixed col, varying row), front-to-back.
/// Returns `(row_index, Vec3)` pairs for valid vertices only.
fn col_vertices(surface: &Surface, col: usize) -> Vec<(usize, Vec3)> {
    (0..surface.rows())
        .filter_map(|r| surface.grid[[r, col]].map(|v| (r, v)))
        .collect()
}

/// Collect vertices along a row (fixed row, varying col), front-to-back.
fn row_vertices(surface: &Surface, row: usize) -> Vec<(usize, Vec3)> {
    (0..surface.cols())
        .filter_map(|c| surface.grid[[row, c]].map(|v| (c, v)))
        .collect()
}

/// Extrapolate `steps` new positions beyond the end of a sequence of valid
/// vertices, using the chosen method. Returns `None` if there aren't enough
/// points to fit the method (2 for linear, 3 for quadratic).
fn extend_sequence(pts: &[Vec3], steps: u32, method: ExtrapolationMethod) -> Vec<Option<Vec3>> {
    match method {
        ExtrapolationMethod::Linear => {
            if pts.len() < 2 { return vec![None; steps as usize]; }
            let n = pts.len();
            extrapolate_linear(pts[n - 2], pts[n - 1], steps)
        }
        ExtrapolationMethod::Quadratic => {
            if pts.len() < 3 {
                // Fall back to linear when we don't have 3 points.
                if pts.len() < 2 { return vec![None; steps as usize]; }
                let n = pts.len();
                return extrapolate_linear(pts[n - 2], pts[n - 1], steps);
            }
            let n = pts.len();
            extrapolate_quadratic(pts[n - 3], pts[n - 2], pts[n - 1], steps)
        }
    }
}

/// Grow downward (append rows at the end).
fn grow_down(surface: &Surface, steps: u32, method: ExtrapolationMethod) -> Surface {
    if steps == 0 { return clone_surface(surface); }
    let new_rows = surface.rows() + steps as usize;
    let cols = surface.cols();
    let mut out = Surface::new(new_rows, cols, surface.id.clone(), surface.name.clone());

    // Copy existing data.
    for r in 0..surface.rows() {
        for c in 0..cols {
            out.grid[[r, c]] = surface.grid[[r, c]];
            out.mask[[r, c]] = surface.mask[[r, c]];
        }
    }

    // Extrapolate each column downward.
    for c in 0..cols {
        let pts: Vec<Vec3> = col_vertices(surface, c).into_iter().map(|(_, v)| v).collect();
        let new_pts = extend_sequence(&pts, steps, method);
        for (i, pt) in new_pts.into_iter().enumerate() {
            out.grid[[surface.rows() + i, c]] = pt;
        }
    }
    out
}

/// Grow upward (prepend rows at the front).
fn grow_up(surface: &Surface, steps: u32, method: ExtrapolationMethod) -> Surface {
    if steps == 0 { return clone_surface(surface); }
    let s = steps as usize;
    let new_rows = surface.rows() + s;
    let cols = surface.cols();
    let mut out = Surface::new(new_rows, cols, surface.id.clone(), surface.name.clone());

    // Copy existing data offset by `steps`.
    for r in 0..surface.rows() {
        for c in 0..cols {
            out.grid[[r + s, c]] = surface.grid[[r, c]];
            out.mask[[r + s, c]] = surface.mask[[r, c]];
        }
    }

    // Extrapolate each column upward (reverse the column, extend, reverse back).
    for c in 0..cols {
        let mut pts: Vec<Vec3> = col_vertices(surface, c).into_iter().map(|(_, v)| v).collect();
        pts.reverse(); // now front = original row 0
        let new_pts = extend_sequence(&pts, steps, method);
        // new_pts[0] is the new row closest to original row 0, i.e. out row s-1.
        for (i, pt) in new_pts.into_iter().enumerate() {
            let dest_row = s - 1 - i;
            out.grid[[dest_row, c]] = pt;
        }
    }
    out
}

/// Grow rightward (append cols at the end).
fn grow_right(surface: &Surface, steps: u32, method: ExtrapolationMethod) -> Surface {
    if steps == 0 { return clone_surface(surface); }
    let rows = surface.rows();
    let new_cols = surface.cols() + steps as usize;
    let mut out = Surface::new(rows, new_cols, surface.id.clone(), surface.name.clone());

    for r in 0..rows {
        for c in 0..surface.cols() {
            out.grid[[r, c]] = surface.grid[[r, c]];
            out.mask[[r, c]] = surface.mask[[r, c]];
        }
    }

    for r in 0..rows {
        let pts: Vec<Vec3> = row_vertices(surface, r).into_iter().map(|(_, v)| v).collect();
        let new_pts = extend_sequence(&pts, steps, method);
        for (i, pt) in new_pts.into_iter().enumerate() {
            out.grid[[r, surface.cols() + i]] = pt;
        }
    }
    out
}

/// Grow leftward (prepend cols at the front).
fn grow_left(surface: &Surface, steps: u32, method: ExtrapolationMethod) -> Surface {
    if steps == 0 { return clone_surface(surface); }
    let s = steps as usize;
    let rows = surface.rows();
    let new_cols = surface.cols() + s;
    let mut out = Surface::new(rows, new_cols, surface.id.clone(), surface.name.clone());

    for r in 0..rows {
        for c in 0..surface.cols() {
            out.grid[[r, c + s]] = surface.grid[[r, c]];
            out.mask[[r, c + s]] = surface.mask[[r, c]];
        }
    }

    for r in 0..rows {
        let mut pts: Vec<Vec3> = row_vertices(surface, r).into_iter().map(|(_, v)| v).collect();
        pts.reverse();
        let new_pts = extend_sequence(&pts, steps, method);
        for (i, pt) in new_pts.into_iter().enumerate() {
            let dest_col = s - 1 - i;
            out.grid[[r, dest_col]] = pt;
        }
    }
    out
}

fn clone_surface(surface: &Surface) -> Surface {
    let mut out = Surface::new(
        surface.rows(),
        surface.cols(),
        surface.id.clone(),
        surface.name.clone(),
    );
    for r in 0..surface.rows() {
        for c in 0..surface.cols() {
            out.grid[[r, c]] = surface.grid[[r, c]];
            out.mask[[r, c]] = surface.mask[[r, c]];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Extend a surface by growing its edges outward.
///
/// `direction` controls which edges to grow. `steps` is the number of new
/// grid rows/columns to add. Returns a new, larger surface with the original
/// data plus extrapolated edge positions.
///
/// Columns (or rows) that have fewer than 2 valid vertices produce `None`
/// entries in the new region — they are skipped without panicking.
pub fn extrapolate_surface(
    surface: &Surface,
    direction: GrowDirection,
    steps: u32,
    method: ExtrapolationMethod,
) -> Surface {
    match direction {
        GrowDirection::Down => grow_down(surface, steps, method),
        GrowDirection::Up => grow_up(surface, steps, method),
        GrowDirection::Right => grow_right(surface, steps, method),
        GrowDirection::Left => grow_left(surface, steps, method),
        GrowDirection::All => {
            let s = grow_down(surface, steps, method);
            let s = grow_up(&s, steps, method);
            let s = grow_right(&s, steps, method);
            grow_left(&s, steps, method)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;

    /// Flat surface: all z=0, grid[r][c] = (c as f32, r as f32, 0.0).
    fn flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "flat".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    /// Tilted surface: z = r as f32 (tilts along row axis).
    fn tilted_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "tilted".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, r as f32));
            }
        }
        s
    }

    /// Curved surface: z = r^2 / 4.0.
    fn curved_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "t".into(), "curved".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vec3::new(c as f32, r as f32, (r * r) as f32 / 4.0));
            }
        }
        s
    }

    #[test]
    fn steps_zero_returns_same_shape() {
        let s = flat_surface(4, 4);
        for dir in [
            GrowDirection::Down,
            GrowDirection::Up,
            GrowDirection::Left,
            GrowDirection::Right,
        ] {
            let out = extrapolate_surface(&s, dir, 0, ExtrapolationMethod::Linear);
            assert_eq!(out.rows(), s.rows());
            assert_eq!(out.cols(), s.cols());
        }
    }

    #[test]
    fn linear_flat_surface_grows_flat() {
        let s = flat_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::Down, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.rows(), 6);
        // New rows should have z ≈ 0 (flat extension).
        for c in 0..4usize {
            for r in 4..6usize {
                let v = out.grid[[r, c]].expect("extrapolated vertex should exist");
                assert!((v.z - 0.0).abs() < 1e-4,
                    "flat extension z should be 0, got {} at ({r},{c})", v.z);
            }
        }
    }

    #[test]
    fn linear_tilted_surface_continues_tilt() {
        let s = tilted_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::Down, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.rows(), 6);
        // z at new row r should equal r (the tilt continues).
        for c in 0..4usize {
            for r in 4..6usize {
                let v = out.grid[[r, c]].expect("extrapolated vertex should exist");
                assert!((v.z - r as f32).abs() < 1e-3,
                    "tilted extension z should be {r}, got {} at ({r},{c})", v.z);
            }
        }
    }

    #[test]
    fn quadratic_curved_surface_follows_curve() {
        // z = r^2/4; quadratic extrapolation from rows 0,1,2 should predict
        // rows 3 and 4 accurately.
        let s = curved_surface(3, 4);
        let out = extrapolate_surface(&s, GrowDirection::Down, 2, ExtrapolationMethod::Quadratic);
        assert_eq!(out.rows(), 5);
        for c in 0..4usize {
            let expected_3 = (3 * 3) as f32 / 4.0;
            let expected_4 = (4 * 4) as f32 / 4.0;
            let v3 = out.grid[[3, c]].unwrap();
            let v4 = out.grid[[4, c]].unwrap();
            assert!((v3.z - expected_3).abs() < 0.1,
                "quadratic z at row 3 should be ~{expected_3}, got {}", v3.z);
            assert!((v4.z - expected_4).abs() < 0.1,
                "quadratic z at row 4 should be ~{expected_4}, got {}", v4.z);
        }
    }

    #[test]
    fn grow_all_expands_all_edges() {
        let s = flat_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::All, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.rows(), 4 + 2 * 2); // +2 top, +2 bottom
        assert_eq!(out.cols(), 4 + 2 * 2); // +2 left, +2 right
    }

    #[test]
    fn none_vertex_column_produces_none_extension() {
        // Surface with column 2 entirely None — extrapolated entries should be None.
        let mut s = flat_surface(4, 4);
        for r in 0..4usize {
            s.grid[[r, 2]] = None;
        }
        let out = extrapolate_surface(&s, GrowDirection::Down, 2, ExtrapolationMethod::Linear);
        for r in 4..6usize {
            assert!(out.grid[[r, 2]].is_none(),
                "None column should produce None in extension at row {r}");
        }
    }

    #[test]
    fn grow_up_prepends_rows() {
        let s = tilted_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::Up, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.rows(), 6);
        // Original row 0 (z=0) should now be at row 2.
        for c in 0..4usize {
            let v = out.grid[[2, c]].unwrap();
            assert!((v.z - 0.0).abs() < 1e-4, "original row 0 z should be 0, got {}", v.z);
        }
        // New rows 0 and 1 should extrapolate backward (z < 0 for tilted surface).
        let v0 = out.grid[[0, 0]].unwrap();
        let v1 = out.grid[[1, 0]].unwrap();
        assert!(v0.z < v1.z, "z should decrease going up");
    }

    #[test]
    fn grow_right_appends_cols() {
        let s = flat_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::Right, 3, ExtrapolationMethod::Linear);
        assert_eq!(out.cols(), 7);
        // All new vertices should have z≈0.
        for r in 0..4usize {
            for c in 4..7usize {
                let v = out.grid[[r, c]].unwrap();
                assert!((v.z - 0.0).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn grow_left_prepends_cols() {
        let s = flat_surface(4, 4);
        let out = extrapolate_surface(&s, GrowDirection::Left, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.cols(), 6);
        // Original col 0 should now be at col 2.
        for r in 0..4usize {
            let orig = s.grid[[r, 0]].unwrap();
            let new = out.grid[[r, 2]].unwrap();
            assert!((orig.x - new.x).abs() < 1e-4 && (orig.z - new.z).abs() < 1e-4);
        }
    }

    #[test]
    fn round_trip_trim_matches_original() {
        // Extrapolate down then trim back to original rows → should match original.
        let s = tilted_surface(5, 5);
        let grown = extrapolate_surface(&s, GrowDirection::Down, 3, ExtrapolationMethod::Linear);
        assert_eq!(grown.rows(), 8);
        // Rows 0..5 of grown should match s exactly.
        for r in 0..5usize {
            for c in 0..5usize {
                let orig = s.grid[[r, c]];
                let trimmed = grown.grid[[r, c]];
                match (orig, trimmed) {
                    (Some(a), Some(b)) => {
                        assert!((a - b).norm() < 1e-5,
                            "mismatch at ({r},{c}): orig={a:?} trimmed={b:?}");
                    }
                    (None, None) => {}
                    _ => panic!("None/Some mismatch at ({r},{c})"),
                }
            }
        }
    }

    #[test]
    fn single_row_surface_linear_grow_down() {
        // A single-row surface has only one vertex per column — less than 2,
        // so linear extrapolation should produce None.
        let s = flat_surface(1, 4);
        let out = extrapolate_surface(&s, GrowDirection::Down, 2, ExtrapolationMethod::Linear);
        assert_eq!(out.rows(), 3);
        for c in 0..4usize {
            // Only 1 point per column → can't extrapolate linearly.
            assert!(out.grid[[1, c]].is_none() && out.grid[[2, c]].is_none(),
                "single-row column should extrapolate to None");
        }
    }
}
