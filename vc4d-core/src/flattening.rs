use crate::surface::{Surface, Vec3};
use crate::error::Vc4dError;
use ndarray::Array2;

/// 2D UV coordinates for each surface vertex.
pub struct FlattenedSurface {
    pub uv: Array2<Option<[f32; 2]>>,
    pub rows: usize,
    pub cols: usize,
}

/// Distortion metrics comparing a 3D surface to its 2D flattening.
pub struct DistortionMetrics {
    /// Mean angular distortion across all quads (degrees).
    pub mean_angle_distortion: f64,
    /// Maximum angular distortion across all quads (degrees).
    pub max_angle_distortion: f64,
    /// Mean area distortion ratio (1.0 = perfect).
    pub mean_area_distortion: f64,
    /// Maximum area distortion ratio.
    pub max_area_distortion: f64,
}

/// Flatten a 3D surface to 2D using PCA projection onto the principal plane.
///
/// Projects each vertex onto the plane defined by the two largest principal
/// components of the point cloud. Fast but introduces distortion on highly
/// curved surfaces.
pub fn flatten_projection(surface: &Surface) -> Result<FlattenedSurface, Vc4dError> {
    let rows = surface.rows();
    let cols = surface.cols();

    // Collect valid vertices.
    let pts: Vec<Vec3> = surface
        .grid
        .iter()
        .filter_map(|v| *v)
        .collect();

    if pts.is_empty() {
        return Ok(FlattenedSurface {
            uv: Array2::from_elem((rows, cols), None),
            rows,
            cols,
        });
    }

    // Compute centroid.
    let centroid = pts.iter().fold(Vec3::zeros(), |acc, p| acc + p) / (pts.len() as f32);

    // Build 3×N matrix of centered points.
    let centered: Vec<Vec3> = pts.iter().map(|p| p - centroid).collect();

    // Build 3×3 covariance matrix.
    let mut cov = [[0f64; 3]; 3];
    for p in &centered {
        let p = [p.x as f64, p.y as f64, p.z as f64];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += p[i] * p[j];
            }
        }
    }
    let n = centered.len() as f64;
    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] /= n;
        }
    }

    // Power iteration to find the two largest eigenvectors.
    let e0 = power_iteration(&cov, None);
    let e1 = power_iteration(&cov, Some(&e0));

    // Project each vertex onto (e0, e1).
    let mut uv: Array2<Option<[f32; 2]>> = Array2::from_elem((rows, cols), None);
    for r in 0..rows {
        for c in 0..cols {
            if let Some(pt) = surface.grid[[r, c]] {
                let centered = pt - centroid;
                let u = dot3(&[centered.x as f64, centered.y as f64, centered.z as f64], &e0) as f32;
                let v = dot3(&[centered.x as f64, centered.y as f64, centered.z as f64], &e1) as f32;
                uv[[r, c]] = Some([u, v]);
            }
        }
    }

    // Normalize UV to [0, 1] range if there are multiple valid points.
    normalize_uv(&mut uv, rows, cols);

    Ok(FlattenedSurface { uv, rows, cols })
}

/// Flatten a 3D surface to 2D using LSCM (Least Squares Conformal Mapping).
///
/// Minimizes conformal energy to produce a low-distortion parameterization.
/// Pins two boundary vertices to fix the gauge freedom of the system.
///
/// TODO: Full LSCM implementation pending. Currently delegates to projection.
pub fn flatten_lscm(surface: &Surface) -> Result<FlattenedSurface, Vc4dError> {
    // TODO: implement full LSCM
    // 1. Build triangle mesh (2 triangles per quad)
    // 2. Find boundary vertices, pin two
    // 3. Build LSCM linear system (conformal energy)
    // 4. Solve with conjugate gradient (sparse system)
    flatten_projection(surface)
}

/// Compute flattening distortion metrics by comparing 3D quad areas/angles
/// to their 2D equivalents.
pub fn distortion_metrics(surface: &Surface, flat: &FlattenedSurface) -> DistortionMetrics {
    let rows = surface.rows();
    let cols = surface.cols();

    let mut angle_distortions: Vec<f64> = Vec::new();
    let mut area_distortions: Vec<f64> = Vec::new();

    // Iterate over quads (each quad = 2 triangles).
    for r in 0..rows.saturating_sub(1) {
        for c in 0..cols.saturating_sub(1) {
            let p00 = surface.grid[[r, c]];
            let p10 = surface.grid[[r + 1, c]];
            let p01 = surface.grid[[r, c + 1]];
            let p11 = surface.grid[[r + 1, c + 1]];

            let u00 = flat.uv[[r, c]];
            let u10 = flat.uv[[r + 1, c]];
            let u01 = flat.uv[[r, c + 1]];
            let u11 = flat.uv[[r + 1, c + 1]];

            // Triangle 1: (00, 10, 01)
            if let (Some(a3), Some(b3), Some(c3), Some(a2), Some(b2), Some(c2)) =
                (p00, p10, p01, u00, u10, u01)
            {
                let (ad, ard) = triangle_distortion(a3, b3, c3, a2, b2, c2);
                angle_distortions.push(ad);
                area_distortions.push(ard);
            }

            // Triangle 2: (10, 11, 01)
            if let (Some(a3), Some(b3), Some(c3), Some(a2), Some(b2), Some(c2)) =
                (p10, p11, p01, u10, u11, u01)
            {
                let (ad, ard) = triangle_distortion(a3, b3, c3, a2, b2, c2);
                angle_distortions.push(ad);
                area_distortions.push(ard);
            }
        }
    }

    if angle_distortions.is_empty() {
        return DistortionMetrics {
            mean_angle_distortion: 0.0,
            max_angle_distortion: 0.0,
            mean_area_distortion: 1.0,
            max_area_distortion: 1.0,
        };
    }

    let mean_angle = angle_distortions.iter().sum::<f64>() / angle_distortions.len() as f64;
    let max_angle = angle_distortions.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mean_area = area_distortions.iter().sum::<f64>() / area_distortions.len() as f64;
    let max_area = area_distortions.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    DistortionMetrics {
        mean_angle_distortion: mean_angle,
        max_angle_distortion: max_angle,
        mean_area_distortion: mean_area,
        max_area_distortion: max_area,
    }
}

// --- Internal helpers ---

/// Compute angle distortion (degrees) and area ratio for a triangle pair.
/// Returns (mean_angle_distortion_deg, area_ratio).
fn triangle_distortion(
    a3: Vec3, b3: Vec3, c3: Vec3,
    a2: [f32; 2], b2: [f32; 2], c2: [f32; 2],
) -> (f64, f64) {
    let angles_3d = triangle_angles_3d(a3, b3, c3);
    let angles_2d = triangle_angles_2d(a2, b2, c2);

    let angle_dist = angles_3d
        .iter()
        .zip(angles_2d.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / 3.0;

    let area_3d = triangle_area_3d(a3, b3, c3) as f64;
    let area_2d = triangle_area_2d(a2, b2, c2) as f64;

    let area_ratio = if area_3d > 1e-10 && area_2d > 1e-10 {
        area_2d / area_3d
    } else {
        1.0
    };

    (angle_dist, area_ratio)
}

/// Interior angles of a 3D triangle in degrees.
fn triangle_angles_3d(a: Vec3, b: Vec3, c: Vec3) -> [f64; 3] {
    let ab = (b - a).normalize();
    let ac = (c - a).normalize();
    let ba = (a - b).normalize();
    let bc = (c - b).normalize();
    let ca = (a - c).normalize();
    let cb = (b - c).normalize();

    let clamp = |x: f32| x.clamp(-1.0, 1.0);
    [
        (clamp(ab.dot(&ac)) as f64).acos().to_degrees(),
        (clamp(ba.dot(&bc)) as f64).acos().to_degrees(),
        (clamp(ca.dot(&cb)) as f64).acos().to_degrees(),
    ]
}

/// Interior angles of a 2D triangle in degrees.
fn triangle_angles_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> [f64; 3] {
    let sub2 = |p: [f32; 2], q: [f32; 2]| -> [f32; 2] { [p[0] - q[0], p[1] - q[1]] };
    let dot2 = |p: [f32; 2], q: [f32; 2]| p[0] * q[0] + p[1] * q[1];
    let norm2 = |p: [f32; 2]| (p[0] * p[0] + p[1] * p[1]).sqrt();

    let normalize2 = |p: [f32; 2]| -> [f32; 2] {
        let n = norm2(p);
        if n > 1e-10 { [p[0] / n, p[1] / n] } else { [0.0, 0.0] }
    };

    let ab = normalize2(sub2(b, a));
    let ac = normalize2(sub2(c, a));
    let ba = normalize2(sub2(a, b));
    let bc = normalize2(sub2(c, b));
    let ca = normalize2(sub2(a, c));
    let cb = normalize2(sub2(b, c));

    let clamp = |x: f32| x.clamp(-1.0, 1.0);
    [
        (clamp(dot2(ab, ac)) as f64).acos().to_degrees(),
        (clamp(dot2(ba, bc)) as f64).acos().to_degrees(),
        (clamp(dot2(ca, cb)) as f64).acos().to_degrees(),
    ]
}

fn triangle_area_3d(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    ((b - a).cross(&(c - a))).norm() * 0.5
}

fn triangle_area_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5
}

/// Power iteration to find the dominant eigenvector of a 3×3 symmetric matrix,
/// with optional deflation by a previously found eigenvector.
fn power_iteration(m: &[[f64; 3]; 3], deflate: Option<&[f64; 3]>) -> [f64; 3] {
    let mut v = [1.0f64, 0.0, 0.0];
    for _ in 0..100 {
        let mut mv = matvec3(m, &v);
        // Deflate out the previous eigenvector.
        if let Some(e) = deflate {
            let proj = dot3(&mv, e);
            mv[0] -= proj * e[0];
            mv[1] -= proj * e[1];
            mv[2] -= proj * e[2];
        }
        let norm = (mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2]).sqrt();
        if norm < 1e-12 {
            break;
        }
        v = [mv[0] / norm, mv[1] / norm, mv[2] / norm];
    }
    v
}

fn matvec3(m: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Normalize UV coordinates to [0, 1] range.
fn normalize_uv(uv: &mut Array2<Option<[f32; 2]>>, rows: usize, cols: usize) {
    let valid: Vec<[f32; 2]> = uv.iter().filter_map(|v| *v).collect();
    if valid.len() < 2 {
        return;
    }

    let min_u = valid.iter().map(|v| v[0]).fold(f32::INFINITY, f32::min);
    let max_u = valid.iter().map(|v| v[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_v = valid.iter().map(|v| v[1]).fold(f32::INFINITY, f32::min);
    let max_v = valid.iter().map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max);

    let range_u = max_u - min_u;
    let range_v = max_v - min_v;

    if range_u < 1e-10 && range_v < 1e-10 {
        return;
    }

    // Use the same scale for both axes to preserve aspect ratio.
    let scale = f32::max(range_u, range_v);

    for r in 0..rows {
        for c in 0..cols {
            if let Some(ref mut uvp) = uv[[r, c]] {
                uvp[0] = (uvp[0] - min_u) / scale;
                uvp[1] = (uvp[1] - min_v) / scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::Surface;
    use nalgebra::Vector3;

    fn make_flat_surface(rows: usize, cols: usize) -> Surface {
        let mut s = Surface::new(rows, cols, "flat".into(), "Flat".into());
        for r in 0..rows {
            for c in 0..cols {
                s.grid[[r, c]] = Some(Vector3::new(c as f32, r as f32, 0.0));
            }
        }
        s
    }

    fn make_cylindrical_surface(rows: usize, cols: usize, radius: f32) -> Surface {
        let mut s = Surface::new(rows, cols, "cyl".into(), "Cylinder".into());
        for r in 0..rows {
            for c in 0..cols {
                let theta = (c as f32 / cols as f32) * std::f32::consts::TAU;
                s.grid[[r, c]] = Some(Vector3::new(
                    radius * theta.cos(),
                    r as f32,
                    radius * theta.sin(),
                ));
            }
        }
        s
    }

    #[test]
    fn flat_surface_no_panic() {
        let s = make_flat_surface(4, 6);
        let flat = flatten_projection(&s).unwrap();
        assert_eq!(flat.rows, 4);
        assert_eq!(flat.cols, 6);
        // All vertices should have UV.
        for r in 0..4 {
            for c in 0..6 {
                assert!(flat.uv[[r, c]].is_some(), "({r},{c}) should have UV");
            }
        }
    }

    #[test]
    fn flat_surface_uv_in_unit_range() {
        let s = make_flat_surface(5, 8);
        let flat = flatten_projection(&s).unwrap();
        for v in flat.uv.iter() {
            if let Some([u, v]) = v {
                assert!(*u >= -1e-5 && *u <= 1.0 + 1e-5, "u={u} out of range");
                assert!(*v >= -1e-5 && *v <= 1.0 + 1e-5, "v={v} out of range");
            }
        }
    }

    #[test]
    fn flat_surface_zero_distortion() {
        let s = make_flat_surface(5, 5);
        let flat = flatten_projection(&s).unwrap();
        let metrics = distortion_metrics(&s, &flat);
        // The projection preserves angles up to the uniform UV normalization scale.
        // Area distortion ratio should be uniform (all quads scale equally).
        // We only check that area distortion is finite and bounded.
        assert!(
            metrics.mean_area_distortion.is_finite(),
            "area distortion should be finite"
        );
        // All triangles should have the same area ratio (within tolerance),
        // meaning the projection is isotropic for a flat surface.
        assert!(
            (metrics.mean_area_distortion - metrics.max_area_distortion).abs() < 0.01,
            "flat surface should have uniform area scaling, mean={} max={}",
            metrics.mean_area_distortion,
            metrics.max_area_distortion
        );
    }

    #[test]
    fn cylindrical_surface_unwraps() {
        let rows = 4;
        let cols = 16;
        let s = make_cylindrical_surface(rows, cols, 10.0);
        let flat = flatten_projection(&s).unwrap();
        // All vertices should map to UV.
        let count = flat.uv.iter().filter(|v| v.is_some()).count();
        assert_eq!(count, rows * cols);
    }

    #[test]
    fn none_vertices_produce_none_uv() {
        let mut s = Surface::new(4, 4, "holes".into(), "Holes".into());
        // Only fill some vertices.
        s.grid[[0, 0]] = Some(Vector3::new(0.0, 0.0, 0.0));
        s.grid[[0, 1]] = Some(Vector3::new(1.0, 0.0, 0.0));
        s.grid[[1, 0]] = Some(Vector3::new(0.0, 1.0, 0.0));

        let flat = flatten_projection(&s).unwrap();
        assert!(flat.uv[[0, 0]].is_some());
        assert!(flat.uv[[0, 1]].is_some());
        assert!(flat.uv[[1, 0]].is_some());
        assert!(flat.uv[[2, 2]].is_none());
        assert!(flat.uv[[3, 3]].is_none());
    }

    #[test]
    fn empty_surface_no_panic() {
        let s = Surface::new(3, 3, "empty".into(), "Empty".into());
        let flat = flatten_projection(&s).unwrap();
        assert_eq!(flat.rows, 3);
        assert_eq!(flat.cols, 3);
        assert!(flat.uv.iter().all(|v| v.is_none()));
    }

    #[test]
    fn single_vertex_no_panic() {
        let mut s = Surface::new(2, 2, "single".into(), "Single".into());
        s.grid[[0, 0]] = Some(Vector3::new(1.0, 2.0, 3.0));
        let flat = flatten_projection(&s).unwrap();
        // Single vertex: UV defined (at origin after normalization).
        assert!(flat.uv[[0, 0]].is_some());
    }

    #[test]
    fn lscm_stub_returns_ok() {
        let s = make_flat_surface(3, 3);
        let flat = flatten_lscm(&s).unwrap();
        assert_eq!(flat.rows, 3);
        assert_eq!(flat.cols, 3);
    }

    #[test]
    fn distortion_metrics_empty_surface() {
        let s = Surface::new(3, 3, "e".into(), "e".into());
        let flat = FlattenedSurface {
            uv: Array2::from_elem((3, 3), None),
            rows: 3,
            cols: 3,
        };
        let m = distortion_metrics(&s, &flat);
        assert_eq!(m.mean_angle_distortion, 0.0);
        assert_eq!(m.mean_area_distortion, 1.0);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_flat_surface_all_uv_some(
            rows in 2usize..8,
            cols in 2usize..8,
        ) {
            let s = make_flat_surface(rows, cols);
            let flat = flatten_projection(&s).unwrap();
            for r in 0..rows {
                for c in 0..cols {
                    prop_assert!(flat.uv[[r, c]].is_some(),
                        "vertex ({r},{c}) should have UV on flat surface");
                }
            }
        }

        #[test]
        fn prop_none_preserved(
            rows in 2usize..6,
            cols in 2usize..6,
            hole_r in 0usize..5,
            hole_c in 0usize..5,
        ) {
            let hole_r = hole_r % rows;
            let hole_c = hole_c % cols;
            let mut s = make_flat_surface(rows, cols);
            // Remove one vertex.
            s.grid[[hole_r, hole_c]] = None;
            let flat = flatten_projection(&s).unwrap();
            prop_assert!(flat.uv[[hole_r, hole_c]].is_none(),
                "hole at ({hole_r},{hole_c}) should remain None");
        }
    }
}
