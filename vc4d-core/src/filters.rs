/// 3D image filters for fiber/sheet detection.
///
/// Implements Gaussian blur, structure tensor, and the Frangi sheetness filter
/// used to detect papyrus sheet-like structures in volume data.

// ── 3D Gaussian blur ──────────────────────────────────────────────────────────

/// 3D Gaussian blur with a separable kernel applied in x → y → z order.
///
/// `data` is a flat z-major (C-order) array of length `shape[0]*shape[1]*shape[2]`.
/// Kernel half-width = `ceil(3 * sigma)` voxels (≈ ±3σ coverage).
/// Returns blurred data with the same layout.
///
/// Boundary: mirror/reflect padding (avoids dark edge artifacts).
pub fn gaussian_blur_3d(data: &[f32], shape: [u32; 3], sigma: f32) -> Vec<f32> {
    let [nz, ny, nx] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
    assert_eq!(data.len(), nz * ny * nx, "data length must equal shape product");

    if sigma <= 0.0 {
        return data.to_vec();
    }

    let kernel = gaussian_kernel_1d(sigma);

    // blur x
    let mut buf = blur_axis(data, nz, ny, nx, Axis::X, &kernel);
    // blur y
    buf = blur_axis(&buf, nz, ny, nx, Axis::Y, &kernel);
    // blur z
    buf = blur_axis(&buf, nz, ny, nx, Axis::Z, &kernel);
    buf
}

#[derive(Clone, Copy)]
enum Axis {
    X,
    Y,
    Z,
}

/// Build a normalised 1D Gaussian kernel, half-width = ceil(3σ).
fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let half = (3.0 * sigma).ceil() as usize;
    let len = 2 * half + 1;
    let mut k = Vec::with_capacity(len);
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    for i in 0..len {
        let x = i as f32 - half as f32;
        k.push((-x * x * inv_two_sigma2).exp());
    }
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

/// Mirror-pad index: reflects at 0 and `len-1`.
#[inline(always)]
fn mirror_idx(i: isize, len: usize) -> usize {
    let n = len as isize;
    let i = if i < 0 { -i - 1 } else { i };
    let i = if i >= n { 2 * n - i - 1 } else { i };
    i.max(0).min(n - 1) as usize
}

/// Convolve one axis with `kernel` using mirror boundary padding.
fn blur_axis(data: &[f32], nz: usize, ny: usize, nx: usize, axis: Axis, kernel: &[f32]) -> Vec<f32> {
    let half = kernel.len() / 2;
    let mut out = vec![0.0f32; nz * ny * nx];

    match axis {
        Axis::X => {
            for z in 0..nz {
                for y in 0..ny {
                    let row_off = z * ny * nx + y * nx;
                    for x in 0..nx {
                        let mut acc = 0.0f32;
                        for (ki, &kv) in kernel.iter().enumerate() {
                            let xi = mirror_idx(x as isize + ki as isize - half as isize, nx);
                            acc += data[row_off + xi] * kv;
                        }
                        out[row_off + x] = acc;
                    }
                }
            }
        }
        Axis::Y => {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let mut acc = 0.0f32;
                        for (ki, &kv) in kernel.iter().enumerate() {
                            let yi = mirror_idx(y as isize + ki as isize - half as isize, ny);
                            acc += data[z * ny * nx + yi * nx + x] * kv;
                        }
                        out[z * ny * nx + y * nx + x] = acc;
                    }
                }
            }
        }
        Axis::Z => {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let mut acc = 0.0f32;
                        for (ki, &kv) in kernel.iter().enumerate() {
                            let zi = mirror_idx(z as isize + ki as isize - half as isize, nz);
                            acc += data[zi * ny * nx + y * nx + x] * kv;
                        }
                        out[z * ny * nx + y * nx + x] = acc;
                    }
                }
            }
        }
    }
    out
}

// ── structure tensor ──────────────────────────────────────────────────────────

/// Per-voxel structure tensor eigendecomposition.
pub struct StructureTensorField {
    pub shape: [u32; 3],
    /// Per-voxel eigenvalues, sorted descending (λ0 ≥ λ1 ≥ λ2).
    pub eigenvalues: Vec<[f32; 3]>,
    /// Per-voxel eigenvectors corresponding to eigenvalues (columns).
    pub eigenvectors: Vec<[[f32; 3]; 3]>,
}

/// Compute the 3D structure tensor field.
///
/// 1. Smooth `data` with `noise_sigma` to suppress noise before gradient estimation.
/// 2. Compute central-difference gradients Gx, Gy, Gz.
/// 3. Form 6 tensor components: Gx², GxGy, GxGz, Gy², GyGz, Gz².
/// 4. Smooth each component with `feature_sigma` (integration scale).
/// 5. Eigendecompose each 3×3 symmetric tensor.
pub fn structure_tensor(
    data: &[f32],
    shape: [u32; 3],
    noise_sigma: f32,
    feature_sigma: f32,
) -> StructureTensorField {
    let [nz, ny, nx] = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
    let n = nz * ny * nx;

    // Step 1: noise suppression
    let smoothed = if noise_sigma > 0.0 {
        gaussian_blur_3d(data, shape, noise_sigma)
    } else {
        data.to_vec()
    };

    // Step 2: central-difference gradients
    let mut gx = vec![0.0f32; n];
    let mut gy = vec![0.0f32; n];
    let mut gz = vec![0.0f32; n];

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = z * ny * nx + y * nx + x;
                let xp = mirror_idx(x as isize + 1, nx);
                let xm = mirror_idx(x as isize - 1, nx);
                let yp = mirror_idx(y as isize + 1, ny);
                let ym = mirror_idx(y as isize - 1, ny);
                let zp = mirror_idx(z as isize + 1, nz);
                let zm = mirror_idx(z as isize - 1, nz);
                gx[idx] = (smoothed[z * ny * nx + y * nx + xp]
                    - smoothed[z * ny * nx + y * nx + xm])
                    * 0.5;
                gy[idx] = (smoothed[z * ny * nx + yp * nx + x]
                    - smoothed[z * ny * nx + ym * nx + x])
                    * 0.5;
                gz[idx] = (smoothed[zp * ny * nx + y * nx + x]
                    - smoothed[zm * ny * nx + y * nx + x])
                    * 0.5;
            }
        }
    }

    // Step 3: tensor components (outer products)
    let mut txx: Vec<f32> = (0..n).map(|i| gx[i] * gx[i]).collect();
    let mut txy: Vec<f32> = (0..n).map(|i| gx[i] * gy[i]).collect();
    let mut txz: Vec<f32> = (0..n).map(|i| gx[i] * gz[i]).collect();
    let mut tyy: Vec<f32> = (0..n).map(|i| gy[i] * gy[i]).collect();
    let mut tyz: Vec<f32> = (0..n).map(|i| gy[i] * gz[i]).collect();
    let mut tzz: Vec<f32> = (0..n).map(|i| gz[i] * gz[i]).collect();

    // Step 4: integration-scale smoothing
    if feature_sigma > 0.0 {
        txx = gaussian_blur_3d(&txx, shape, feature_sigma);
        txy = gaussian_blur_3d(&txy, shape, feature_sigma);
        txz = gaussian_blur_3d(&txz, shape, feature_sigma);
        tyy = gaussian_blur_3d(&tyy, shape, feature_sigma);
        tyz = gaussian_blur_3d(&tyz, shape, feature_sigma);
        tzz = gaussian_blur_3d(&tzz, shape, feature_sigma);
    }

    // Step 5: eigendecompose each voxel
    let mut eigenvalues = vec![[0.0f32; 3]; n];
    let mut eigenvectors = vec![[[0.0f32; 3]; 3]; n];

    for i in 0..n {
        let m = [
            [txx[i], txy[i], txz[i]],
            [txy[i], tyy[i], tyz[i]],
            [txz[i], tyz[i], tzz[i]],
        ];
        let (vals, vecs) = eigen_symmetric_3x3(m);
        eigenvalues[i] = vals;
        eigenvectors[i] = vecs;
    }

    StructureTensorField { shape, eigenvalues, eigenvectors }
}

// ── Frangi sheetness filter ───────────────────────────────────────────────────

/// Frangi sheetness filter — detects sheet-like structures (e.g. papyrus layers).
///
/// For sheets: λ0 ≈ λ1 >> λ2 (two large eigenvalues, one small).
/// Eigenvalues are sorted descending, so λ0 ≥ λ1 ≥ λ2.
///
/// - `alpha`: controls sensitivity to sheet vs. tube (default 0.5).
/// - `beta`: controls blob suppression (default 0.5).
/// - `gamma`: noise threshold; if 0.0 it is set to half the Frobenius norm range.
///
/// Returns sheetness score per voxel in [0, 1].
pub fn frangi_sheetness(
    st: &StructureTensorField,
    alpha: f32,
    beta: f32,
    gamma: f32,
) -> Vec<f32> {
    let n = st.eigenvalues.len();
    if n == 0 {
        return Vec::new();
    }

    // Compute Frobenius norms (S² = sum of squared eigenvalues for symmetric matrix)
    let frobenius_sq: Vec<f32> = st
        .eigenvalues
        .iter()
        .map(|&[l0, l1, l2]| l0 * l0 + l1 * l1 + l2 * l2)
        .collect();

    // Auto gamma: half the max Frobenius norm
    let effective_gamma = if gamma > 0.0 {
        gamma
    } else {
        let max_s = frobenius_sq.iter().cloned().fold(0.0f32, f32::max).sqrt();
        if max_s > 0.0 { max_s * 0.5 } else { 1.0 }
    };

    let inv_2a2 = 1.0 / (2.0 * alpha * alpha);
    let inv_2b2 = 1.0 / (2.0 * beta * beta);
    let inv_2g2 = 1.0 / (2.0 * effective_gamma * effective_gamma);

    let mut out = Vec::with_capacity(n);
    for (i, &[l0, l1, l2]) in st.eigenvalues.iter().enumerate() {
        // For sheets we want large l0, l1 and small l2.
        // Only score voxels where the two large eigenvalues dominate.
        // Use absolute values — structure tensor eigenvalues are non-negative
        // (it's a sum of outer products) but numerical noise can produce tiny negatives.
        let a0 = l0.abs();
        let a1 = l1.abs();
        let a2 = l2.abs();

        // Suppress if the smallest eigenvalue dominates (not a sheet)
        if a2 >= a1 || a2 >= a0 {
            out.push(0.0f32);
            continue;
        }

        // R_sheet: ratio of planar eigenvalues — near 1 for sheets, large for tubes
        // We want R_sheet ≈ 0 for a perfect sheet (λ1 ≈ λ2 >> λ3 in old notation).
        // With our descending sort (l0 ≥ l1 ≥ l2): sheet means l0 ≈ l1 >> l2.
        // R_sheet = |l1| / |l0| — near 1 for sheet, near 0 for tube.
        // We suppress tubes (low R_sheet) via the alpha term.
        let r_sheet = if a0 > 0.0 { a1 / a0 } else { 0.0 };

        // R_blob: normalised determinant — measures isotropy
        let det = a0 * a1 * a2;
        let s = frobenius_sq[i].sqrt();
        let r_blob = if s > 0.0 { det.cbrt() / s } else { 0.0 };

        // Frangi response
        let sheet_term = (-(1.0 - r_sheet) * (1.0 - r_sheet) * inv_2a2).exp();
        let blob_term = 1.0 - (-r_blob * r_blob * inv_2b2).exp();
        let noise_term = 1.0 - (-frobenius_sq[i] * inv_2g2).exp();

        out.push(sheet_term * blob_term * noise_term);
    }
    out
}

// ── 3×3 symmetric eigendecomposition ─────────────────────────────────────────

/// Analytical eigendecomposition of a 3×3 real symmetric matrix.
///
/// Uses the Cardano / trigonometric method for eigenvalues and the
/// adjugate-product method for eigenvectors — all computed in f64 for stability.
/// Returns `(eigenvalues, eigenvectors)` with eigenvalues sorted descending.
/// Each eigenvector is a unit vector corresponding to its eigenvalue.
#[inline(always)]
pub fn eigen_symmetric_3x3(m: [[f32; 3]; 3]) -> ([f32; 3], [[f32; 3]; 3]) {
    // Upcast to f64 once.
    let md = [[m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
              [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
              [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64]];
    let (vals_f64, vecs_f64) = eigen_symmetric_3x3_f64(md);
    let vals = [vals_f64[0] as f32, vals_f64[1] as f32, vals_f64[2] as f32];
    let vecs = [
        [vecs_f64[0][0] as f32, vecs_f64[0][1] as f32, vecs_f64[0][2] as f32],
        [vecs_f64[1][0] as f32, vecs_f64[1][1] as f32, vecs_f64[1][2] as f32],
        [vecs_f64[2][0] as f32, vecs_f64[2][1] as f32, vecs_f64[2][2] as f32],
    ];
    (vals, vecs)
}

/// Full eigendecomposition in f64. Returns (eigenvalues descending, eigenvectors).
fn eigen_symmetric_3x3_f64(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let vals = eigenvalues_3x3_f64(m);
    let vecs = eigenvectors_3x3_f64(m, vals);
    (vals, vecs)
}

/// Compute eigenvalues of a 3×3 real symmetric matrix using the trigonometric
/// (Cardano) method. Returns values sorted descending.
///
/// Reference: Smith (1961), "Eigenvalues of a symmetric 3×3 matrix."
fn eigenvalues_3x3_f64(m: [[f64; 3]; 3]) -> [f64; 3] {
    let a = m[0][0]; let b = m[1][1]; let c = m[2][2];
    let d = m[0][1]; let e = m[0][2]; let f = m[1][2];

    // Characteristic polynomial: λ³ - p·λ² + q·λ - r = 0
    let p = a + b + c;
    let q = a * b + a * c + b * c - d * d - e * e - f * f;
    let r = a * b * c + 2.0 * d * e * f - a * f * f - b * e * e - c * d * d;

    let p3 = p / 3.0;
    // Depressed cubic: t³ + mm·t + nn = 0, λ = t + p3
    // where mm = q - p²/3, nn = -2p³/27 + pq/3 - r
    let mm = q - p * p / 3.0;
    let nn = -2.0 * p * p * p / 27.0 + p * q / 3.0 - r;

    // Discriminant of the depressed cubic (negative → three real roots).
    // Use a relative tolerance to handle near-zero discriminants caused by
    // catastrophic cancellation (e.g. diag(0,0,100) gives (mm/3)³+(nn/2)² ≈ +ε
    // even though it should be exactly 0).
    let disc = (mm / 3.0).powi(3) + (nn / 2.0).powi(2);
    let disc_scale = (mm / 3.0).powi(3).abs().max((nn / 2.0).powi(2).abs());
    let disc_is_negative = disc <= disc_scale * 1e-10;

    let (l0, l1, l2) = if disc_is_negative {
        // Three real roots — trigonometric (Vieta) form.
        // t_k = 2√(-mm/3) · cos(φ/3 - 2πk/3)
        // φ = arccos(-(nn/2) / (-mm/3)^(3/2))
        let phi = if mm < 0.0 {
            let inner = -(nn / 2.0) / (-mm / 3.0).powf(1.5);
            inner.clamp(-1.0, 1.0).acos()
        } else {
            0.0
        };
        let two_sqrt = 2.0 * (-mm / 3.0).max(0.0).sqrt();
        let t0 = two_sqrt * (phi / 3.0).cos() + p3;
        let t1 = two_sqrt * ((phi + 2.0 * std::f64::consts::PI) / 3.0).cos() + p3;
        let t2 = two_sqrt * ((phi + 4.0 * std::f64::consts::PI) / 3.0).cos() + p3;
        (t0, t1, t2)
    } else {
        // One real root (degenerate / near-complex pair case).
        let sqrt_disc = disc.sqrt();
        let u = cbrt_signed(-nn / 2.0 + sqrt_disc);
        let v = cbrt_signed(-nn / 2.0 - sqrt_disc);
        let t0 = u + v + p3;
        (t0, t0, t0)
    };

    let mut vals = [l0, l1, l2];
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    vals
}

/// Signed cube root.
#[inline(always)]
fn cbrt_signed(x: f64) -> f64 {
    if x >= 0.0 { x.cbrt() } else { -(-x).cbrt() }
}

/// Compute eigenvectors for sorted eigenvalues of a 3×3 real symmetric matrix,
/// all in f64. Uses the adjugate-product method (Smith / Kopp 2008):
/// eigenvector for λ₀ = nonzero column of `(A-λ₁I)(A-λ₂I)`.
fn eigenvectors_3x3_f64(m: [[f64; 3]; 3], vals: [f64; 3]) -> [[f64; 3]; 3] {
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    let sub_proj = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        let d = dot3(a, b);
        [a[0] - d*b[0], a[1] - d*b[1], a[2] - d*b[2]]
    };

    let v0 = eigenvector_via_product_f64(m, vals[1], vals[2]);
    let v1_raw = eigenvector_via_product_f64(m, vals[0], vals[2]);

    // Gram-Schmidt: orthogonalize v1 against v0.
    let v1_orth = sub_proj(v1_raw, v0);
    let mut v1 = normalise_f64(v1_orth);

    // If v1 is parallel to v0 (degenerate: repeated eigenvalue), find an
    // independent vector by picking the axis least aligned with v0.
    if dot3(v1, v1) < 0.5 {
        let axes: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let seed = axes.iter()
            .min_by(|&&a, &&b| {
                dot3(a, v0).abs().partial_cmp(&dot3(b, v0).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        v1 = normalise_f64(sub_proj(*seed, v0));
    }

    // Third eigenvector via cross product — guaranteed orthogonal.
    let v2 = normalise_f64(cross_f64(v0, v1));
    [v0, v1, v2]
}

/// Compute eigenvector as the best column of `(A - mu1*I)(A - mu2*I)`.
fn eigenvector_via_product_f64(m: [[f64; 3]; 3], mu1: f64, mu2: f64) -> [f64; 3] {
    // Build the two shifted matrices.
    let mut c1 = m;
    let mut c2 = m;
    for i in 0..3 {
        c1[i][i] -= mu1;
        c2[i][i] -= mu2;
    }

    // Product B = c1 * c2.
    let mut b = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                b[i][j] += c1[i][k] * c2[k][j];
            }
        }
    }

    // Pick the longest column.
    let col_len_sq =
        |j: usize| b[0][j] * b[0][j] + b[1][j] * b[1][j] + b[2][j] * b[2][j];
    let best = (0..3)
        .max_by(|&a, &b| col_len_sq(a).partial_cmp(&col_len_sq(b)).unwrap())
        .unwrap();

    if col_len_sq(best) < 1e-30 {
        // Fully degenerate — fall back to cross-product on shifted rows.
        // With repeated eigenvalues any unit vector in the eigenspace is valid.
        return eigenvector_cross_product_f64(m, mu1);
    }

    normalise_f64([b[0][best], b[1][best], b[2][best]])
}

/// Fallback eigenvector via cross products of rows of `(A - lambda*I)`.
fn eigenvector_cross_product_f64(m: [[f64; 3]; 3], lambda: f64) -> [f64; 3] {
    let r0 = [m[0][0] - lambda, m[0][1], m[0][2]];
    let r1 = [m[1][0], m[1][1] - lambda, m[1][2]];
    let r2 = [m[2][0], m[2][1], m[2][2] - lambda];
    let c01 = cross_f64(r0, r1);
    let c02 = cross_f64(r0, r2);
    let c12 = cross_f64(r1, r2);
    let len_sq = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let best = [c01, c02, c12]
        .into_iter()
        .max_by(|a, b| len_sq(*a).partial_cmp(&len_sq(*b)).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();
    normalise_f64(best)
}

#[inline(always)]
fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn normalise_f64(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-300 { [1.0, 0.0, 0.0] } else { [v[0] / len, v[1] / len, v[2] / len] }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    fn vec3_approx_eq(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        approx_eq(a[0], b[0], eps) && approx_eq(a[1], b[1], eps) && approx_eq(a[2], b[2], eps)
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    // ── Gaussian blur ─────────────────────────────────────────────────────────

    #[test]
    fn gaussian_blur_constant_unchanged() {
        let data = vec![5.0f32; 4 * 4 * 4];
        let out = gaussian_blur_3d(&data, [4, 4, 4], 1.0);
        for &v in &out {
            assert!(approx_eq(v, 5.0, 1e-3), "expected 5.0 got {v}");
        }
    }

    #[test]
    fn gaussian_blur_preserves_sum() {
        // For mirror padding + normalised kernel, sum should be preserved.
        let mut data = vec![0.0f32; 8 * 8 * 8];
        // put a spike in the middle
        data[4 * 8 * 8 + 4 * 8 + 4] = 1.0;
        let out = gaussian_blur_3d(&data, [8, 8, 8], 1.0);
        let sum_in: f32 = data.iter().sum();
        let sum_out: f32 = out.iter().sum();
        assert!(approx_eq(sum_in, sum_out, 1e-3), "sum_in={sum_in} sum_out={sum_out}");
    }

    #[test]
    fn gaussian_blur_zero_sigma_is_identity() {
        let data: Vec<f32> = (0..27).map(|i| i as f32).collect();
        let out = gaussian_blur_3d(&data, [3, 3, 3], 0.0);
        assert_eq!(out, data);
    }

    #[test]
    fn gaussian_blur_smooths_step_edge() {
        // Step function in x: left half 0, right half 1.
        let nx = 16usize;
        let data: Vec<f32> = (0..nx).map(|x| if x < nx / 2 { 0.0 } else { 1.0 }).collect();
        let out = gaussian_blur_3d(&data, [1, 1, nx as u32], 1.5);
        // Edge region should be between 0 and 1, not sharp.
        let edge = out[nx / 2 - 1];
        assert!(edge > 0.0 && edge < 1.0, "edge should be blurred: {edge}");
    }

    #[test]
    fn gaussian_blur_output_length_matches_input() {
        let data = vec![1.0f32; 3 * 5 * 7];
        let out = gaussian_blur_3d(&data, [3, 5, 7], 0.5);
        assert_eq!(out.len(), data.len());
    }

    #[test]
    fn gaussian_kernel_normalised() {
        let k = gaussian_kernel_1d(1.5);
        let sum: f32 = k.iter().sum();
        assert!(approx_eq(sum, 1.0, 1e-5));
    }

    #[test]
    fn mirror_idx_clamps_left() {
        assert_eq!(mirror_idx(-1, 5), 0); // reflect: -1 → 0
        assert_eq!(mirror_idx(-2, 5), 1); // reflect: -2 → 1
    }

    #[test]
    fn mirror_idx_clamps_right() {
        assert_eq!(mirror_idx(5, 5), 4); // reflect: 5 → 4
        assert_eq!(mirror_idx(6, 5), 3); // reflect: 6 → 3
    }

    #[test]
    fn mirror_idx_interior_unchanged() {
        for i in 0..5isize {
            assert_eq!(mirror_idx(i, 5), i as usize);
        }
    }

    // ── eigen_symmetric_3x3 ───────────────────────────────────────────────────

    #[test]
    fn eigen_identity_gives_ones() {
        let m = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (vals, _vecs) = eigen_symmetric_3x3(m);
        for &v in &vals {
            assert!(approx_eq(v, 1.0, EPS), "expected 1.0 got {v}");
        }
    }

    #[test]
    fn eigen_diagonal_known() {
        let m = [[3.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let (vals, _) = eigen_symmetric_3x3(m);
        // sorted descending: 3, 2, 1
        assert!(approx_eq(vals[0], 3.0, EPS));
        assert!(approx_eq(vals[1], 2.0, EPS));
        assert!(approx_eq(vals[2], 1.0, EPS));
    }

    #[test]
    fn eigen_diagonal_eigenvectors_are_axes() {
        let m = [[3.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let (vals, vecs) = eigen_symmetric_3x3(m);
        // eigenvector for λ=3 should be ±x-axis
        let idx = vals.iter().position(|&v| approx_eq(v, 3.0, EPS)).unwrap();
        let v = vecs[idx];
        assert!(approx_eq(v[0].abs(), 1.0, EPS), "x-axis eigenvec: {v:?}");
    }

    #[test]
    fn eigen_eigenvectors_are_unit() {
        let m = [[4.0f32, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let (_vals, vecs) = eigen_symmetric_3x3(m);
        for v in &vecs {
            let len = dot(*v, *v).sqrt();
            assert!(approx_eq(len, 1.0, EPS), "eigenvec not unit: {len}");
        }
    }

    #[test]
    fn eigen_eigenvectors_are_orthogonal() {
        let m = [[4.0f32, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let (_vals, vecs) = eigen_symmetric_3x3(m);
        assert!(approx_eq(dot(vecs[0], vecs[1]).abs(), 0.0, 5e-4));
        assert!(approx_eq(dot(vecs[0], vecs[2]).abs(), 0.0, 5e-4));
        assert!(approx_eq(dot(vecs[1], vecs[2]).abs(), 0.0, 5e-4));
    }

    #[test]
    fn eigen_verify_av_equals_lambda_v() {
        let m = [[4.0f32, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
        let (vals, vecs) = eigen_symmetric_3x3(m);
        for (i, (&lambda, v)) in vals.iter().zip(vecs.iter()).enumerate() {
            // Compute Av
            let av = [
                m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
            ];
            let lambda_v = [lambda * v[0], lambda * v[1], lambda * v[2]];
            assert!(
                vec3_approx_eq(av, lambda_v, 1e-3),
                "Av ≠ λv for i={i}: Av={av:?}, λv={lambda_v:?}"
            );
        }
    }

    #[test]
    fn eigen_zero_matrix() {
        let m = [[0.0f32; 3]; 3];
        let (vals, vecs) = eigen_symmetric_3x3(m);
        for &v in &vals {
            assert!(approx_eq(v, 0.0, EPS));
        }
        // eigenvectors should still be unit
        for v in &vecs {
            let len = dot(*v, *v).sqrt();
            assert!(approx_eq(len, 1.0, EPS));
        }
    }

    #[test]
    fn eigen_repeated_eigenvalue() {
        // 2*I — all eigenvalues = 2, eigenvectors can be any orthonormal basis
        let m = [[2.0f32, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        let (vals, vecs) = eigen_symmetric_3x3(m);
        for &v in &vals {
            assert!(approx_eq(v, 2.0, EPS));
        }
        for v in &vecs {
            assert!(approx_eq(dot(*v, *v).sqrt(), 1.0, EPS));
        }
    }

    // ── structure_tensor ──────────────────────────────────────────────────────

    #[test]
    fn structure_tensor_uniform_has_zero_eigenvalues() {
        // All-constant volume → zero gradient → zero tensor eigenvalues.
        let data = vec![3.0f32; 5 * 5 * 5];
        let st = structure_tensor(&data, [5, 5, 5], 0.5, 1.0);
        for &[l0, l1, l2] in &st.eigenvalues {
            assert!(l0.abs() < 1e-5, "l0={l0}");
            assert!(l1.abs() < 1e-5, "l1={l1}");
            assert!(l2.abs() < 1e-5, "l2={l2}");
        }
    }

    #[test]
    fn structure_tensor_z_gradient_dominant_eigenvalue_on_z_axis() {
        // Data = z * 10, so gradient is purely in z.
        let nz = 8usize;
        let ny = 8usize;
        let nx = 8usize;
        let data: Vec<f32> = (0..nz * ny * nx)
            .map(|i| {
                let z = (i / (ny * nx)) as f32;
                z * 10.0
            })
            .collect();
        let st = structure_tensor(&data, [nz as u32, ny as u32, nx as u32], 1.0, 1.0);

        // Interior voxel — avoid boundary effects
        let idx = 4 * ny * nx + 4 * nx + 4;
        let [l0, l1, l2] = st.eigenvalues[idx];
        // Largest eigenvalue should dominate (l1,l2 may not be exactly 0 due to discretization)
        assert!(l0 > l1.abs() * 2.0 + 1e-6, "l0={l0} l1={l1}: expected l0 >> l1");
        assert!(l0 > l2.abs() * 2.0 + 1e-6, "l0={l0} l2={l2}: expected l0 >> l2");

        // Corresponding eigenvector should align with z-axis [0,0,1]
        let ev = st.eigenvectors[idx][0];
        // The z component should be largest in magnitude
        assert!(
            ev[2].abs() > ev[0].abs().max(ev[1].abs()),
            "expected z-axis eigenvec, got {ev:?}"
        );
    }

    #[test]
    fn structure_tensor_output_shape_matches() {
        let data = vec![1.0f32; 4 * 5 * 6];
        let st = structure_tensor(&data, [4, 5, 6], 0.5, 1.0);
        assert_eq!(st.eigenvalues.len(), 4 * 5 * 6);
        assert_eq!(st.eigenvectors.len(), 4 * 5 * 6);
    }

    // ── frangi_sheetness ──────────────────────────────────────────────────────

    #[test]
    fn frangi_uniform_volume_gives_zero() {
        let data = vec![1.0f32; 6 * 6 * 6];
        let st = structure_tensor(&data, [6, 6, 6], 0.5, 1.0);
        let scores = frangi_sheetness(&st, 0.5, 0.5, 0.0);
        for &s in &scores {
            assert!(s >= 0.0 && s <= 1.0, "score out of range: {s}");
            assert!(s < 0.01, "expected near-zero score for uniform data: {s}");
        }
    }

    #[test]
    fn frangi_flat_layer_runs_without_panic() {
        // Verify Frangi pipeline runs end-to-end and produces valid output.
        let nz = 12usize;
        let ny = 12usize;
        let nx = 12usize;
        let data: Vec<f32> = (0..nz * ny * nx)
            .map(|i| {
                let z = i / (ny * nx);
                if z >= 4 && z < 8 { 1.0 } else { 0.0 }
            })
            .collect();
        let st = structure_tensor(&data, [nz as u32, ny as u32, nx as u32], 0.5, 1.5);
        let scores = frangi_sheetness(&st, 0.5, 0.5, 0.5);

        assert_eq!(scores.len(), nz * ny * nx);
        // All scores should be in [0, 1] and finite.
        for &s in &scores {
            assert!(s.is_finite(), "score must be finite, got {s}");
            assert!(s >= 0.0 && s <= 1.0, "score must be in [0,1], got {s}");
        }
    }

    #[test]
    fn frangi_scores_in_range() {
        let mut data = vec![0.0f32; 8 * 8 * 8];
        for i in 0..8 {
            for j in 0..8 {
                data[i * 64 + j * 8 + 4] = 1.0;
            }
        }
        let st = structure_tensor(&data, [8, 8, 8], 0.5, 1.0);
        let scores = frangi_sheetness(&st, 0.5, 0.5, 0.0);
        for &s in &scores {
            assert!(s >= 0.0 && s <= 1.0, "score {s} out of [0,1]");
        }
    }

    #[test]
    fn frangi_empty_input() {
        let st = StructureTensorField {
            shape: [0, 0, 0],
            eigenvalues: vec![],
            eigenvectors: vec![],
        };
        let scores = frangi_sheetness(&st, 0.5, 0.5, 0.0);
        assert!(scores.is_empty());
    }
}
