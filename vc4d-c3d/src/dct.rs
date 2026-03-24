/// 3D DCT and IDCT over a 32³ block, using f64 precomputed matrices.
///
/// The DCT matrix is:
///   M[k][n] = alpha(k) * cos(π*(2n+1)*k / (2N))
/// where alpha(0) = sqrt(1/N), alpha(k>0) = sqrt(2/N).
///
/// For N=32, this is a 32×32 matrix. A 3-axis DCT is applied by:
///   1. transform all rows along X
///   2. transpose XY, transform, transpose back
///   3. transpose XZ, transform, transpose back

pub const N: usize = 32;
pub const N3: usize = N * N * N; // 32768

/// Lazily-built DCT/IDCT matrix pair and frequency tables.
/// We build once via `OnceLock` and reuse for all calls.
use std::sync::OnceLock;

struct Tables {
    dct:  Box<[[f64; N]; N]>,
    idct: Box<[[f64; N]; N]>,
    /// freq_scale_table[idx] = 0.5 if idx==0 else 1.0 + 3.0 * (sqrt(sd)/53.7)^1.5
    freq_scale: Box<[f64; N3]>,
    /// zigzag_order: indices sorted by x²+y²+z² ascending
    zigzag: Box<[u16; N3]>,
    /// quality_step[q] = 50.0 * 0.01^((clamp(q,1,100)-1)/99)
    quality_step: Box<[f64; 102]>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        // --- DCT / IDCT matrices ---
        let mut dct  = Box::new([[0.0f64; N]; N]);
        let mut idct = Box::new([[0.0f64; N]; N]);
        for k in 0..N {
            let alpha = if k == 0 {
                (1.0f64 / N as f64).sqrt()
            } else {
                (2.0f64 / N as f64).sqrt()
            };
            for n in 0..N {
                let val = alpha * (std::f64::consts::PI * (2 * n + 1) as f64 * k as f64
                    / (2.0 * N as f64)).cos();
                dct[k][n]  = val;
                idct[n][k] = val; // IDCT = transpose of DCT (orthogonal)
            }
        }

        // --- zigzag order ---
        let mut entries: Vec<(u16, u32)> = (0..N3 as u32)
            .map(|i| {
                let z = (i / (N * N) as u32) as u32;
                let y = ((i / N as u32) % N as u32) as u32;
                let x = (i % N as u32) as u32;
                (i as u16, x * x + y * y + z * z)
            })
            .collect();
        entries.sort_by_key(|&(_, d)| d);
        let mut zigzag = Box::new([0u16; N3]);
        for (zi, (idx, _)) in entries.iter().enumerate() {
            zigzag[zi] = *idx;
        }

        // --- frequency scale table ---
        // max squared distance = 3*(N-1)^2 = 3*31^2 = 2883
        const MAX_SD: usize = 3 * (N - 1) * (N - 1);
        let mut pow_lut = [0.0f64; MAX_SD + 1];
        for sd in 0..=MAX_SD {
            let fd = (sd as f64).sqrt();
            pow_lut[sd] = (fd / 53.7).powf(1.5);
        }
        let mut freq_scale = Box::new([0.0f64; N3]);
        for z in 0..N {
            for y in 0..N {
                for x in 0..N {
                    let idx = z * N * N + y * N + x;
                    let sd = x * x + y * y + z * z;
                    freq_scale[idx] = if sd == 0 {
                        0.5
                    } else {
                        1.0 + 3.0 * pow_lut[sd]
                    };
                }
            }
        }

        // --- quality step table ---
        let mut quality_step = Box::new([0.0f64; 102]);
        for q in 0..=101usize {
            let cq = q.clamp(1, 100) as f64;
            quality_step[q] = 50.0 * 0.01f64.powf((cq - 1.0) / 99.0);
        }

        Tables { dct, idct, freq_scale, zigzag, quality_step }
    })
}

/// Public accessor for zigzag order (used by quantize / entropy modules).
pub fn zigzag_order() -> &'static [u16; N3] {
    &tables().zigzag
}

/// Public accessor for frequency scale table.
pub fn freq_scale_table() -> &'static [f64; N3] {
    &tables().freq_scale
}

/// Quality parameter → base quantization step.
pub fn quality_to_step(quality: i32) -> f64 {
    let q = quality.clamp(1, 101) as usize;
    tables().quality_step[q]
}

// ---------------------------------------------------------------------------
// Transpose helpers (scalar — compiler can auto-vectorize the inner loops)
// ---------------------------------------------------------------------------

/// Transpose X and Y axes within each Z-plane: dst[z][x][y] = src[z][y][x].
#[inline(always)]
pub(crate) fn transpose_xy(src: &[f64; N3], dst: &mut [f64; N3]) {
    for z in 0..N {
        let base = z * N * N;
        for y in 0..N {
            for x in 0..N {
                dst[base + x * N + y] = src[base + y * N + x];
            }
        }
    }
}

/// Transpose X and Z axes: dst[x][y][z] = src[z][y][x].
#[inline(always)]
pub(crate) fn transpose_xz(src: &[f64; N3], dst: &mut [f64; N3]) {
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                dst[x * N * N + y * N + z] = src[z * N * N + y * N + x];
            }
        }
    }
}

/// Dot product of `mat[k]` against a contiguous input row `line[0..N]`.
///
/// This is the inner loop of the DCT matrix multiply. Marked `#[inline(always)]`
/// so the compiler can vectorize; swap for AVX2/NEON intrinsics in a later phase.
#[inline(always)]
fn dot_row(m: &[f64; N], line: &[f64; N]) -> f64 {
    let mut s = 0.0f64;
    for n in 0..N {
        s += m[n] * line[n];
    }
    s
}

/// Apply `mat` to every contiguous row of length N in `rows[0 .. nrows*N]`.
#[inline(always)]
pub(crate) fn transform_rows(rows: &mut [f64], mat: &[[f64; N]; N], nrows: usize) {
    let mut line = [0.0f64; N];
    for r in 0..nrows {
        let rp = &mut rows[r * N..(r + 1) * N];
        line.copy_from_slice(rp);
        for k in 0..N {
            rp[k] = dot_row(&mat[k], &line);
        }
    }
}

// ---------------------------------------------------------------------------
// Public 3D DCT / IDCT
// ---------------------------------------------------------------------------

/// Forward 3D DCT in-place. Allocates a temporary transpose buffer internally.
/// For hot-path use, prefer `dct3d_forward_ws` which reuses a caller buffer.
pub fn dct3d_forward(vol: &mut [f64; N3]) {
    let mut tmp = [0.0f64; N3];
    dct3d_forward_ws(vol, &mut tmp);
}

/// Forward 3D DCT in-place, reusing `tmp` as the transpose scratch buffer.
/// `tmp` need not be initialized; its contents are overwritten.
#[inline(always)]
pub fn dct3d_forward_ws(vol: &mut [f64; N3], tmp: &mut [f64; N3]) {
    let t = tables();

    // X axis: transform all N*N rows of length N
    transform_rows(vol.as_mut_slice(), &t.dct, N * N);

    // Y axis: transpose XY, transform, transpose back
    transpose_xy(vol, tmp);
    transform_rows(tmp.as_mut_slice(), &t.dct, N * N);
    transpose_xy(tmp, vol);

    // Z axis: transpose XZ, transform, transpose back
    transpose_xz(vol, tmp);
    transform_rows(tmp.as_mut_slice(), &t.dct, N * N);
    transpose_xz(tmp, vol);
}

/// Inverse 3D DCT in-place. Allocates a temporary transpose buffer internally.
pub fn dct3d_inverse(vol: &mut [f64; N3]) {
    let mut tmp = [0.0f64; N3];
    dct3d_inverse_ws(vol, &mut tmp);
}

/// Inverse 3D DCT in-place, reusing `tmp` as the transpose scratch buffer.
#[inline(always)]
pub fn dct3d_inverse_ws(vol: &mut [f64; N3], tmp: &mut [f64; N3]) {
    let t = tables();

    // Z axis first (reverse of forward)
    transpose_xz(vol, tmp);
    transform_rows(tmp.as_mut_slice(), &t.idct, N * N);
    transpose_xz(tmp, vol);

    // Y axis
    transpose_xy(vol, tmp);
    transform_rows(tmp.as_mut_slice(), &t.idct, N * N);
    transpose_xy(tmp, vol);

    // X axis
    transform_rows(vol.as_mut_slice(), &t.idct, N * N);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DCT then IDCT should be identity (within floating-point error).
    #[test]
    fn dct_orthogonality() {
        // Use a simple ramp signal
        let mut vol = [0.0f64; N3];
        for i in 0..N3 {
            vol[i] = (i % 256) as f64;
        }
        let original = vol;

        dct3d_forward(&mut vol);
        dct3d_inverse(&mut vol);

        let max_err = original.iter().zip(vol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        // f64 accumulation over 32^3 — allow generous epsilon
        assert!(max_err < 1e-7, "max error = {max_err}");
    }

    #[test]
    fn dct_dc_component() {
        // A constant block: all DCT coefficients except DC should be ~0
        let val = 100.0f64;
        let mut vol = [val; N3];
        dct3d_forward(&mut vol);
        // DC coefficient (index 0) should be non-zero
        assert!(vol[0].abs() > 1.0);
        // All others should be near zero
        let max_ac = vol[1..].iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        assert!(max_ac < 1e-9, "max AC coefficient = {max_ac}");
    }

    use proptest::prelude::*;

    proptest! {
        /// DCT forward then inverse is identity (within f64 precision) for any input.
        ///
        /// Generates a small set of seed values and tiles them to fill the 32³ block,
        /// keeping per-test time well under 1s while covering varied inputs.
        #[test]
        fn prop_dct_inverse_is_identity(
            seed in proptest::collection::vec(-128.0f64..128.0, 16),
        ) {
            let mut vol = [0.0f64; N3];
            for (i, v) in vol.iter_mut().enumerate() {
                *v = seed[i % seed.len()];
            }
            let original = vol;
            dct3d_forward(&mut vol);
            dct3d_inverse(&mut vol);
            let max_err = original.iter().zip(vol.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            prop_assert!(max_err < 1e-6,
                "max reconstruction error = {max_err}");
        }
    }
}
