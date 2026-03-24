/// Frequency-dependent dead-zone quantization, ported from C compress3d.
///
/// The C version uses f32 internally. We use f64 throughout for
/// precision preservation as required by the task spec.

use crate::dct::{freq_scale_table, zigzag_order, N3};

// Number of leading coefficients (in zigzag order) to delta-predict.
pub const COEFF_PRED_BAND: usize = 64;

/// Per-frequency dead-zone parameters derived from the quantization step.
pub struct QuantTables {
    /// qtable[i] = base_step * freq_scale[i]
    pub qtable: Box<[f64; N3]>,
    /// dz_table[i] = 0.3 + 0.5 * freq_dist[i]
    pub dz_table: Box<[f64; N3]>,
    /// bias_table[i] = 1.0 - dz_table[i]
    pub bias_table: Box<[f64; N3]>,
}

impl QuantTables {
    pub fn new(base_step: f64) -> Self {
        let fs = freq_scale_table();
        let mut qtable   = Box::new([0.0f64; N3]);
        let mut dz_table = Box::new([0.0f64; N3]);
        let mut bias_table = Box::new([0.0f64; N3]);

        // freq_dist[i] = sqrt(x²+y²+z²) / 53.7  (same formula as C)
        for z in 0..32usize {
            for y in 0..32usize {
                for x in 0..32usize {
                    let idx = z * 32 * 32 + y * 32 + x;
                    let fd = ((x * x + y * y + z * z) as f64).sqrt() / 53.7;
                    qtable[idx]    = base_step * fs[idx];
                    dz_table[idx]  = 0.3 + 0.5 * fd;
                    bias_table[idx] = 1.0 - dz_table[idx];
                }
            }
        }

        Self { qtable, dz_table, bias_table }
    }

    /// Dequantize-only variant (no dz/bias needed).
    pub fn dequant_only(base_step: f64) -> Box<[f64; N3]> {
        let fs = freq_scale_table();
        let mut q = Box::new([0.0f64; N3]);
        for i in 0..N3 {
            q[i] = base_step * fs[i];
        }
        q
    }
}

/// Dead-zone quantize: values within ±dz*qtable are zeroed.
/// Remaining values are rounded toward zero with `bias` offset.
pub fn quantize_volume(coeffs: &[f64; N3], tables: &QuantTables) -> Box<[i32; N3]> {
    let mut quant = Box::new([0i32; N3]);
    for i in 0..N3 {
        let q = tables.qtable[i];
        let v = coeffs[i] / q;
        let dz = tables.dz_table[i];
        let bias = tables.bias_table[i];
        if v > dz {
            quant[i] = (v + bias) as i32;
        } else if v < -dz {
            quant[i] = (v - bias) as i32;
        }
        // else quant[i] = 0 (already initialized)
    }
    quant
}

/// Multiply each quantized coefficient by the step size to reconstruct DCT coefficients.
pub fn dequantize_volume(quant: &[i32; N3], qtable: &[f64; N3]) -> Box<[f64; N3]> {
    let mut coeffs = Box::new([0.0f64; N3]);
    for i in 0..N3 {
        coeffs[i] = quant[i] as f64 * qtable[i];
    }
    coeffs
}

// ---------------------------------------------------------------------------
// Rate-distortion optimization
// ---------------------------------------------------------------------------

fn vlq_byte_cost(val: i32) -> f64 {
    if val == 0 { return 0.0; }
    let v64 = val as i64;
    let mut folded: u32 = if v64 > 0 { (2 * v64) as u32 } else { (-2 * v64 - 1) as u32 };
    if folded <= 127 { return 1.0; }
    let mut bytes = 1.0f64;
    folded >>= 7;
    while folded >= 128 { bytes += 1.0; folded >>= 7; }
    bytes + 1.0
}

/// Trellis RD pass: consider zeroing or alternative-rounding each coefficient
/// to minimize D + lambda*R in reverse-zigzag order.
pub fn rd_optimize(coeffs: &[f64; N3], quant: &mut [i32; N3], qtable: &[f64; N3], lambda: f64) {
    let zz = zigzag_order();

    // Find last non-zero coefficient in zigzag order
    let mut last_nz: i32 = -1;
    for zi in (0..N3).rev() {
        if quant[zz[zi] as usize] != 0 {
            last_nz = zi as i32;
            break;
        }
    }
    if last_nz < 0 { return; }

    for zi in (0..=last_nz as usize).rev() {
        let i = zz[zi] as usize;
        let q = quant[i];
        let orig = coeffs[i];
        let qstep = qtable[i];

        // freq_dist[i] = sqrt(x²+y²+z²) / 53.7
        let z = i / (32 * 32);
        let y = (i / 32) % 32;
        let x = i % 32;
        let fd = ((x * x + y * y + z * z) as f64).sqrt() / 53.7;
        let freq_lambda = lambda * (1.0 + 0.5 * fd);

        let next_is_zero = zi >= last_nz as usize
            || quant[zz[zi + 1] as usize] == 0;

        // Option A: keep
        let recon_a = q as f64 * qstep;
        let dist_a = (orig - recon_a).powi(2);
        let mut rate_a = vlq_byte_cost(q) * 8.0;
        if next_is_zero && q != 0 { rate_a += 16.0; }
        let cost_a = dist_a + freq_lambda * rate_a;

        // Option B: alternative rounding
        let q_alt = if q == 0 {
            if orig >= 0.0 { 1 } else { -1 }
        } else {
            let recon_up = (q + 1) as f64 * qstep;
            let recon_dn = (q - 1) as f64 * qstep;
            let d_up = (orig - recon_up).powi(2);
            let d_dn = (orig - recon_dn).powi(2);
            if d_up < d_dn { q + 1 } else { q - 1 }
        };
        let recon_b = q_alt as f64 * qstep;
        let dist_b = (orig - recon_b).powi(2);
        let rate_b = if q_alt == 0 {
            0.0
        } else {
            let mut r = vlq_byte_cost(q_alt) * 8.0;
            if next_is_zero { r += 16.0; }
            r
        };
        let cost_b = dist_b + freq_lambda * rate_b;

        // Option C: zero
        let cost_c = orig * orig; // dist_c + 0 rate

        if cost_c <= cost_a && cost_c <= cost_b {
            quant[i] = 0;
        } else if cost_b < cost_a {
            quant[i] = q_alt;
        }
    }
}

// ---------------------------------------------------------------------------
// Coefficient prediction (delta coding on low-frequency band)
// ---------------------------------------------------------------------------

/// Delta-code the first COEFF_PRED_BAND coefficients (in zigzag order).
pub fn coeff_predict_forward(quant: &mut [i32; N3]) {
    let zz = zigzag_order();
    for i in (1..COEFF_PRED_BAND).rev() {
        let a = zz[i] as usize;
        let b = zz[i - 1] as usize;
        quant[a] -= quant[b];
    }
}

/// Undo delta coding.
pub fn coeff_predict_inverse(quant: &mut [i32; N3]) {
    let zz = zigzag_order();
    for i in 1..COEFF_PRED_BAND {
        let a = zz[i] as usize;
        let b = zz[i - 1] as usize;
        quant[a] += quant[b];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dct::quality_to_step;

    fn make_coeffs(val: f64) -> Box<[f64; N3]> {
        Box::new([val; N3])
    }

    #[test]
    fn quantize_dequantize_symmetry() {
        let step = quality_to_step(50);
        let tables = QuantTables::new(step);
        let qtable = QuantTables::dequant_only(step);

        // Non-zero coefficients large enough to survive dead zone
        let mut coeffs = make_coeffs(10.0);
        coeffs[0] = 100.0;

        let quant = quantize_volume(&coeffs, &tables);
        let recon = dequantize_volume(&quant, &qtable);

        // DC coefficient should reconstruct close (within one step)
        let err = (recon[0] - coeffs[0]).abs();
        assert!(err < tables.qtable[0] + 1.0, "DC error = {err}");
    }

    #[test]
    fn predict_roundtrip() {
        let step = quality_to_step(80);
        let tables = QuantTables::new(step);
        let coeffs = make_coeffs(20.0);
        let mut quant = quantize_volume(&coeffs, &tables);
        let original = *quant;
        coeff_predict_forward(&mut quant);
        coeff_predict_inverse(&mut quant);
        assert_eq!(*quant, original, "predict roundtrip failed");
    }

    #[test]
    fn zero_block_quantizes_to_zero() {
        let step = quality_to_step(50);
        let tables = QuantTables::new(step);
        let coeffs = Box::new([0.0f64; N3]);
        let quant = quantize_volume(&coeffs, &tables);
        assert!(quant.iter().all(|&v| v == 0));
    }

    use proptest::prelude::*;

    proptest! {
        /// At quality=100 (smallest step), quantized values reconstruct to within
        /// one step of the original. Tests that quantize → dequantize stays bounded.
        #[test]
        fn prop_quantize_dequantize_bounded(
            val in -500.0f64..500.0,
        ) {
            let step = quality_to_step(100);
            let tables = QuantTables::new(step);
            let qtable = QuantTables::dequant_only(step);

            let mut coeffs = Box::new([0.0f64; N3]);
            coeffs[0] = val; // DC coefficient only
            let quant = quantize_volume(&coeffs, &tables);
            let recon = dequantize_volume(&quant, &qtable);

            // Reconstructed value must not be farther than one step from original.
            let err = (recon[0] - coeffs[0]).abs();
            prop_assert!(err <= tables.qtable[0] + 1.0,
                "DC error={err} exceeds one step={}", tables.qtable[0]);
        }

        /// Quantized values are bounded by the input range (scaled by inverse step).
        /// If input coeff is zero or within dead-zone, quant must be 0.
        /// More precisely: dequantized value is within 2x qtable of the original.
        #[test]
        fn prop_quantized_range_bounded(
            vals in proptest::collection::vec(-200.0f64..200.0, 4),
            quality in 1i32..=100,
        ) {
            let step = quality_to_step(quality);
            let tables = QuantTables::new(step);
            let qtable = QuantTables::dequant_only(step);

            let mut coeffs = Box::new([0.0f64; N3]);
            // Set 4 representative positions (DC + 3 others).
            let positions = [0, 1, 32, 33];
            for (&pos, &v) in positions.iter().zip(vals.iter()) {
                coeffs[pos] = v;
            }

            let quant = quantize_volume(&coeffs, &tables);
            let recon = dequantize_volume(&quant, &qtable);

            for &pos in &positions {
                let orig = coeffs[pos];
                let r = recon[pos];
                // Reconstructed value must stay within the quantization range.
                // |recon| <= |orig| + 2*qtable (dead-zone plus one extra step).
                let bound = orig.abs() + 2.0 * tables.qtable[pos];
                prop_assert!(r.abs() <= bound + 1e-9,
                    "recon[{pos}]={r} exceeds bound {bound} (orig={orig})");
            }
        }
    }
}
