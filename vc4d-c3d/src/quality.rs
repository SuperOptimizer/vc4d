/// Quality metrics and target-quality compression for C3D blocks.

use crate::{
    codec::compress_tl,
    element::C3dElement,
    Error,
};

// ---------------------------------------------------------------------------
// SSIM constants
// ---------------------------------------------------------------------------

// k1=0.01, k2=0.03 (standard SSIM constants)
const K1: f64 = 0.01;
const K2: f64 = 0.03;

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// Compute 3D Structural Similarity Index between two 32³ blocks.
/// Returns value in [0.0, 1.0]. 1.0 = identical.
pub fn ssim_3d<T: C3dElement>(original: &[T], reconstructed: &[T]) -> f64 {
    assert_eq!(original.len(), reconstructed.len(), "ssim_3d: length mismatch");

    let n = original.len() as f64;
    let l = T::max_val() - T::min_val();
    let c1 = (K1 * l) * (K1 * l);
    let c2 = (K2 * l) * (K2 * l);

    // Means
    let mu_x: f64 = original.iter().map(|v| v.to_f64()).sum::<f64>() / n;
    let mu_y: f64 = reconstructed.iter().map(|v| v.to_f64()).sum::<f64>() / n;

    // Variances and covariance
    let mut var_x = 0.0f64;
    let mut var_y = 0.0f64;
    let mut cov_xy = 0.0f64;
    for (a, b) in original.iter().zip(reconstructed.iter()) {
        let dx = a.to_f64() - mu_x;
        let dy = b.to_f64() - mu_y;
        var_x  += dx * dx;
        var_y  += dy * dy;
        cov_xy += dx * dy;
    }
    // Biased variance (as per standard SSIM)
    var_x  /= n;
    var_y  /= n;
    cov_xy /= n;

    let num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2);
    let den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2);

    if den == 0.0 { 1.0 } else { num / den }
}

/// Compute Peak Signal-to-Noise Ratio (dB) between two blocks.
/// Returns `f64::INFINITY` when blocks are identical.
pub fn psnr<T: C3dElement>(original: &[T], reconstructed: &[T]) -> f64 {
    assert_eq!(original.len(), reconstructed.len(), "psnr: length mismatch");

    let n = original.len() as f64;
    let mse: f64 = original.iter().zip(reconstructed.iter())
        .map(|(a, b)| {
            let d = a.to_f64() - b.to_f64();
            d * d
        })
        .sum::<f64>() / n;

    if mse == 0.0 {
        return f64::INFINITY;
    }

    let max_val = T::max_val() - T::min_val();
    10.0 * (max_val * max_val / mse).log10()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn decompress_for_metric<T: C3dElement>(compressed: &[u8]) -> Result<Vec<T>, Error> {
    crate::codec::decompress_tl::<T>(compressed)
}

// ---------------------------------------------------------------------------
// Target-quality compression
// ---------------------------------------------------------------------------

/// Compress to a target SSIM (in [0.0, 1.0]). Binary searches quality 1–100.
/// Converges within ~7 iterations.
pub fn compress_target_ssim<T: C3dElement>(input: &[T], target_ssim: f64) -> Result<Vec<u8>, Error> {
    let mut lo = 1i32;
    let mut hi = 100i32;
    let mut best: Vec<u8> = compress_tl(input, 100)?;

    for _ in 0..8 {
        let mid = (lo + hi) / 2;
        let compressed = compress_tl(input, mid)?;
        let recovered = decompress_for_metric::<T>(&compressed)?;
        let s = ssim_3d(input, &recovered);

        if s >= target_ssim {
            best = compressed;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
        if lo > hi { break; }
    }

    Ok(best)
}

/// Compress to a target PSNR (dB). Binary searches quality 1–100.
pub fn compress_target_psnr<T: C3dElement>(input: &[T], target_psnr: f64) -> Result<Vec<u8>, Error> {
    let mut lo = 1i32;
    let mut hi = 100i32;
    let mut best: Vec<u8> = compress_tl(input, 100)?;

    for _ in 0..8 {
        let mid = (lo + hi) / 2;
        let compressed = compress_tl(input, mid)?;
        let recovered = decompress_for_metric::<T>(&compressed)?;
        let p = psnr(input, &recovered);

        if p >= target_psnr {
            best = compressed;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
        if lo > hi { break; }
    }

    Ok(best)
}

/// Compress to a target compressed byte size. Binary searches quality 1–100.
/// The result may be within ~10% of the target — exact size depends on content.
pub fn compress_target_size<T: C3dElement>(input: &[T], target_bytes: usize) -> Result<Vec<u8>, Error> {
    let mut lo = 1i32;
    let mut hi = 100i32;
    let mut best: Vec<u8> = compress_tl(input, 1)?;

    for _ in 0..8 {
        let mid = (lo + hi) / 2;
        let compressed = compress_tl(input, mid)?;
        let size = compressed.len();

        if size <= target_bytes {
            // This quality fits within budget; try higher quality (larger output)
            best = compressed;
            lo = mid + 1;
        } else {
            // Over budget; try lower quality (smaller output)
            hi = mid - 1;
        }
        if lo > hi { break; }
    }

    Ok(best)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dct::N3;

    fn constant_block(val: u8) -> Vec<u8> {
        vec![val; N3]
    }

    fn gradient_block() -> Vec<u8> {
        (0..N3).map(|i| ((i * 255) / N3) as u8).collect()
    }

    fn random_block(seed: u64) -> Vec<u8> {
        // Simple LCG pseudo-random
        let mut state = seed;
        (0..N3).map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 56) as u8
        }).collect()
    }

    #[test]
    fn ssim_identical_is_one() {
        let block = gradient_block();
        let s = ssim_3d::<u8>(&block, &block);
        assert!((s - 1.0).abs() < 1e-10, "expected 1.0, got {s}");
    }

    #[test]
    fn ssim_constant_blocks_identical() {
        let a = constant_block(128);
        let s = ssim_3d::<u8>(&a, &a);
        assert!((s - 1.0).abs() < 1e-10);
    }

    #[test]
    fn ssim_random_noise_low() {
        let a = random_block(42);
        let b = random_block(137);
        let s = ssim_3d::<u8>(&a, &b);
        // Two independent random blocks should have very low SSIM
        assert!(s < 0.1, "expected low SSIM for uncorrelated noise, got {s}");
    }

    #[test]
    fn psnr_identical_is_infinite() {
        let block = gradient_block();
        let p = psnr::<u8>(&block, &block);
        assert!(p.is_infinite() && p > 0.0, "expected +inf, got {p}");
    }

    #[test]
    fn psnr_increases_with_quality() {
        let block = gradient_block();
        let c_lo = compress_tl::<u8>(&block, 20).unwrap();
        let c_hi = compress_tl::<u8>(&block, 80).unwrap();
        let r_lo: Vec<u8> = crate::codec::decompress_tl(&c_lo).unwrap();
        let r_hi: Vec<u8> = crate::codec::decompress_tl(&c_hi).unwrap();
        let p_lo = psnr::<u8>(&block, &r_lo);
        let p_hi = psnr::<u8>(&block, &r_hi);
        assert!(p_hi > p_lo, "higher quality should give higher PSNR: lo={p_lo:.1} hi={p_hi:.1}");
    }

    #[test]
    fn compress_target_ssim_within_tolerance() {
        let block = gradient_block();
        let target = 0.90;
        let compressed = compress_target_ssim::<u8>(&block, target).unwrap();
        let recovered: Vec<u8> = crate::codec::decompress_tl(&compressed).unwrap();
        let s = ssim_3d::<u8>(&block, &recovered);
        assert!(s >= target - 0.01, "SSIM {s:.4} below target {target} - 0.01");
    }

    #[test]
    fn compress_target_psnr_within_tolerance() {
        let block = gradient_block();
        let target_db = 35.0;
        let compressed = compress_target_psnr::<u8>(&block, target_db).unwrap();
        let recovered: Vec<u8> = crate::codec::decompress_tl(&compressed).unwrap();
        let p = psnr::<u8>(&block, &recovered);
        assert!(p >= target_db - 1.0, "PSNR {p:.1}dB below target {target_db}dB - 1dB");
    }

    #[test]
    fn compress_target_size_within_10_percent() {
        let block = gradient_block();
        // Target size: between quality=1 and quality=100 output sizes
        let min_size = compress_tl::<u8>(&block, 1).unwrap().len();
        let max_size = compress_tl::<u8>(&block, 100).unwrap().len();
        let target = (min_size + max_size) / 2;

        let compressed = compress_target_size::<u8>(&block, target).unwrap();
        let size = compressed.len();
        // Must be at most 10% over target or at most target
        let tolerance = (target as f64 * 1.10) as usize;
        assert!(
            size <= tolerance,
            "size {size} exceeds target {target} + 10% ({tolerance})"
        );
    }
}
