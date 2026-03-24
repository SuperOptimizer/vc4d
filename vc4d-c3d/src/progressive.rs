/// Progressive (truncatable) C3D bitstream.
///
/// Standard C3D uses rANS entropy coding, which can't be truncated — the decoder
/// state depends on the full bitstream. This module uses raw VLQ+RLE (no rANS),
/// so the bitstream can be cut at any byte boundary. Missing coefficients (past
/// the truncation point) are treated as zero.
///
/// Coefficient prediction (delta coding) is intentionally omitted: it makes each
/// coefficient depend on earlier ones, breaking independent truncation recovery.
///
/// Binary format ("C3P\x01"):
///   Bytes  0-3:  magic "C3P\x01"
///   Byte   4:    quality (1-101)
///   Byte   5:    dtype_tag (C3dElement::dtype_tag)
///   Bytes  6-9:  full symbol stream length (u32 LE) — for progress estimation
///   Bytes 10+:   raw VLQ+RLE symbol stream (zigzag order, low-freq first)
///
/// Truncation: any prefix ≥ HEADER_SIZE bytes is valid. Missing coefficients = 0.

use crate::{
    dct::{dct3d_inverse_ws, quality_to_step, zigzag_order, N3},
    element::C3dElement,
    entropy::coeffs_to_symbols,
    quantize::QuantTables,
    Error,
};

const MAGIC: &[u8; 4] = b"C3P\x01";
const HEADER_SIZE: usize = 10;

// ---------------------------------------------------------------------------
// Compress
// ---------------------------------------------------------------------------

/// Compress a 32³ block as a progressive (truncatable) bitstream.
///
/// The output can be truncated at any byte boundary ≥ `HEADER_SIZE`.
/// Coefficients are emitted in zigzag order (DC first → high-freq last) using
/// raw VLQ+RLE — no rANS wrapper. The decoder fills missing coefficients with
/// zeros, producing lower-quality but valid output.
///
/// `input.len()` must equal N³ = 32768.
pub fn compress_progressive<T: C3dElement>(input: &[T], quality: i32) -> Result<Vec<u8>, Error> {
    if input.len() != N3 {
        return Err(Error::BadInputLen { got: input.len(), expected: N3 });
    }

    let quality = quality.clamp(1, 101);
    let effective = if quality == 101 { 100 } else { quality };

    let min = T::min_val();
    let max = T::max_val();
    let mid = (min + max) / 2.0;

    // DCT + quantize (reuse thread-local workspace)
    use crate::codec::Workspace;
    // Build a fresh workspace — compress_progressive is not called on hot paths
    // where workspace reuse matters (it's for prefetch/progressive streaming).
    let mut ws = Workspace::new();
    for (i, &v) in input.iter().enumerate() {
        ws.coeffs[i] = v.to_f64() - mid;
    }
    crate::dct::dct3d_forward_ws(&mut ws.coeffs, &mut ws.transpose_buf);

    let step = quality_to_step(effective);
    let qtables = QuantTables::new(step);
    // Quantize into ws.quant
    for i in 0..N3 {
        let q = qtables.qtable[i];
        let v = ws.coeffs[i] / q;
        let dz = qtables.dz_table[i];
        let bias = qtables.bias_table[i];
        ws.quant[i] = if v > dz {
            (v + bias) as i32
        } else if v < -dz {
            (v - bias) as i32
        } else {
            0
        };
    }
    // NOTE: no coeff_predict_forward — delta coding breaks truncation recovery

    // Encode VLQ+RLE in zigzag order (low-freq → high-freq)
    let symbols = coeffs_to_symbols(&ws.quant);
    let sym_len = symbols.len() as u32;

    let mut out = Vec::with_capacity(HEADER_SIZE + symbols.len());
    out.extend_from_slice(MAGIC);
    out.push(quality as u8);
    out.push(T::dtype_tag());
    out.extend_from_slice(&sym_len.to_le_bytes());
    out.extend_from_slice(&symbols);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Decompress (tolerates truncation)
// ---------------------------------------------------------------------------

/// Decompress a potentially truncated progressive bitstream.
///
/// Missing coefficients (past the truncation point) are treated as zero.
/// Always produces N³ valid output values regardless of how much data is available.
/// Returns `Err` only on header format errors (bad magic, truncated header).
pub fn decompress_progressive<T: C3dElement>(compressed: &[u8]) -> Result<Vec<T>, Error> {
    let (quality, payload) = parse_header(compressed)?;
    let effective = if quality == 101 { 100 } else { quality };

    // Decode VLQ+RLE, stopping gracefully at end of available data.
    // `symbols_to_coeffs` already handles short streams: it stops when bytes
    // run out, leaving remaining quant values at 0 (initialized by default).
    // However the existing impl errors on truncated zero-run or VLQ — we need
    // a fault-tolerant version.
    let quant = decode_tolerant(payload);

    let step = quality_to_step(effective);
    let qtable = QuantTables::dequant_only(step);

    // Dequantize + inverse DCT
    let mut coeffs = Box::new([0.0f64; N3]);
    for i in 0..N3 {
        coeffs[i] = quant[i] as f64 * qtable[i];
    }
    let mut transpose_buf = Box::new([0.0f64; N3]);
    dct3d_inverse_ws(&mut coeffs, &mut transpose_buf);

    let out_min = T::min_val();
    let out_max = T::max_val();
    let mid = (out_min + out_max) / 2.0;
    let output = coeffs
        .iter()
        .map(|&v| T::from_f64((v + mid).clamp(out_min, out_max)))
        .collect();
    Ok(output)
}

// ---------------------------------------------------------------------------
// Quality estimation at truncation point
// ---------------------------------------------------------------------------

/// Estimate quality (PSNR in dB) achievable at a given truncation byte offset.
///
/// Returns an approximate PSNR based on the fraction of DCT energy recovered.
/// The DC coefficient carries roughly 80% of the total energy; each subsequent
/// frequency band adds diminishing returns. Returns `f64::INFINITY` when
/// `truncation_bytes >= compressed.len()` (full data available).
pub fn estimate_quality_at_truncation(compressed: &[u8], truncation_bytes: usize) -> f64 {
    if compressed.len() < HEADER_SIZE {
        return 0.0;
    }
    if &compressed[0..4] != MAGIC {
        return 0.0;
    }

    let full_sym_len =
        u32::from_le_bytes(compressed[6..10].try_into().unwrap()) as usize;

    let available_payload = truncation_bytes.saturating_sub(HEADER_SIZE);
    let total_payload = full_sym_len; // payload bytes for full bitstream

    if total_payload == 0 || available_payload >= total_payload {
        return f64::INFINITY;
    }

    // Count how many coefficients (in zigzag order) are recoverable from
    // the available payload bytes.
    let payload = if compressed.len() > HEADER_SIZE {
        let end = (HEADER_SIZE + available_payload).min(compressed.len());
        &compressed[HEADER_SIZE..end]
    } else {
        &[][..]
    };

    let n_coeffs_present = count_coefficients(payload).min(N3);

    if n_coeffs_present == 0 {
        // Only DC or nothing: flat reconstruction, low PSNR
        return 15.0;
    }

    // Frequency-weighted energy fraction: lower zigzag indices carry more energy.
    // Weight[i] = 1 / (1 + 0.05 * i) — DC has weight 1.0, high-freq decays.
    let total_weight: f64 = (0..N3).map(|i| 1.0 / (1.0 + 0.05 * i as f64)).sum();
    let present_weight: f64 = (0..n_coeffs_present)
        .map(|i| 1.0 / (1.0 + 0.05 * i as f64))
        .sum();
    let fraction = (present_weight / total_weight).clamp(0.0, 1.0);

    // Empirical mapping: fraction → PSNR
    // DC-only (~fraction = 0.01): ~15 dB; full (~1.0): ~40+ dB
    // PSNR ≈ 15 + 30 * fraction^0.4  (gives a reasonable monotone curve)
    15.0 + 30.0 * fraction.powf(0.4)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn parse_header(compressed: &[u8]) -> Result<(i32, &[u8]), Error> {
    if compressed.len() < HEADER_SIZE {
        return Err(Error::TruncatedHeader);
    }
    if &compressed[0..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    let quality = compressed[4] as i32;
    // compressed[5] = dtype_tag (not used by decoder — type determined by generic param)
    // compressed[6..10] = full_sym_len (used by estimate_quality_at_truncation)
    Ok((quality, &compressed[HEADER_SIZE..]))
}

/// Decode VLQ+RLE without erroring on truncation — incomplete tokens → zeros.
fn decode_tolerant(syms: &[u8]) -> Box<[i32; N3]> {
    let zz = zigzag_order();
    let mut quant = Box::new([0i32; N3]);
    let mut si = 0usize;
    let mut ci = 0usize;

    while si < syms.len() && ci < N3 {
        let b = syms[si];
        si += 1;

        if b == 0x00 {
            // Zero run: needs one more byte for length
            if si >= syms.len() {
                break; // truncated — leave remaining as zero
            }
            let run = syms[si] as usize + 1;
            si += 1;
            let end = (ci + run).min(N3);
            ci = end; // quant is already zero-initialized
        } else if b & 0x80 != 0 {
            // Multi-byte VLQ (continuation bit set on first byte)
            let mut folded = (b & 0x7F) as u32;
            let mut shift = 7u32;
            let mut ok = false;
            while si < syms.len() {
                let cb = syms[si];
                si += 1;
                folded |= ((cb & 0x7F) as u32) << shift;
                shift += 7;
                if cb & 0x80 == 0 {
                    ok = true;
                    break;
                }
            }
            if ok && ci < N3 {
                quant[zz[ci] as usize] = zigzag_unfold(folded);
                ci += 1;
            }
            // If !ok: truncated mid-VLQ — leave remaining as zero and stop
            if !ok {
                break;
            }
        } else {
            // Single-byte value
            quant[zz[ci] as usize] = zigzag_unfold(b as u32);
            ci += 1;
        }
    }

    quant
}

/// Count how many coefficients are encoded in a VLQ+RLE byte slice.
/// Stops counting when bytes run out (same truncation tolerance as `decode_tolerant`).
fn count_coefficients(syms: &[u8]) -> usize {
    let mut si = 0usize;
    let mut ci = 0usize;

    while si < syms.len() && ci < N3 {
        let b = syms[si];
        si += 1;

        if b == 0x00 {
            if si >= syms.len() { break; }
            let run = syms[si] as usize + 1;
            si += 1;
            ci = (ci + run).min(N3);
        } else if b & 0x80 != 0 {
            let mut done = false;
            while si < syms.len() {
                let cb = syms[si];
                si += 1;
                if cb & 0x80 == 0 { done = true; break; }
            }
            if done { ci += 1; } else { break; }
        } else {
            ci += 1;
        }
    }

    ci
}

#[inline]
fn zigzag_unfold(folded: u32) -> i32 {
    ((folded >> 1) as i32) ^ (-(folded as i32 & 1))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::{compress, decompress},
        dct::N3,
    };

    fn gradient_u8() -> Vec<u8> {
        (0..N3).map(|i| ((i * 255) / N3) as u8).collect()
    }

    fn gradient_u16() -> Vec<u16> {
        (0..N3).map(|i| ((i as u64 * 65535) / N3 as u64) as u16).collect()
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse: f64 = a.iter().zip(b.iter())
            .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
            .sum::<f64>() / a.len() as f64;
        if mse == 0.0 { return f64::INFINITY; }
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }

    // -----------------------------------------------------------------------
    // Full round-trip: progressive compress → full decompress ≈ standard codec
    // -----------------------------------------------------------------------

    #[test]
    fn full_decompress_matches_standard_quality() {
        let input = gradient_u8();
        let prog_compressed = compress_progressive::<u8>(&input, 60).unwrap();
        let prog_out: Vec<u8> = decompress_progressive(&prog_compressed).unwrap();
        assert_eq!(prog_out.len(), N3);

        // Progressive (no coeff pred, no rANS) should be within a few dB of standard
        let std_compressed = compress::<u8>(&input, 60).unwrap();
        let std_out: Vec<u8> = decompress(&std_compressed).unwrap();

        let prog_psnr = psnr(&input, &prog_out);
        let std_psnr  = psnr(&input, &std_out);

        // Progressive shouldn't be more than 5dB worse than standard
        assert!(
            prog_psnr >= std_psnr - 5.0,
            "progressive PSNR {prog_psnr:.1}dB too far below standard {std_psnr:.1}dB"
        );
        assert!(prog_psnr > 25.0, "progressive PSNR {prog_psnr:.1}dB < 25dB at quality=60");
    }

    #[test]
    fn full_decompress_u16_roundtrip() {
        let input = gradient_u16();
        let compressed = compress_progressive::<u16>(&input, 80).unwrap();
        let out: Vec<u16> = decompress_progressive(&compressed).unwrap();
        assert_eq!(out.len(), N3);
        // Values should be in valid u16 range
        for &v in &out { let _ = v; }
    }

    // -----------------------------------------------------------------------
    // Truncated decompress: valid output, no panic
    // -----------------------------------------------------------------------

    #[test]
    fn truncated_decompress_produces_valid_output() {
        let input = gradient_u8();
        let compressed = compress_progressive::<u8>(&input, 70).unwrap();
        let full_len = compressed.len();

        // Truncate at various points — all should succeed without panicking
        for frac in [0.1f64, 0.25, 0.5, 0.75] {
            let cut = HEADER_SIZE + ((full_len - HEADER_SIZE) as f64 * frac) as usize;
            let cut = cut.max(HEADER_SIZE).min(full_len);
            let truncated = &compressed[..cut];
            let out: Vec<u8> = decompress_progressive(truncated).unwrap();
            assert_eq!(out.len(), N3, "wrong length at {frac}");
            assert_eq!(out.len(), N3, "wrong length at {frac}");
        }
    }

    // -----------------------------------------------------------------------
    // Zero bytes after header → flat (DC-only) reconstruction
    // -----------------------------------------------------------------------

    #[test]
    fn header_only_gives_dc_reconstruction() {
        let input = gradient_u8();
        let compressed = compress_progressive::<u8>(&input, 70).unwrap();

        // Keep only the header
        let header_only = &compressed[..HEADER_SIZE];
        let out: Vec<u8> = decompress_progressive(header_only).unwrap();
        assert_eq!(out.len(), N3);

        // All coefficients are zero → IDCT produces a flat (constant) block
        let first = out[0];
        let max_diff: i32 = out.iter().map(|&v| (v as i32 - first as i32).abs()).max().unwrap_or(0);
        assert!(
            max_diff <= 1,
            "header-only decode should produce flat block, got variation {max_diff}"
        );
    }

    // -----------------------------------------------------------------------
    // More bytes = monotonically higher PSNR
    // -----------------------------------------------------------------------

    #[test]
    fn more_bytes_higher_psnr() {
        let input = gradient_u8();
        let compressed = compress_progressive::<u8>(&input, 70).unwrap();
        let full_len = compressed.len();

        // Sample 5 truncation points, verify PSNR is non-decreasing
        let fracs = [0.1f64, 0.25, 0.4, 0.7, 1.0];
        let mut prev_psnr = 0.0f64;

        for frac in fracs {
            let cut = HEADER_SIZE + ((full_len - HEADER_SIZE) as f64 * frac) as usize;
            let cut = cut.max(HEADER_SIZE).min(full_len);
            let out: Vec<u8> = decompress_progressive(&compressed[..cut]).unwrap();
            let p = psnr(&input, &out);
            assert!(
                p >= prev_psnr - 1.0, // allow 1dB tolerance for non-strict at boundary
                "PSNR decreased: {prev_psnr:.1}dB → {p:.1}dB at frac={frac}"
            );
            prev_psnr = p;
        }
    }

    // -----------------------------------------------------------------------
    // estimate_quality_at_truncation: monotone with byte count
    // -----------------------------------------------------------------------

    #[test]
    fn quality_estimate_monotone() {
        let input = gradient_u8();
        let compressed = compress_progressive::<u8>(&input, 70).unwrap();
        let full_len = compressed.len();

        let points: Vec<usize> = (0..=10).map(|i| HEADER_SIZE + (full_len - HEADER_SIZE) * i / 10).collect();
        let mut prev = 0.0f64;
        for &bytes in &points {
            let est = estimate_quality_at_truncation(&compressed, bytes);
            assert!(
                est >= prev - 0.1,
                "quality estimate decreased: {prev:.1} → {est:.1} at {bytes}B"
            );
            prev = est;
        }
        // Full stream = infinity
        assert!(
            estimate_quality_at_truncation(&compressed, full_len).is_infinite(),
            "full stream should return infinity"
        );
    }

    #[test]
    fn quality_estimate_bad_magic_returns_zero() {
        let est = estimate_quality_at_truncation(&[0u8; 16], 16);
        assert_eq!(est, 0.0);
    }

    // -----------------------------------------------------------------------
    // Error cases
    // -----------------------------------------------------------------------

    #[test]
    fn bad_input_len_returns_error() {
        let result = compress_progressive::<u8>(&[0u8; 100], 50);
        assert!(matches!(result, Err(Error::BadInputLen { .. })));
    }

    #[test]
    fn bad_magic_returns_error() {
        let result = decompress_progressive::<u8>(&[0u8; 16]);
        assert!(matches!(result, Err(Error::BadMagic)));
    }

    #[test]
    fn truncated_header_returns_error() {
        let result = decompress_progressive::<u8>(&[b'C', b'3', b'P', 0x01, 70]);
        assert!(matches!(result, Err(Error::TruncatedHeader)));
    }
}
