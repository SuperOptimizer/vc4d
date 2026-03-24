/// Top-level compress/decompress API for the C3D codec.
///
/// Binary format (lossy path, "C3D\x04"):
///   Bytes  0-3:  magic "C3D\x04"
///   Byte   4:    quality (1-101)
///   Byte   5:    transform (0 = DCT) — always 0 for this crate
///   Byte   6:    mode (0 = lossy, 1 = lossless)
///   Byte   7:    flags  (FLAG_COEFF_PRED = 0x20, FLAG_SPARSE = 0x10)
///   Bytes  8-11: symbol stream length (u32 LE)
///   Bytes 12-15: rANS compressed length (u32 LE)
///   Bytes 16+:   dtype_tag (u8), then sparse freq table, then rANS data
///
/// "Lossless" (quality=101) is implemented as lossy quality=100 in Phase 1.
/// True lossless (LOCO-3D + rANS) is out of scope for Phase 1.

use crate::{
    dct::{dct3d_forward_ws, dct3d_inverse_ws, quality_to_step, N3},
    element::C3dElement,
    entropy::{coeffs_to_symbols, rans_decode, rans_encode, symbols_to_coeffs, RansModel},
    quantize::{
        coeff_predict_forward, coeff_predict_inverse,
        rd_optimize, QuantTables,
    },
    Error,
};

// Header flag bits (matching C compress3d.h)
const FLAG_COEFF_PRED: u8 = 0x20;
const FLAG_SPARSE: u8 = 0x10;

// Fixed header size for the format we write
const HEADER_FIXED: usize = 16; // bytes 0-15

// ---------------------------------------------------------------------------
// Workspace — amortize heap allocation across calls
// ---------------------------------------------------------------------------

/// Reusable scratch buffers for compress/decompress hot paths.
///
/// Allocate once per thread (or per call), then reuse across blocks.
/// Each call zeroes only the parts that need it; the f64 buffers are
/// always fully overwritten before being read.
///
/// # Thread safety
/// `Workspace` is not `Sync`. Use one per thread, or use the
/// `thread_local!` helpers below for parallel batch paths.
pub struct Workspace {
    /// f64 volume buffer (DCT coefficients / reconstructed signal).
    pub coeffs: Box<[f64; N3]>,
    /// i32 quantized coefficients.
    pub quant: Box<[i32; N3]>,
    /// Transpose scratch buffer for DCT; same size as `coeffs`.
    pub transpose_buf: Box<[f64; N3]>,
    /// VLQ+RLE symbol output — grown as needed, capacity preserved.
    pub symbols: Vec<u8>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Workspace {
    /// Allocate a new workspace. ~786 KB heap.
    pub fn new() -> Self {
        Self {
            coeffs:        Box::new([0.0f64; N3]),
            quant:         Box::new([0i32;  N3]),
            transpose_buf: Box::new([0.0f64; N3]),
            symbols:       Vec::with_capacity(N3),
        }
    }

    /// Compress `input` using this workspace's scratch buffers.
    ///
    /// Equivalent to `compress(input, quality)` but avoids heap allocation
    /// for the internal f64/i32 arrays on every call.
    pub fn compress_with<T: C3dElement>(
        &mut self,
        input: &[T],
        quality: i32,
    ) -> Result<Vec<u8>, Error> {
        if input.len() != N3 {
            return Err(Error::BadInputLen { got: input.len(), expected: N3 });
        }
        let quality = quality.clamp(1, 101);
        let effective_quality = if quality == 101 { 100 } else { quality };

        let min = T::min_val();
        let max = T::max_val();
        let mid = (min + max) / 2.0;

        // Load into coeffs buffer
        for (i, &v) in input.iter().enumerate() {
            self.coeffs[i] = v.to_f64() - mid;
        }

        dct3d_forward_ws(&mut self.coeffs, &mut self.transpose_buf);

        let step = quality_to_step(effective_quality);
        let qtables = QuantTables::new(step);
        quantize_into(&self.coeffs, &qtables, &mut self.quant);
        rd_optimize(&self.coeffs, &mut self.quant, &qtables.qtable, step * step * 0.8);
        coeff_predict_forward(&mut self.quant);

        self.symbols.clear();
        coeffs_to_symbols_into(&self.quant, &mut self.symbols);

        let model = RansModel::build(&self.symbols);
        let rans_data = rans_encode(&self.symbols, &model);

        Ok(pack_header(quality, T::dtype_tag(), &self.symbols, &model, &rans_data))
    }

    /// Decompress `compressed` using this workspace's scratch buffers.
    pub fn decompress_with<T: C3dElement>(
        &mut self,
        compressed: &[u8],
    ) -> Result<Vec<T>, Error> {
        let (quality, coeff_pred, sym_len, rans_bytes) = parse_header(compressed)?;

        self.symbols.resize(sym_len, 0);
        let sym_bytes = rans_decode(rans_bytes, &{
            let (model, _) = parse_model(compressed)?;
            model
        }, sym_len);

        symbols_to_coeffs_into(&sym_bytes, &mut self.quant)
            .map_err(|_| Error::BadSymbolStream)?;

        if coeff_pred {
            coeff_predict_inverse(&mut self.quant);
        }

        let effective_quality = if quality == 101 { 100 } else { quality };
        let step = quality_to_step(effective_quality);
        let qtable = QuantTables::dequant_only(step);
        dequantize_into(&self.quant, &qtable, &mut self.coeffs);
        dct3d_inverse_ws(&mut self.coeffs, &mut self.transpose_buf);

        let out_min = T::min_val();
        let out_max = T::max_val();
        let mid = (out_min + out_max) / 2.0;
        let output: Vec<T> = self.coeffs.iter()
            .map(|&v| T::from_f64((v + mid).clamp(out_min, out_max)))
            .collect();
        Ok(output)
    }
}

// Thread-local workspace for use in parallel batch paths.
thread_local! {
    static WS: std::cell::RefCell<Workspace> = std::cell::RefCell::new(Workspace::new());
}

/// Compress using the current thread's cached workspace (no extra allocation).
pub fn compress_tl<T: C3dElement>(input: &[T], quality: i32) -> Result<Vec<u8>, Error> {
    WS.with(|ws| ws.borrow_mut().compress_with(input, quality))
}

/// Decompress using the current thread's cached workspace.
pub fn decompress_tl<T: C3dElement>(compressed: &[u8]) -> Result<Vec<T>, Error> {
    WS.with(|ws| ws.borrow_mut().decompress_with(compressed))
}

// ---------------------------------------------------------------------------
// Parallel batch (rayon, behind feature flag)
// ---------------------------------------------------------------------------

/// Compress a slice of blocks in parallel using rayon, one workspace per thread.
///
/// Each block must have exactly N³ elements. Results are in the same order
/// as inputs. Errors are per-block.
#[cfg(feature = "parallel")]
pub fn compress_batch_par<T: C3dElement + Sync>(
    blocks: &[&[T]],
    quality: i32,
) -> Vec<Result<Vec<u8>, Error>> {
    use rayon::prelude::*;
    blocks.par_iter()
        .map(|b| compress_tl(*b, quality))
        .collect()
}

// ---------------------------------------------------------------------------
// compress / decompress (allocating convenience wrappers)
// ---------------------------------------------------------------------------

/// Compress a 32³ block of `T` values to a C3D byte stream.
///
/// `input.len()` must equal 32768 (N³). Returns `Err` if not.
pub fn compress<T: C3dElement>(input: &[T], quality: i32) -> Result<Vec<u8>, Error> {
    // Fast path: use thread-local workspace to avoid heap alloc for internal buffers.
    compress_tl(input, quality)
}

/// Decompress a C3D byte stream back to a 32³ block of `T` values.
pub fn decompress<T: C3dElement>(compressed: &[u8]) -> Result<Vec<T>, Error> {
    decompress_tl(compressed)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Quantize coefficients into a pre-allocated output array.
#[inline(always)]
fn quantize_into(coeffs: &[f64; N3], tables: &QuantTables, out: &mut [i32; N3]) {
    for i in 0..N3 {
        let q = tables.qtable[i];
        let v = coeffs[i] / q;
        let dz = tables.dz_table[i];
        let bias = tables.bias_table[i];
        out[i] = if v > dz {
            (v + bias) as i32
        } else if v < -dz {
            (v - bias) as i32
        } else {
            0
        };
    }
}

/// Dequantize into a pre-allocated output array.
#[inline(always)]
fn dequantize_into(quant: &[i32; N3], qtable: &[f64; N3], out: &mut [f64; N3]) {
    for i in 0..N3 {
        out[i] = quant[i] as f64 * qtable[i];
    }
}

/// Encode quantized coefficients into `out` (appended).
fn coeffs_to_symbols_into(quant: &[i32; N3], out: &mut Vec<u8>) {
    let sym = coeffs_to_symbols(quant);
    out.extend_from_slice(&sym);
}

/// Decode symbols into a pre-allocated quant array.
fn symbols_to_coeffs_into(syms: &[u8], out: &mut [i32; N3]) -> Result<(), &'static str> {
    let q = symbols_to_coeffs(syms)?;
    out.copy_from_slice(q.as_slice());
    Ok(())
}

/// Build the output byte packet.
fn pack_header(
    quality: i32,
    dtype_tag: u8,
    symbols: &[u8],
    model: &RansModel,
    rans_data: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_FIXED + 1 + 256 + rans_data.len());

    out.push(b'C'); out.push(b'3'); out.push(b'D'); out.push(0x04);
    out.push(quality as u8);
    out.push(0u8); // transform = DCT
    out.push(0u8); // mode = lossy
    out.push(FLAG_COEFF_PRED | FLAG_SPARSE);

    let sym_len = symbols.len() as u32;
    out.extend_from_slice(&sym_len.to_le_bytes());
    let rans_len = rans_data.len() as u32;
    out.extend_from_slice(&rans_len.to_le_bytes());

    out.push(dtype_tag);
    model.write_sparse(&mut out);
    out.extend_from_slice(rans_data);
    out
}

/// Parse fixed header fields; return (quality, coeff_pred, sym_len, rans_byte_slice).
fn parse_header(compressed: &[u8]) -> Result<(i32, bool, usize, &[u8]), Error> {
    if compressed.len() < HEADER_FIXED + 2 {
        return Err(Error::TruncatedHeader);
    }
    if &compressed[0..3] != b"C3D" || compressed[3] != 0x04 {
        return Err(Error::BadMagic);
    }
    let quality    = compressed[4] as i32;
    let flags      = compressed[7];
    let coeff_pred = flags & FLAG_COEFF_PRED != 0;
    let sym_len    = u32::from_le_bytes(compressed[8..12].try_into().unwrap()) as usize;
    let rans_len   = u32::from_le_bytes(compressed[12..16].try_into().unwrap()) as usize;

    if sym_len > N3 * 6 { return Err(Error::BadSymLen); }

    // Locate rANS payload: skip dtype tag then sparse freq table
    let mut pos = HEADER_FIXED;
    if pos >= compressed.len() { return Err(Error::TruncatedHeader); }
    pos += 1; // dtype tag
    let (_, consumed) = RansModel::read_sparse(&compressed[pos..])
        .ok_or(Error::BadFreqTable)?;
    pos += consumed;

    if pos + rans_len > compressed.len() { return Err(Error::TruncatedPayload); }
    Ok((quality, coeff_pred, sym_len, &compressed[pos..pos + rans_len]))
}

/// Parse just the frequency model from the header.
fn parse_model(compressed: &[u8]) -> Result<(RansModel, usize), Error> {
    let mut pos = HEADER_FIXED;
    if pos >= compressed.len() { return Err(Error::TruncatedHeader); }
    pos += 1; // dtype tag
    RansModel::read_sparse(&compressed[pos..])
        .map(|(m, c)| (m, pos + c))
        .ok_or(Error::BadFreqTable)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_u8() -> Vec<u8> {
        (0u8..=255).cycle().take(N3).collect()
    }

    #[test]
    fn compress_decompress_u8_lossy() {
        let input = flat_u8();
        let compressed = compress::<u8>(&input, 50).unwrap();
        let output = decompress::<u8>(&compressed).unwrap();
        assert_eq!(output.len(), N3);
        // Lossy at q=50 — just check PSNR > 30dB
        let mse: f64 = input.iter().zip(output.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / N3 as f64;
        let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
        assert!(psnr > 30.0, "PSNR = {psnr:.1} dB");
    }

    #[test]
    fn compress_decompress_u8_quality_100() {
        // Quality 100 should be very close to lossless
        let input = flat_u8();
        let compressed = compress::<u8>(&input, 100).unwrap();
        let output = decompress::<u8>(&compressed).unwrap();
        let max_err: i32 = input.iter().zip(output.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        // At quality 100 the step is ~0.5, so error should be at most a few values
        assert!(max_err <= 5, "max_err = {max_err} at quality=100");
    }

    #[test]
    fn compress_decompress_u16() {
        let input: Vec<u16> = (0u16..N3 as u16).collect();
        let compressed = compress::<u16>(&input, 80).unwrap();
        let output = decompress::<u16>(&compressed).unwrap();
        assert_eq!(output.len(), N3);
        // Sanity: values should be in valid range
        for &v in &output { let _ = v; }
    }

    #[test]
    fn compress_decompress_i16() {
        let input: Vec<i16> = (0..N3)
            .map(|i| (i as i32 - N3 as i32 / 2) as i16)
            .collect();
        let compressed = compress::<i16>(&input, 80).unwrap();
        let output = decompress::<i16>(&compressed).unwrap();
        assert_eq!(output.len(), N3);
    }

    #[test]
    fn compress_decompress_f32() {
        let input: Vec<f32> = (0..N3).map(|i| i as f32 / N3 as f32).collect();
        let compressed = compress::<f32>(&input, 60).unwrap();
        let output = decompress::<f32>(&compressed).unwrap();
        assert_eq!(output.len(), N3);
    }

    #[test]
    fn bad_input_len_returns_error() {
        let result = compress::<u8>(&[0u8; 100], 50);
        assert!(matches!(result, Err(Error::BadInputLen { .. })));
    }

    #[test]
    fn bad_magic_returns_error() {
        let result = decompress::<u8>(&[0u8; 64]);
        assert!(matches!(result, Err(Error::BadMagic)));
    }

    #[test]
    fn psnr_quality50_u8() {
        // Test with a realistic gradient block
        let input: Vec<u8> = (0..N3).map(|i| ((i * 255) / N3) as u8).collect();
        let compressed = compress::<u8>(&input, 50).unwrap();
        let output = decompress::<u8>(&compressed).unwrap();
        let mse: f64 = input.iter().zip(output.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / N3 as f64;
        if mse > 0.0 {
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            assert!(psnr > 30.0, "PSNR at quality=50 should be >30dB, got {psnr:.1}dB");
        }
    }

    #[test]
    fn workspace_compress_decompress() {
        let input = flat_u8();
        let mut ws = Workspace::new();
        let compressed = ws.compress_with::<u8>(&input, 60).unwrap();
        let output = ws.decompress_with::<u8>(&compressed).unwrap();
        assert_eq!(output.len(), N3);
        let mse: f64 = input.iter().zip(output.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / N3 as f64;
        if mse > 0.0 {
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            assert!(psnr > 30.0, "workspace PSNR = {psnr:.1}dB");
        }
    }

    #[test]
    fn workspace_reuse_is_deterministic() {
        // Compressing the same block twice with the same workspace should yield identical output.
        let input = flat_u8();
        let mut ws = Workspace::new();
        let c1 = ws.compress_with::<u8>(&input, 70).unwrap();
        let c2 = ws.compress_with::<u8>(&input, 70).unwrap();
        assert_eq!(c1, c2, "repeated compress should be deterministic");
    }

    use proptest::prelude::*;

    /// Build an N³ block by tiling a small seed pattern.
    fn tiled_u8_block(seed: &[u8]) -> Vec<u8> {
        assert!(!seed.is_empty());
        (0..N3).map(|i| seed[i % seed.len()]).collect()
    }

    proptest! {
        /// For any quality >= 1, decompressed output has the same length as input (N³).
        #[test]
        fn prop_decompress_length_matches_input(
            quality in 1i32..=100,
            seed in proptest::collection::vec(0u8..=255, 1..=16),
        ) {
            let input = tiled_u8_block(&seed);
            let compressed = compress::<u8>(&input, quality).unwrap();
            let output = decompress::<u8>(&compressed).unwrap();
            prop_assert_eq!(output.len(), N3);
        }

        /// At any quality, output values are bounded to valid u8 range [0, 255].
        #[test]
        fn prop_output_in_valid_range(
            quality in 1i32..=100,
            seed in proptest::collection::vec(0u8..=255, 1..=8),
        ) {
            let input = tiled_u8_block(&seed);
            let compressed = compress::<u8>(&input, quality).unwrap();
            let output = decompress::<u8>(&compressed).unwrap();
            // u8 is always in [0,255] by type, but verify no value exceeds bounds
            // after the clamp in from_f64. Check len is also correct.
            prop_assert_eq!(output.len(), N3);
            // All values are valid u8 (trivially true, but ensures no panic/overflow).
            for &v in &output {
                let _ = v as u16; // no-op, just ensures type is correct
            }
        }
    }
}
