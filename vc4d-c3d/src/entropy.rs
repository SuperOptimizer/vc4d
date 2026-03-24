/// rANS entropy coder + VLQ/RLE symbol stream.
///
/// Ported from C compress3d.c. Uses a 14-bit probability table (scale = 16384).
/// Symbols are u8. Encode is in reverse order; decode is forward.
///
/// VLQ symbol encoding over quantized coefficients (zigzag scan):
///   0x00 + len_byte:  zero run (len+1 zeros, max 256 per run)
///   0x01-0x7F:        single-byte sign-folded value
///   0x80|low7 + ...:  multi-byte VLQ, sign-folded

use crate::dct::{zigzag_order, N3};

// ---------------------------------------------------------------------------
// rANS constants
// ---------------------------------------------------------------------------

const PROB_BITS: u32 = 14;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 16384
const RANS_L: u32 = 1 << 23;

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Frequency table for 256-symbol alphabet, scaled to PROB_SCALE.
#[derive(Clone)]
pub struct RansModel {
    pub freq: [u32; 256],
    pub cum:  [u32; 257],
}

impl RansModel {
    fn from_counts(counts: &[u32; 256]) -> Self {
        let total: u32 = counts.iter().sum();
        let mut freq = [0u32; 256];
        if total == 0 {
            freq[0] = PROB_SCALE;
        } else {
            let mut scaled_total = 0u32;
            for i in 0..256 {
                if counts[i] > 0 {
                    let s = ((counts[i] as u64 * PROB_SCALE as u64) / total as u64) as u32;
                    freq[i] = s.max(1);
                }
                scaled_total += freq[i];
            }
            // Adjust largest to make sum exactly PROB_SCALE
            let diff = PROB_SCALE as i32 - scaled_total as i32;
            let max_i = freq.iter().copied().enumerate()
                .max_by_key(|&(_, v)| v)
                .map(|(i, _)| i)
                .unwrap_or(0);
            freq[max_i] = (freq[max_i] as i32 + diff) as u32;
        }
        let mut cum = [0u32; 257];
        for i in 0..256 {
            cum[i + 1] = cum[i] + freq[i];
        }
        RansModel { freq, cum }
    }

    pub fn build(data: &[u8]) -> Self {
        let mut counts = [0u32; 256];
        for &b in data { counts[b as usize] += 1; }
        Self::from_counts(&counts)
    }

    /// Write freq table: 256 entries × 2 bytes LE.
    pub fn write_dense(&self, out: &mut Vec<u8>) {
        for &f in &self.freq {
            out.push(f as u8);
            out.push((f >> 8) as u8);
        }
    }

    /// Read dense freq table (512 bytes from `src`).
    pub fn read_dense(src: &[u8]) -> Option<Self> {
        if src.len() < 512 { return None; }
        let mut freq = [0u32; 256];
        for i in 0..256 {
            freq[i] = src[i * 2] as u32 | ((src[i * 2 + 1] as u32) << 8);
        }
        let total: u32 = freq.iter().sum();
        if total != PROB_SCALE { return None; }
        let mut cum = [0u32; 257];
        for i in 0..256 { cum[i + 1] = cum[i] + freq[i]; }
        Some(RansModel { freq, cum })
    }

    /// Write sparse freq table: 1-byte count-of-nonzero, then (sym, lo, hi) triples.
    pub fn write_sparse(&self, out: &mut Vec<u8>) {
        let nz: Vec<usize> = (0..256).filter(|&i| self.freq[i] > 0).collect();
        out.push(nz.len() as u8); // 0 means 256
        for i in nz {
            out.push(i as u8);
            out.push(self.freq[i] as u8);
            out.push((self.freq[i] >> 8) as u8);
        }
    }

    /// Read sparse freq table. Returns (model, bytes_consumed) or None on error.
    pub fn read_sparse(src: &[u8]) -> Option<(Self, usize)> {
        if src.is_empty() { return None; }
        let mut nz = src[0] as usize;
        if nz == 0 { nz = 256; }
        let needed = 1 + nz * 3;
        if src.len() < needed { return None; }
        let mut freq = [0u32; 256];
        let mut off = 1;
        for _ in 0..nz {
            let sym = src[off] as usize;
            let f = src[off + 1] as u32 | ((src[off + 2] as u32) << 8);
            freq[sym] = f;
            off += 3;
        }
        let total: u32 = freq.iter().sum();
        if total != PROB_SCALE { return None; }
        let mut cum = [0u32; 257];
        for i in 0..256 { cum[i + 1] = cum[i] + freq[i]; }
        Some((RansModel { freq, cum }, needed))
    }
}

// ---------------------------------------------------------------------------
// rANS encode / decode (single stream)
// ---------------------------------------------------------------------------

/// Encode `data` with `model`, returning the compressed bytes.
pub fn rans_encode(data: &[u8], model: &RansModel) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::with_capacity(data.len() * 2 + 4);
    let mut state = RANS_L;

    // Encode in reverse
    for &sym in data.iter().rev() {
        let freq = model.freq[sym as usize];
        let start = model.cum[sym as usize];
        // Renormalize: flush bytes while state is too large
        let upper = (freq as u64) * ((RANS_L >> PROB_BITS) as u64 * 256);
        while (state as u64) >= upper {
            buf.push(state as u8);
            state >>= 8;
        }
        // Encode symbol
        let q = state / freq;
        let r = state - q * freq;
        state = q * PROB_SCALE + r + start;
    }
    // Flush final state (4 bytes LE)
    buf.push(state as u8);
    buf.push((state >> 8) as u8);
    buf.push((state >> 16) as u8);
    buf.push((state >> 24) as u8);
    // Reverse to produce forward-readable stream
    buf.reverse();
    buf
}

/// Decode `compressed` back to `orig_len` symbols using `model`.
pub fn rans_decode(compressed: &[u8], model: &RansModel, orig_len: usize) -> Vec<u8> {
    if compressed.len() < 4 || orig_len == 0 {
        return vec![0u8; orig_len];
    }
    // Build decode lookup table: for each slot [0, PROB_SCALE), record (sym, freq, cum).
    let mut sym_table  = vec![0u8;  PROB_SCALE as usize];
    let mut freq_table = vec![0u16; PROB_SCALE as usize];
    let mut cum_table  = vec![0u16; PROB_SCALE as usize];
    for s in 0..256usize {
        let f = model.freq[s];
        let cf = model.cum[s];
        for j in cf..cf + f {
            sym_table[j as usize]  = s as u8;
            freq_table[j as usize] = f as u16;
            cum_table[j as usize]  = cf as u16;
        }
    }

    let mut pos = 0usize;
    let mut state = (compressed[pos] as u32) << 24
                  | (compressed[pos + 1] as u32) << 16
                  | (compressed[pos + 2] as u32) << 8
                  |  compressed[pos + 3] as u32;
    pos += 4;

    let mut output = vec![0u8; orig_len];
    for out in output.iter_mut() {
        let slot = (state & (PROB_SCALE - 1)) as usize;
        let sym  = sym_table[slot];
        let freq = freq_table[slot] as u32;
        let cum  = cum_table[slot] as u32;
        *out = sym;
        state = freq * (state >> PROB_BITS) + (state & (PROB_SCALE - 1)) - cum;
        while state < RANS_L && pos < compressed.len() {
            state = (state << 8) | compressed[pos] as u32;
            pos += 1;
        }
    }
    output
}

// ---------------------------------------------------------------------------
// VLQ symbol stream
// ---------------------------------------------------------------------------

/// Sign-fold: positive n → 2n, negative n → -2n-1.
/// Cast to i64 before doubling to avoid overflow for i32::MIN.
#[inline]
fn zigzag_fold(v: i32) -> u32 {
    let v64 = v as i64;
    if v64 >= 0 { (2 * v64) as u32 } else { (-2 * v64 - 1) as u32 }
}

/// Inverse zigzag fold.
#[inline]
fn zigzag_unfold(folded: u32) -> i32 {
    ((folded >> 1) as i32) ^ (-(folded as i32 & 1))
}

/// Emit a VLQ-encoded unsigned integer into `out`.
fn emit_vlq(out: &mut Vec<u8>, mut v: u32) {
    while v >= 128 {
        out.push(0x80 | (v as u8 & 0x7F));
        v >>= 7;
    }
    out.push(v as u8);
}

/// Encode quantized coefficients (in zigzag order) to VLQ+RLE byte stream.
pub fn coeffs_to_symbols(quant: &[i32; N3]) -> Vec<u8> {
    let zz = zigzag_order();
    let mut out = Vec::with_capacity(N3);
    let mut i = 0;
    while i < N3 {
        let val = quant[zz[i] as usize];
        if val == 0 {
            let mut run = 0usize;
            while i < N3 && quant[zz[i] as usize] == 0 {
                run += 1;
                i += 1;
            }
            while run > 0 {
                let r = run.min(256);
                out.push(0x00);
                out.push((r - 1) as u8);
                run -= r;
            }
        } else {
            let folded = zigzag_fold(val);
            if folded < 128 {
                out.push(folded as u8); // single byte, non-continuation
            } else {
                emit_vlq(&mut out, folded);
            }
            i += 1;
        }
    }
    out
}

/// Decode a VLQ+RLE byte stream back to quantized coefficients.
/// Returns Err if the stream is malformed.
pub fn symbols_to_coeffs(syms: &[u8]) -> Result<Box<[i32; N3]>, &'static str> {
    let zz = zigzag_order();
    let mut quant = Box::new([0i32; N3]);
    let mut si = 0;
    let mut ci = 0;
    while si < syms.len() && ci < N3 {
        let b = syms[si];
        si += 1;
        if b == 0x00 {
            // Zero run
            if si >= syms.len() { return Err("truncated zero run"); }
            let run = syms[si] as usize + 1;
            si += 1;
            let end = (ci + run).min(N3);
            while ci < end {
                quant[zz[ci] as usize] = 0;
                ci += 1;
            }
        } else if b & 0x80 != 0 {
            // Multi-byte VLQ
            let mut folded = (b & 0x7F) as u32;
            let mut shift = 7u32;
            loop {
                if si >= syms.len() { return Err("truncated VLQ"); }
                let cb = syms[si];
                si += 1;
                folded |= ((cb & 0x7F) as u32) << shift;
                shift += 7;
                if cb & 0x80 == 0 { break; }
            }
            quant[zz[ci] as usize] = zigzag_unfold(folded);
            ci += 1;
        } else {
            // Single byte (non-zero, continuation bit clear)
            quant[zz[ci] as usize] = zigzag_unfold(b as u32);
            ci += 1;
        }
    }
    Ok(quant)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_same(val: i32) -> Box<[i32; N3]> {
        Box::new([val; N3])
    }

    #[test]
    fn zigzag_fold_unfold() {
        for v in [-128i32, -1, 0, 1, 127, 1000, i32::MIN / 2, i32::MAX / 2] {
            let folded = zigzag_fold(v);
            assert_eq!(zigzag_unfold(folded), v, "fold/unfold for {v}");
        }
    }

    #[test]
    fn vlq_roundtrip_zero_block() {
        let quant = all_same(0);
        let syms = coeffs_to_symbols(&quant);
        let recovered = symbols_to_coeffs(&syms).unwrap();
        assert_eq!(*recovered, *quant);
    }

    #[test]
    fn vlq_roundtrip_nonzero() {
        let mut quant = all_same(0);
        quant[0] = 42;
        quant[100] = -7;
        quant[N3 - 1] = 300;
        let syms = coeffs_to_symbols(&quant);
        let recovered = symbols_to_coeffs(&syms).unwrap();
        assert_eq!(*recovered, *quant);
    }

    #[test]
    fn rans_roundtrip() {
        let data: Vec<u8> = (0u8..=255).cycle().take(1000).collect();
        let model = RansModel::build(&data);
        let compressed = rans_encode(&data, &model);
        let decoded = rans_decode(&compressed, &model, data.len());
        assert_eq!(decoded, data);
    }

    #[test]
    fn sparse_model_roundtrip() {
        let data: Vec<u8> = vec![1, 2, 3, 1, 2, 1, 0, 0, 0, 5];
        let model = RansModel::build(&data);
        let mut buf = Vec::new();
        model.write_sparse(&mut buf);
        let (model2, consumed) = RansModel::read_sparse(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(model.freq, model2.freq);
        assert_eq!(model.cum, model2.cum);
    }
}
