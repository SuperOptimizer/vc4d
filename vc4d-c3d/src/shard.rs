/// C3T shard container: multiple 32³ compressed blocks with a random-access index.
///
/// Format:
///   Header (16 bytes):
///     magic[4]   = "C3T\x01"
///     quality[1] = u8  — bits 0-6: quality value (1-101); bit 7: FLAG_DC_DELTA
///     dtype[1]   = u8  (C3dElement::dtype_tag)
///     nz[2]      = u16 LE  (grid dimensions in blocks)
///     ny[2]      = u16 LE
///     nx[2]      = u16 LE
///     nblocks[4] = u32 LE
///   Index (nblocks × 8 bytes):
///     per block: offset[4] u32 LE, size[4] u32 LE
///     offsets are relative to the start of the data section (after index)
///   Data:
///     concatenated compressed C3D blocks (variable length)
///
/// Block ordering: raster order, x fastest (block_index = bz*ny*nx + by*nx + bx).
/// Boundary blocks (where the volume is not a multiple of 32) are zero-padded
/// before compression and should be cropped by the caller after decompression.
///
/// DC delta coding (FLAG_DC_DELTA = 0x80):
///   When enabled, inter-chunk prediction is applied to the DC coefficient
///   (quant[0]) in raster order. Each block stores (DC - prev_DC) instead of
///   the raw DC. This exploits spatial correlation across chunk boundaries for
///   smooth/low-frequency volumes, reducing entropy and improving compression.
///   NOTE: Random access with dc_delta=true requires decoding all preceding
///   blocks to reconstruct the cumulative DC sum — O(n) in block index.

use crate::{
    codec::decompress_tl,
    dct::{dct3d_forward_ws, dct3d_inverse_ws, quality_to_step, N, N3},
    element::C3dElement,
    entropy::{coeffs_to_symbols, rans_decode, rans_encode, symbols_to_coeffs, RansModel},
    quantize::{
        coeff_predict_forward, coeff_predict_inverse, rd_optimize, QuantTables,
    },
    Error,
};

const MAGIC: &[u8; 4] = b"C3T\x01";
const HEADER_SIZE: usize = 16;
const INDEX_ENTRY_SIZE: usize = 8; // offset(4) + size(4)
const BLOCK_SIZE: usize = N; // 32

/// Bit 7 of the quality byte signals inter-chunk DC delta coding.
const FLAG_DC_DELTA: u8 = 0x80;
/// Bits 0-6 hold the quality value (1-101 fits in 7 bits, max 0x65).
const QUALITY_MASK: u8 = 0x7F;

/// Shard header fields (without the full block data).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardHeader {
    pub quality: i32,
    pub dtype: u8,
    /// [nz, ny, nx] in blocks.
    pub grid: [u16; 3],
    pub num_blocks: u32,
    /// Whether inter-chunk DC delta coding is active.
    pub dc_delta: bool,
}

impl ShardHeader {
    /// Total voxel dimensions of the covered region.
    pub fn voxel_shape(&self) -> [u32; 3] {
        [
            self.grid[0] as u32 * BLOCK_SIZE as u32,
            self.grid[1] as u32 * BLOCK_SIZE as u32,
            self.grid[2] as u32 * BLOCK_SIZE as u32,
        ]
    }
}

/// Parse the 16-byte shard header. Returns `Err` on format mismatch.
pub fn read_header(data: &[u8]) -> Result<ShardHeader, Error> {
    if data.len() < HEADER_SIZE {
        return Err(Error::TruncatedHeader);
    }
    if &data[0..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    let quality_byte = data[4];
    let dc_delta     = quality_byte & FLAG_DC_DELTA != 0;
    let quality      = (quality_byte & QUALITY_MASK) as i32;
    let dtype        = data[5];
    let nz           = u16::from_le_bytes([data[6],  data[7]]);
    let ny           = u16::from_le_bytes([data[8],  data[9]]);
    let nx           = u16::from_le_bytes([data[10], data[11]]);
    let num_blocks   = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);

    let expected = nz as u32 * ny as u32 * nx as u32;
    if num_blocks != expected {
        return Err(Error::BadShardIndex);
    }
    Ok(ShardHeader { quality, dtype, grid: [nz, ny, nx], num_blocks, dc_delta })
}

/// Return (data_section_offset, block_offset_in_data, block_size) for a given block index.
/// Does not read block data.
fn block_location(shard: &[u8], hdr: &ShardHeader, block_index: usize) -> Result<(usize, usize, usize), Error> {
    if block_index >= hdr.num_blocks as usize {
        return Err(Error::BadShardIndex);
    }
    let index_start = HEADER_SIZE;
    let index_end   = index_start + hdr.num_blocks as usize * INDEX_ENTRY_SIZE;
    if shard.len() < index_end {
        return Err(Error::TruncatedHeader);
    }

    let entry_off = index_start + block_index * INDEX_ENTRY_SIZE;
    let blk_off  = u32::from_le_bytes(shard[entry_off..entry_off + 4].try_into().unwrap()) as usize;
    let blk_size = u32::from_le_bytes(shard[entry_off + 4..entry_off + 8].try_into().unwrap()) as usize;

    let data_start = index_end;
    if data_start + blk_off + blk_size > shard.len() {
        return Err(Error::TruncatedPayload);
    }
    Ok((data_start, blk_off, blk_size))
}

// ---------------------------------------------------------------------------
// DC delta helpers
// ---------------------------------------------------------------------------

/// Apply inter-chunk DC delta prediction (in-place, forward pass).
///
/// After this call, `quant_blocks[i][0]` = original_DC[i] - original_DC[i-1].
/// quant_blocks[0][0] is unchanged (reference block).
fn delta_encode_dc(quant_blocks: &mut [Box<[i32; N3]>]) {
    let mut prev_dc: i32 = 0;
    for quant in quant_blocks.iter_mut() {
        let dc = quant[0];
        quant[0] = dc.wrapping_sub(prev_dc);
        prev_dc = dc;
    }
}

/// Undo inter-chunk DC delta (in-place, inverse pass).
///
/// Reconstructs original DC coefficients from the delta-coded stream.
#[cfg(test)]
fn delta_decode_dc(quant_blocks: &mut [Box<[i32; N3]>]) {
    let mut cumsum: i32 = 0;
    for quant in quant_blocks.iter_mut() {
        cumsum = cumsum.wrapping_add(quant[0]);
        quant[0] = cumsum;
    }
}

// ---------------------------------------------------------------------------
// Block extraction helper
// ---------------------------------------------------------------------------

fn extract_block<T: C3dElement>(
    data: &[T],
    shape: [u32; 3],
    bz: usize,
    by: usize,
    bx: usize,
    buf: &mut [T; N3],
) {
    let [sz, sy, sx] = shape;
    let oz = bz * BLOCK_SIZE;
    let oy = by * BLOCK_SIZE;
    let ox = bx * BLOCK_SIZE;
    buf.fill(T::zero());
    for dz in 0..BLOCK_SIZE {
        let vz = oz + dz;
        if vz >= sz as usize { break; }
        for dy in 0..BLOCK_SIZE {
            let vy = oy + dy;
            if vy >= sy as usize { break; }
            for dx in 0..BLOCK_SIZE {
                let vx = ox + dx;
                if vx >= sx as usize { break; }
                let src = vz * sy as usize * sx as usize + vy * sx as usize + vx;
                let dst = dz * BLOCK_SIZE * BLOCK_SIZE + dy * BLOCK_SIZE + dx;
                buf[dst] = data[src];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Manual block encode/decode (used for DC-delta two-pass path)
// ---------------------------------------------------------------------------

/// Encode a quantized block to a C3D byte stream without touching quant[0].
/// Uses the same wire format as codec.rs: C3D\x04 + header + freq model + rANS data.
fn encode_quant_block(quant: &mut [i32; N3], quality: i32, dtype_tag: u8) -> Vec<u8> {
    // Apply intra-block coefficient prediction (zigzag delta on low-freq band)
    coeff_predict_forward(quant);

    let symbols = coeffs_to_symbols(quant);
    let model = RansModel::build(&symbols);
    let rans_data = rans_encode(&symbols, &model);

    // Build header matching codec.rs pack_header()
    const FLAG_COEFF_PRED: u8 = 0x20;
    const FLAG_SPARSE: u8 = 0x10;
    const HEADER_FIXED: usize = 16;

    let mut out = Vec::with_capacity(HEADER_FIXED + 1 + 256 + rans_data.len());
    out.push(b'C'); out.push(b'3'); out.push(b'D'); out.push(0x04);
    out.push(quality as u8);
    out.push(0u8); // transform = DCT
    out.push(0u8); // mode = lossy
    out.push(FLAG_COEFF_PRED | FLAG_SPARSE);
    out.extend_from_slice(&(symbols.len() as u32).to_le_bytes());
    out.extend_from_slice(&(rans_data.len() as u32).to_le_bytes());
    out.push(dtype_tag);
    model.write_sparse(&mut out);
    out.extend_from_slice(&rans_data);
    out
}

/// Decode a C3D byte stream to quantized coefficients (inverse of encode_quant_block).
fn decode_quant_block(compressed: &[u8]) -> Result<Box<[i32; N3]>, Error> {
    const HEADER_FIXED: usize = 16;
    const FLAG_COEFF_PRED: u8 = 0x20;

    if compressed.len() < HEADER_FIXED + 2 {
        return Err(Error::TruncatedHeader);
    }
    if &compressed[0..3] != b"C3D" || compressed[3] != 0x04 {
        return Err(Error::BadMagic);
    }
    let flags = compressed[7];
    let coeff_pred = flags & FLAG_COEFF_PRED != 0;
    let sym_len = u32::from_le_bytes(compressed[8..12].try_into().unwrap()) as usize;
    let rans_len = u32::from_le_bytes(compressed[12..16].try_into().unwrap()) as usize;

    if sym_len > N3 * 6 { return Err(Error::BadSymLen); }

    // Skip dtype tag and read sparse freq model
    let mut pos = HEADER_FIXED + 1;
    let (model, consumed) = RansModel::read_sparse(&compressed[pos..])
        .ok_or(Error::BadFreqTable)?;
    pos += consumed;

    if pos + rans_len > compressed.len() { return Err(Error::TruncatedPayload); }
    let rans_bytes = &compressed[pos..pos + rans_len];
    let sym_bytes = rans_decode(rans_bytes, &model, sym_len);

    let mut quant = symbols_to_coeffs(&sym_bytes)
        .map_err(|_| Error::BadSymbolStream)?;

    if coeff_pred {
        coeff_predict_inverse(&mut quant);
    }
    Ok(quant)
}

/// Reconstruct voxels from quantized block.
fn reconstruct_block<T: C3dElement>(
    quant: &[i32; N3],
    qtable: &[f64; N3],
) -> Vec<T> {
    let mut coeffs = Box::new([0.0f64; N3]);
    let mut tmp = Box::new([0.0f64; N3]);
    for i in 0..N3 {
        coeffs[i] = quant[i] as f64 * qtable[i];
    }
    dct3d_inverse_ws(&mut coeffs, &mut tmp);

    let out_min = T::min_val();
    let out_max = T::max_val();
    let mid = (out_min + out_max) / 2.0;
    coeffs.iter()
        .map(|&v| T::from_f64((v + mid).clamp(out_min, out_max)))
        .collect()
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Compress a contiguous volume region into a C3T shard.
///
/// `data` is laid out z-major (index = z*sy*sx + y*sx + x).
/// `shape` = [sz, sy, sx] in voxels. The volume is tiled into 32³ blocks;
/// boundary blocks are zero-padded before compression.
///
/// When `dc_delta = true`, inter-chunk DC delta prediction is applied across
/// all blocks in raster order before entropy coding. This typically reduces
/// output size 5-15% for smooth/low-frequency volumes (tomographic data).
/// The FLAG_DC_DELTA bit (0x80) is set in the quality byte of the header.
pub fn compress_shard<T: C3dElement>(
    data: &[T],
    shape: [u32; 3],
    quality: i32,
    dc_delta: bool,
) -> Result<Vec<u8>, Error> {
    let [sz, sy, sx] = shape;
    if data.len() != sz as usize * sy as usize * sx as usize {
        return Err(Error::BadInputLen {
            got: data.len(),
            expected: sz as usize * sy as usize * sx as usize,
        });
    }

    let nz = sz.div_ceil(BLOCK_SIZE as u32) as usize;
    let ny = sy.div_ceil(BLOCK_SIZE as u32) as usize;
    let nx = sx.div_ceil(BLOCK_SIZE as u32) as usize;
    let nblocks = nz * ny * nx;

    let quality = quality.clamp(1, 101);
    // Quality 1-101 fits in 7 bits (max 0x65). Bit 7 is safe for FLAG_DC_DELTA.
    debug_assert!(quality <= 0x7F, "quality must fit in 7 bits");

    let compressed_blocks = if dc_delta {
        compress_blocks_with_dc_delta::<T>(data, shape, [nz, ny, nx], quality)?
    } else {
        compress_blocks_independent::<T>(data, shape, [nz, ny, nx], quality)?
    };

    // Build shard binary
    let total_data: usize = compressed_blocks.iter().map(|b| b.len()).sum();
    let index_size = nblocks * INDEX_ENTRY_SIZE;
    let mut out = Vec::with_capacity(HEADER_SIZE + index_size + total_data);

    // Header: encode quality with FLAG_DC_DELTA in bit 7
    let quality_byte = if dc_delta {
        (quality as u8) | FLAG_DC_DELTA
    } else {
        quality as u8
    };
    out.extend_from_slice(MAGIC);
    out.push(quality_byte);
    out.push(T::dtype_tag());
    out.extend_from_slice(&(nz as u16).to_le_bytes());
    out.extend_from_slice(&(ny as u16).to_le_bytes());
    out.extend_from_slice(&(nx as u16).to_le_bytes());
    out.extend_from_slice(&(nblocks as u32).to_le_bytes());

    // Index: compute cumulative offsets
    let mut offset: u32 = 0;
    for b in &compressed_blocks {
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        offset += b.len() as u32;
    }

    // Data
    for b in &compressed_blocks {
        out.extend_from_slice(b);
    }

    Ok(out)
}

/// Phase 1+2+3: extract all blocks, DCT+quantize, delta-encode DC, entropy-code.
fn compress_blocks_with_dc_delta<T: C3dElement>(
    data: &[T],
    shape: [u32; 3],
    grid: [usize; 3],
    quality: i32,
) -> Result<Vec<Vec<u8>>, Error> {
    let [nz, ny, nx] = grid;
    let nblocks = nz * ny * nx;
    let effective_quality = if quality == 101 { 100 } else { quality };
    let step = quality_to_step(effective_quality);
    let qtables = QuantTables::new(step);

    let out_min = T::min_val();
    let out_max = T::max_val();
    let mid = (out_min + out_max) / 2.0;

    // Phase 1: DCT + quantize all blocks
    let mut quant_blocks: Vec<Box<[i32; N3]>> = Vec::with_capacity(nblocks);
    let mut block_buf = [T::zero(); N3];
    let mut coeffs = Box::new([0.0f64; N3]);
    let mut tmp = Box::new([0.0f64; N3]);

    for bz in 0..nz {
        for by in 0..ny {
            for bx in 0..nx {
                extract_block(data, shape, bz, by, bx, &mut block_buf);
                for (i, &v) in block_buf.iter().enumerate() {
                    coeffs[i] = v.to_f64() - mid;
                }
                dct3d_forward_ws(&mut coeffs, &mut tmp);
                let mut quant = crate::quantize::quantize_volume(&coeffs, &qtables);
                rd_optimize(&coeffs, &mut quant, &qtables.qtable, step * step * 0.8);
                quant_blocks.push(quant);
            }
        }
    }

    // Phase 2: delta-encode DC coefficients across all blocks
    delta_encode_dc(&mut quant_blocks);

    // Phase 3: entropy-code each block (with intra-block coeff prediction)
    let dtype_tag = T::dtype_tag();
    let compressed: Vec<Vec<u8>> = quant_blocks
        .iter_mut()
        .map(|quant| encode_quant_block(quant, quality, dtype_tag))
        .collect();

    Ok(compressed)
}

/// Simple path: compress each block independently with compress_tl.
fn compress_blocks_independent<T: C3dElement>(
    data: &[T],
    shape: [u32; 3],
    grid: [usize; 3],
    quality: i32,
) -> Result<Vec<Vec<u8>>, Error> {
    let [nz, ny, nx] = grid;
    let [sz, sy, sx] = shape;
    let mut compressed_blocks = Vec::with_capacity(nz * ny * nx);
    let mut block_buf = vec![T::zero(); N * N * N];

    for bz in 0..nz {
        for by in 0..ny {
            for bx in 0..nx {
                block_buf.fill(T::zero());
                let oz = bz * BLOCK_SIZE;
                let oy = by * BLOCK_SIZE;
                let ox = bx * BLOCK_SIZE;
                for dz in 0..BLOCK_SIZE {
                    let vz = oz + dz;
                    if vz >= sz as usize { break; }
                    for dy in 0..BLOCK_SIZE {
                        let vy = oy + dy;
                        if vy >= sy as usize { break; }
                        for dx in 0..BLOCK_SIZE {
                            let vx = ox + dx;
                            if vx >= sx as usize { break; }
                            let src = vz * sy as usize * sx as usize + vy * sx as usize + vx;
                            let dst = dz * BLOCK_SIZE * BLOCK_SIZE + dy * BLOCK_SIZE + dx;
                            block_buf[dst] = data[src];
                        }
                    }
                }
                let c = crate::codec::compress_tl(&block_buf, quality)?;
                compressed_blocks.push(c);
            }
        }
    }
    Ok(compressed_blocks)
}

/// Decompress a single block from a shard by index (random access).
///
/// When `dc_delta` is set in the shard header, all preceding blocks must be
/// decoded to reconstruct the cumulative DC sum. This is O(block_index) in time.
pub fn decompress_block<T: C3dElement>(shard: &[u8], block_index: usize) -> Result<Vec<T>, Error> {
    let hdr = read_header(shard)?;

    if !hdr.dc_delta {
        // Fast path: true random access
        let (data_start, blk_off, blk_size) = block_location(shard, &hdr, block_index)?;
        let compressed = &shard[data_start + blk_off..data_start + blk_off + blk_size];
        return decompress_tl::<T>(compressed);
    }

    // DC delta path: decode blocks 0..=block_index to reconstruct cumulative DC
    let effective_quality = if hdr.quality == 101 { 100 } else { hdr.quality };
    let qtable = QuantTables::dequant_only(quality_to_step(effective_quality));

    let mut cumsum_dc: i32 = 0;
    let mut result = Vec::new();

    for bi in 0..=block_index {
        let (data_start, blk_off, blk_size) = block_location(shard, &hdr, bi)?;
        let compressed = &shard[data_start + blk_off..data_start + blk_off + blk_size];
        let mut quant = decode_quant_block(compressed)?;
        // Undo DC delta: reconstruct original DC from cumulative sum
        cumsum_dc = cumsum_dc.wrapping_add(quant[0]);
        quant[0] = cumsum_dc;

        if bi == block_index {
            result = reconstruct_block::<T>(&quant, &qtable);
        }
    }

    Ok(result)
}

/// Decompress all blocks and reassemble into a contiguous volume.
///
/// Returns `(data, shape)` where `shape = [sz, sy, sx]` is in voxels
/// (always a multiple of 32 — caller crops to original dimensions if needed).
pub fn decompress_all<T: C3dElement>(shard: &[u8]) -> Result<(Vec<T>, [u32; 3]), Error> {
    let hdr = read_header(shard)?;
    let [_nz, ny, nx] = hdr.grid;
    let [sz, sy, sx] = hdr.voxel_shape();

    let mut out = vec![T::zero(); sz as usize * sy as usize * sx as usize];

    if hdr.dc_delta {
        // DC delta path: decode all blocks in order, accumulating DC sum
        let effective_quality = if hdr.quality == 101 { 100 } else { hdr.quality };
        let qtable = QuantTables::dequant_only(quality_to_step(effective_quality));
        let mut cumsum_dc: i32 = 0;

        for bi in 0..hdr.num_blocks as usize {
            let (data_start, blk_off, blk_size) = block_location(shard, &hdr, bi)?;
            let compressed = &shard[data_start + blk_off..data_start + blk_off + blk_size];
            let mut quant = decode_quant_block(compressed)?;
            cumsum_dc = cumsum_dc.wrapping_add(quant[0]);
            quant[0] = cumsum_dc;

            let block_data = reconstruct_block::<T>(&quant, &qtable);
            copy_block_to_volume(&block_data, &mut out, bi, [ny, nx], [sy, sx]);
        }
    } else {
        for bi in 0..hdr.num_blocks as usize {
            let block_data: Vec<T> = decompress_block(shard, bi)?;
            if block_data.len() != N * N * N {
                return Err(Error::BadInputLen { got: block_data.len(), expected: N * N * N });
            }
            copy_block_to_volume(&block_data, &mut out, bi, [ny, nx], [sy, sx]);
        }
    }

    Ok((out, [sz, sy, sx]))
}

/// Copy a decompressed 32³ block into the output volume at the correct position.
fn copy_block_to_volume<T: C3dElement>(
    block_data: &[T],
    out: &mut [T],
    bi: usize,
    grid_ny_nx: [u16; 2],
    vol_sy_sx: [u32; 2],
) {
    let [ny, nx] = grid_ny_nx;
    let [sy, sx] = vol_sy_sx;
    let bz = bi / (ny as usize * nx as usize);
    let by = (bi / nx as usize) % ny as usize;
    let bx = bi % nx as usize;
    let oz = bz * BLOCK_SIZE;
    let oy = by * BLOCK_SIZE;
    let ox = bx * BLOCK_SIZE;

    for dz in 0..BLOCK_SIZE {
        for dy in 0..BLOCK_SIZE {
            for dx in 0..BLOCK_SIZE {
                let src = dz * BLOCK_SIZE * BLOCK_SIZE + dy * BLOCK_SIZE + dx;
                let dst = (oz + dz) * sy as usize * sx as usize
                        + (oy + dy) * sx as usize
                        + (ox + dx);
                out[dst] = block_data[src];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dct::N3;

    fn gradient_volume(sz: usize, sy: usize, sx: usize) -> Vec<u8> {
        (0..sz * sy * sx)
            .map(|i| ((i * 255) / (sz * sy * sx)) as u8)
            .collect()
    }

    /// Smooth volume: slowly-varying values that benefit from DC delta coding.
    fn smooth_volume(sz: usize, sy: usize, sx: usize) -> Vec<u8> {
        (0..sz * sy * sx)
            .map(|i| {
                let z = i / (sy * sx);
                let y = (i / sx) % sy;
                let x = i % sx;
                // Low-frequency: DC-dominant signal
                let v = 128.0 + 50.0 * ((z as f64 / sz as f64) + (y as f64 / sy as f64) + (x as f64 / sx as f64)) / 3.0;
                v.clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    #[test]
    fn header_parse_no_delta() {
        let vol = gradient_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, false).unwrap();
        let hdr = read_header(&shard).unwrap();
        assert_eq!(hdr.grid, [2, 2, 2]);
        assert_eq!(hdr.num_blocks, 8);
        assert_eq!(hdr.quality, 80);
        assert!(!hdr.dc_delta);
    }

    #[test]
    fn header_parse_with_delta() {
        let vol = gradient_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, true).unwrap();
        let hdr = read_header(&shard).unwrap();
        assert_eq!(hdr.quality, 80);
        assert!(hdr.dc_delta);
    }

    #[test]
    fn shard_roundtrip_64cube() {
        let vol = gradient_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, false).unwrap();
        let (recovered, shape) = decompress_all::<u8>(&shard).unwrap();
        assert_eq!(shape, [64, 64, 64]);
        assert_eq!(recovered.len(), vol.len());

        let mse: f64 = vol.iter().zip(recovered.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / vol.len() as f64;
        if mse > 0.0 {
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            assert!(psnr > 30.0, "shard PSNR = {psnr:.1}dB at quality=80");
        }
    }

    #[test]
    fn delta_roundtrip_64cube() {
        let vol = gradient_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, true).unwrap();
        let (recovered, shape) = decompress_all::<u8>(&shard).unwrap();
        assert_eq!(shape, [64, 64, 64]);
        assert_eq!(recovered.len(), vol.len());

        let mse: f64 = vol.iter().zip(recovered.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum::<f64>() / vol.len() as f64;
        if mse > 0.0 {
            let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
            assert!(psnr > 25.0, "delta shard PSNR = {psnr:.1}dB at quality=80");
        }
    }

    #[test]
    fn delta_smaller_for_smooth_data() {
        // Smooth, slowly-varying data should compress better with DC delta.
        let vol = smooth_volume(64, 64, 64);
        let no_delta = compress_shard::<u8>(&vol, [64, 64, 64], 70, false).unwrap();
        let with_delta = compress_shard::<u8>(&vol, [64, 64, 64], 70, true).unwrap();
        // DC delta should produce equal-or-smaller output for smooth data
        assert!(
            with_delta.len() <= no_delta.len(),
            "dc_delta={} no_delta={} — expected delta to be smaller for smooth data",
            with_delta.len(),
            no_delta.len()
        );
    }

    #[test]
    fn delta_random_access_block() {
        let vol = smooth_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, true).unwrap();

        // decompress_all and decompress_block must agree for every block
        let (all, _) = decompress_all::<u8>(&shard).unwrap();
        let hdr = read_header(&shard).unwrap();

        for bi in 0..hdr.num_blocks as usize {
            let block = decompress_block::<u8>(&shard, bi).unwrap();
            assert_eq!(block.len(), N3);

            let [ny, nx] = [hdr.grid[1] as usize, hdr.grid[2] as usize];
            let bz = bi / (ny * nx);
            let by = (bi / nx) % ny;
            let bx = bi % nx;
            let oz = bz * 32;
            let oy = by * 32;
            let ox = bx * 32;
            for dz in 0..32 {
                for dy in 0..32 {
                    for dx in 0..32 {
                        let bsrc = dz * 32 * 32 + dy * 32 + dx;
                        let vsrc = (oz + dz) * 64 * 64 + (oy + dy) * 64 + (ox + dx);
                        assert_eq!(block[bsrc], all[vsrc],
                            "mismatch bi={bi} at block[{bsrc}]");
                    }
                }
            }
        }
    }

    #[test]
    fn flag_byte_encoding() {
        // quality=50, dc_delta=true → quality byte should be 50 | 0x80 = 0xB2
        let vol = gradient_volume(32, 32, 32);
        let shard = compress_shard::<u8>(&vol, [32, 32, 32], 50, true).unwrap();
        // quality byte is at offset 4
        assert_eq!(shard[4], 50u8 | FLAG_DC_DELTA);

        // dc_delta=false → quality byte is just the quality
        let shard2 = compress_shard::<u8>(&vol, [32, 32, 32], 50, false).unwrap();
        assert_eq!(shard2[4], 50u8);
    }

    #[test]
    fn backwards_compat_no_delta_flag() {
        // A shard without FLAG_DC_DELTA should parse with dc_delta=false
        // and decompress correctly using the original code path.
        let vol = gradient_volume(32, 32, 32);
        let shard = compress_shard::<u8>(&vol, [32, 32, 32], 80, false).unwrap();
        let hdr = read_header(&shard).unwrap();
        assert!(!hdr.dc_delta);
        let (recovered, _) = decompress_all::<u8>(&shard).unwrap();
        assert_eq!(recovered.len(), vol.len());
    }

    #[test]
    fn random_access_block_no_delta() {
        let vol = gradient_volume(64, 64, 64);
        let shard = compress_shard::<u8>(&vol, [64, 64, 64], 80, false).unwrap();

        // Block 5 (0-indexed): bz=0, by=1, bx=1 in a 2×2×2 grid
        let block5: Vec<u8> = decompress_block(&shard, 5).unwrap();
        assert_eq!(block5.len(), N3);

        // Decompress all, extract block 5 region, compare
        let (all, _) = decompress_all::<u8>(&shard).unwrap();
        let bz = 5 / (2 * 2);
        let by = (5 / 2) % 2;
        let bx = 5 % 2;
        let oz = bz * 32;
        let oy = by * 32;
        let ox = bx * 32;
        for dz in 0..32 {
            for dy in 0..32 {
                for dx in 0..32 {
                    let bi = dz * 32 * 32 + dy * 32 + dx;
                    let vi = (oz + dz) * 64 * 64 + (oy + dy) * 64 + (ox + dx);
                    assert_eq!(block5[bi], all[vi], "mismatch at block5[{bi}]");
                }
            }
        }
    }

    #[test]
    fn non_multiple_of_32() {
        // 48³ volume = 2×2×2 blocks but boundary blocks are partially padded
        let vol = gradient_volume(48, 48, 48);
        let shard = compress_shard::<u8>(&vol, [48, 48, 48], 70, false).unwrap();
        let hdr = read_header(&shard).unwrap();
        assert_eq!(hdr.grid, [2, 2, 2]);
        let (recovered, shape) = decompress_all::<u8>(&shard).unwrap();
        assert_eq!(shape, [64, 64, 64]);
        // The original 48³ region should round-trip (within lossy tolerance)
        let mut errs = 0u32;
        for z in 0..48usize {
            for y in 0..48usize {
                for x in 0..48usize {
                    let src = z * 48 * 48 + y * 48 + x;
                    let dst = z * 64 * 64 + y * 64 + x;
                    if (vol[src] as i32 - recovered[dst] as i32).abs() > 15 {
                        errs += 1;
                    }
                }
            }
        }
        let total = 48 * 48 * 48u32;
        assert!(errs < total / 100, "too many large errors: {errs}/{total}");
    }

    #[test]
    fn bad_magic_returns_error() {
        let result = read_header(&[0u8; 32]);
        assert!(matches!(result, Err(Error::BadMagic)));
    }

    #[test]
    fn block_index_out_of_range() {
        let vol = gradient_volume(32, 32, 32);
        let shard = compress_shard::<u8>(&vol, [32, 32, 32], 80, false).unwrap();
        let result = decompress_block::<u8>(&shard, 99);
        assert!(matches!(result, Err(Error::BadShardIndex)));
    }

    #[test]
    fn delta_encode_decode_roundtrip() {
        // Unit test for the delta helper functions
        let n = 8usize;
        let mut blocks: Vec<Box<[i32; N3]>> = (0..n)
            .map(|i| {
                let mut b = Box::new([0i32; N3]);
                b[0] = (i * 10) as i32; // monotonically increasing DC
                b
            })
            .collect();
        let original_dcs: Vec<i32> = blocks.iter().map(|b| b[0]).collect();

        delta_encode_dc(&mut blocks);
        // After forward delta: block[0][0] unchanged, block[i][0] = orig[i] - orig[i-1]
        assert_eq!(blocks[0][0], original_dcs[0]);
        for i in 1..n {
            assert_eq!(blocks[i][0], original_dcs[i] - original_dcs[i - 1]);
        }

        delta_decode_dc(&mut blocks);
        // After inverse: should be back to original
        for i in 0..n {
            assert_eq!(blocks[i][0], original_dcs[i], "mismatch at block {i}");
        }
    }
}
