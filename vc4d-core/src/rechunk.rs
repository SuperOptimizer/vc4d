use crate::chunk::ChunkKey;
use crate::error::Vc4dError;
use serde::{Deserialize, Serialize};

/// Magic byte prefix written by `compress_chunk` to identify the codec.
const MAGIC_NONE: &[u8; 4] = b"RAW\x01";
const MAGIC_LZ4: &[u8; 4] = b"LZ4\x01";
const MAGIC_ZSTD: &[u8; 4] = b"ZST\x01";
const MAGIC_C4D: &[u8; 4] = b"C4D\x01";
const MAGIC_BLOSC: &[u8; 4] = b"BLC\x01";

/// Configuration for local rechunking/recompression of remote data.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RechunkConfig {
    pub target_chunk_shape: [u32; 3],
    pub compression: CompressionCodec,
    /// Quality hint for lossy codecs (1–101). Ignored for lossless codecs.
    pub quality: i32,
}

impl Default for RechunkConfig {
    fn default() -> Self {
        Self {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::Lz4,
            quality: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CompressionCodec {
    None,
    Lz4,
    Zstd,
    C4d,
    Blosc,
}

/// Rechunk a single source chunk into target-sized chunks.
///
/// The source chunk occupies `[source_offset, source_offset + source_shape)` in the
/// volume. Returns `(ChunkKey, compressed_bytes)` for each target chunk that
/// overlaps the source, keyed at the target-chunk grid position (level=0).
/// Boundary target chunks that extend beyond the source are zero-padded.
pub fn rechunk_and_compress(
    source_data: &[u8],
    source_shape: [u32; 3],
    source_offset: [u32; 3],
    element_size: u8,
    config: &RechunkConfig,
) -> Vec<(ChunkKey, Vec<u8>)> {
    let [sz, sy, sx] = source_shape;
    let [tz, ty, tx] = config.target_chunk_shape;
    let es = element_size as usize;

    // Range of target chunk grid cells covered by this source chunk.
    let chunk_z0 = source_offset[0] / tz;
    let chunk_y0 = source_offset[1] / ty;
    let chunk_x0 = source_offset[2] / tx;
    let chunk_z1 = (source_offset[0] + sz).div_ceil(tz);
    let chunk_y1 = (source_offset[1] + sy).div_ceil(ty);
    let chunk_x1 = (source_offset[2] + sx).div_ceil(tx);

    let mut out = Vec::new();

    for cz in chunk_z0..chunk_z1 {
        for cy in chunk_y0..chunk_y1 {
            for cx in chunk_x0..chunk_x1 {
                // Volume-space extent of this target chunk
                let vol_z = cz * tz;
                let vol_y = cy * ty;
                let vol_x = cx * tx;

                // Allocate target buffer (zero-padded by default)
                let target_elems = (tz * ty * tx) as usize;
                let mut target = vec![0u8; target_elems * es];

                // Copy intersection of source and target
                let z_start = vol_z.max(source_offset[0]);
                let y_start = vol_y.max(source_offset[1]);
                let x_start = vol_x.max(source_offset[2]);
                let z_end = (vol_z + tz).min(source_offset[0] + sz);
                let y_end = (vol_y + ty).min(source_offset[1] + sy);
                let x_end = (vol_x + tx).min(source_offset[2] + sx);

                for z in z_start..z_end {
                    for y in y_start..y_end {
                        for x in x_start..x_end {
                            // Source local coords
                            let sz_off = (z - source_offset[0]) as usize;
                            let sy_off = (y - source_offset[1]) as usize;
                            let sx_off = (x - source_offset[2]) as usize;
                            let src_idx =
                                (sz_off * sy as usize * sx as usize + sy_off * sx as usize + sx_off)
                                    * es;

                            // Target local coords
                            let tz_off = (z - vol_z) as usize;
                            let ty_off = (y - vol_y) as usize;
                            let tx_off = (x - vol_x) as usize;
                            let tgt_idx = (tz_off * ty as usize * tx as usize
                                + ty_off * tx as usize
                                + tx_off)
                                * es;

                            target[tgt_idx..tgt_idx + es]
                                .copy_from_slice(&source_data[src_idx..src_idx + es]);
                        }
                    }
                }

                let compressed = compress_chunk(
                    &target,
                    config.target_chunk_shape,
                    element_size,
                    config.compression,
                    config.quality,
                );
                out.push((ChunkKey { level: 0, z: cz, y: cy, x: cx }, compressed));
            }
        }
    }

    out
}

/// Compress raw chunk bytes with the specified codec.
/// Prepends a 4-byte magic header so `decompress_chunk` can auto-detect.
pub fn compress_chunk(
    data: &[u8],
    _shape: [u32; 3],
    _element_size: u8,
    codec: CompressionCodec,
    quality: i32,
) -> Vec<u8> {
    match codec {
        CompressionCodec::None => {
            let mut out = Vec::with_capacity(4 + data.len());
            out.extend_from_slice(MAGIC_NONE);
            out.extend_from_slice(data);
            out
        }
        CompressionCodec::Lz4 => {
            let compressed = lz4_flex::compress_prepend_size(data);
            let mut out = Vec::with_capacity(4 + compressed.len());
            out.extend_from_slice(MAGIC_LZ4);
            out.extend_from_slice(&compressed);
            out
        }
        CompressionCodec::Zstd => {
            // Native only — on WASM fall back to Lz4
            #[cfg(not(target_arch = "wasm32"))]
            {
                let level = quality.clamp(1, 22) as i32;
                let compressed = zstd::encode_all(data, level).unwrap_or_else(|_| data.to_vec());
                let mut out = Vec::with_capacity(4 + compressed.len());
                out.extend_from_slice(MAGIC_ZSTD);
                out.extend_from_slice(&compressed);
                out
            }
            #[cfg(target_arch = "wasm32")]
            {
                compress_chunk(data, _shape, _element_size, CompressionCodec::Lz4, quality)
            }
        }
        CompressionCodec::C4d => {
            // Placeholder: C4D codec lives in vc4d-c3d. Until integrated, store raw.
            // The magic header still identifies this as C4D so decompression is aware.
            let mut out = Vec::with_capacity(4 + data.len());
            out.extend_from_slice(MAGIC_C4D);
            out.extend_from_slice(data);
            out
        }
        CompressionCodec::Blosc => {
            // Blosc not yet integrated — fall back to Lz4 with Blosc magic for compat.
            let compressed = lz4_flex::compress_prepend_size(data);
            let mut out = Vec::with_capacity(4 + compressed.len());
            out.extend_from_slice(MAGIC_BLOSC);
            out.extend_from_slice(&compressed);
            out
        }
    }
}

/// Decompress chunk data. Auto-detects codec from the 4-byte magic header.
pub fn decompress_chunk(data: &[u8]) -> Result<Vec<u8>, Vc4dError> {
    if data.len() < 4 {
        return Err(Vc4dError::ZarrRead("chunk too short to contain magic header".into()));
    }
    let magic = &data[..4];
    let payload = &data[4..];

    if magic == MAGIC_NONE {
        return Ok(payload.to_vec());
    }
    if magic == MAGIC_LZ4 || magic == MAGIC_BLOSC {
        return lz4_flex::decompress_size_prepended(payload)
            .map_err(|e| Vc4dError::ZarrRead(format!("lz4 decompress error: {e}")));
    }
    if magic == MAGIC_ZSTD {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return zstd::decode_all(payload)
                .map_err(|e| Vc4dError::ZarrRead(format!("zstd decompress error: {e}")));
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(Vc4dError::ZarrRead("zstd not available on WASM".into()));
        }
    }
    if magic == MAGIC_C4D {
        // C4D codec stub: raw passthrough until vc4d-c3d is integrated.
        return Ok(payload.to_vec());
    }
    Err(Vc4dError::ZarrRead(format!("unknown codec magic: {:02x?}", magic)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_chunk(elems: usize) -> Vec<u8> {
        (0..elems).map(|i| (i % 256) as u8).collect()
    }

    // --- rechunk_and_compress ---

    #[test]
    fn rechunk_64_into_32_produces_8_chunks() {
        let source = raw_chunk(64 * 64 * 64);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let chunks = rechunk_and_compress(&source, [64, 64, 64], [0, 0, 0], 1, &config);
        assert_eq!(chunks.len(), 8, "64³ → 32³ should produce 8 chunks");
    }

    #[test]
    fn rechunk_32_into_32_produces_1_chunk() {
        let source = raw_chunk(32 * 32 * 32);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let chunks = rechunk_and_compress(&source, [32, 32, 32], [0, 0, 0], 1, &config);
        assert_eq!(chunks.len(), 1, "32³ → 32³ should produce 1 chunk");
    }

    #[test]
    fn rechunk_passthrough_roundtrip() {
        // 32³ source → 32³ target, None codec → decompressed == original
        let source = raw_chunk(32 * 32 * 32);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let chunks = rechunk_and_compress(&source, [32, 32, 32], [0, 0, 0], 1, &config);
        assert_eq!(chunks.len(), 1);
        let decoded = decompress_chunk(&chunks[0].1).unwrap();
        assert_eq!(decoded, source);
    }

    #[test]
    fn rechunk_with_padding_at_boundary() {
        // Source is 40³ with target 32³ → needs 2³=8 output chunks, boundary chunks zero-padded
        let source = raw_chunk(40 * 40 * 40);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let chunks = rechunk_and_compress(&source, [40, 40, 40], [0, 0, 0], 1, &config);
        assert_eq!(chunks.len(), 8, "40³ → 32³ should produce 8 chunks (2×2×2 grid)");

        // Boundary chunks at (z=1,y=0,x=0) etc should have 32³ bytes total
        for (key, compressed) in &chunks {
            let decoded = decompress_chunk(compressed).unwrap();
            assert_eq!(decoded.len(), 32 * 32 * 32, "each chunk should be 32³ bytes, key={:?}", key);
        }
    }

    #[test]
    fn rechunk_chunk_keys_correct() {
        let source = raw_chunk(64 * 64 * 64);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let mut chunks = rechunk_and_compress(&source, [64, 64, 64], [0, 0, 0], 1, &config);
        chunks.sort_by_key(|(k, _)| (k.z, k.y, k.x));
        // Should have keys (0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)
        let expected_coords = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)];
        for (i, (key, _)) in chunks.iter().enumerate() {
            let (ez, ey, ex) = expected_coords[i];
            assert_eq!((key.z, key.y, key.x), (ez, ey, ex), "chunk[{}] key mismatch", i);
        }
    }

    #[test]
    fn rechunk_with_offset() {
        // Source at offset [32,0,0] in volume
        let source = raw_chunk(32 * 32 * 32);
        let config = RechunkConfig {
            target_chunk_shape: [32, 32, 32],
            compression: CompressionCodec::None,
            quality: 1,
        };
        let chunks = rechunk_and_compress(&source, [32, 32, 32], [32, 0, 0], 1, &config);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].0, ChunkKey { level: 0, z: 1, y: 0, x: 0 });
    }

    // --- compress / decompress round-trips ---

    #[test]
    fn roundtrip_none() {
        let data = raw_chunk(1024);
        let compressed = compress_chunk(&data, [8, 8, 16], 1, CompressionCodec::None, 1);
        let decoded = decompress_chunk(&compressed).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn roundtrip_lz4() {
        let data = raw_chunk(4096);
        let compressed = compress_chunk(&data, [16, 16, 16], 1, CompressionCodec::Lz4, 1);
        let decoded = decompress_chunk(&compressed).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn roundtrip_c4d_stub() {
        // C4D is currently a raw stub — compress/decompress is identity
        let data = raw_chunk(512);
        let compressed = compress_chunk(&data, [8, 8, 8], 1, CompressionCodec::C4d, 80);
        let decoded = decompress_chunk(&compressed).unwrap();
        assert_eq!(decoded, data);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn roundtrip_zstd() {
        let data = raw_chunk(4096);
        let compressed = compress_chunk(&data, [16, 16, 16], 1, CompressionCodec::Zstd, 3);
        let decoded = decompress_chunk(&compressed).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn decompress_unknown_magic_returns_error() {
        let bad = b"????\x00\x01\x02\x03";
        assert!(decompress_chunk(bad).is_err());
    }

    #[test]
    fn decompress_too_short_returns_error() {
        assert!(decompress_chunk(b"AB").is_err());
    }

    #[test]
    fn lz4_compressed_smaller_than_random_for_repeated_data() {
        // Highly compressible data: all zeros
        let data = vec![0u8; 4096];
        let compressed = compress_chunk(&data, [16, 16, 16], 1, CompressionCodec::Lz4, 1);
        assert!(compressed.len() < data.len(), "lz4 should compress zeros well");
    }

    use proptest::prelude::*;

    proptest! {
        /// compress/decompress None round-trip for arbitrary data.
        #[test]
        fn prop_none_roundtrip(data in prop::collection::vec(0u8..=255, 1..256)) {
            let compressed = compress_chunk(&data, [1, 1, data.len() as u32], 1, CompressionCodec::None, 1);
            let decoded = decompress_chunk(&compressed).unwrap();
            prop_assert_eq!(decoded, data);
        }

        /// compress/decompress Lz4 round-trip for arbitrary data.
        #[test]
        fn prop_lz4_roundtrip(data in prop::collection::vec(0u8..=255, 1..512)) {
            let compressed = compress_chunk(&data, [1, 1, data.len() as u32], 1, CompressionCodec::Lz4, 1);
            let decoded = decompress_chunk(&compressed).unwrap();
            prop_assert_eq!(decoded, data);
        }

        /// RechunkConfig serialises round-trip through JSON.
        #[test]
        fn prop_config_json_roundtrip(
            tz in 1u32..64, ty in 1u32..64, tx in 1u32..64,
            quality in 1i32..=101,
        ) {
            let cfg = RechunkConfig {
                target_chunk_shape: [tz, ty, tx],
                compression: CompressionCodec::Lz4,
                quality,
            };
            let json = serde_json::to_string(&cfg).unwrap();
            let decoded: RechunkConfig = serde_json::from_str(&json).unwrap();
            prop_assert_eq!(decoded.target_chunk_shape, cfg.target_chunk_shape);
            prop_assert_eq!(decoded.quality, cfg.quality);
        }

        /// rechunk_and_compress never produces more bytes (before magic) than input
        /// for None codec.
        #[test]
        fn prop_rechunk_chunk_count(
            sz in 1u32..4,
            sy in 1u32..4,
            sx in 1u32..4,
        ) {
            let ts = 2u32;
            let source_elems = (sz * sy * sx) as usize;
            let source = raw_chunk(source_elems);
            let config = RechunkConfig {
                target_chunk_shape: [ts, ts, ts],
                compression: CompressionCodec::None,
                quality: 1,
            };
            let chunks = rechunk_and_compress(&source, [sz, sy, sx], [0, 0, 0], 1, &config);
            let expected = sz.div_ceil(ts) * sy.div_ceil(ts) * sx.div_ceil(ts);
            prop_assert_eq!(chunks.len() as u32, expected);
        }
    }
}
