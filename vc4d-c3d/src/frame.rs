use crate::error::C4DError;

/// Wire-format size of a C4DFrame header (before data payload).
pub const FRAME_HEADER_SIZE: usize = 20;

/// A single compressed chunk in a C4D stream.
///
/// Wire layout:
/// ```text
/// offset  size  field
///      0     1  level
///      1     3  pad (0)
///      4    12  chunk_idx[3]  (x, y, z as u32 LE)
///     16     4  data_len      (u32 LE)
///     20  data_len  data
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct C4DFrame {
    /// Pyramid level (0 = full resolution).
    pub level: u8,
    /// Chunk position in the level grid: [x, y, z].
    pub chunk_idx: [u32; 3],
    /// Compressed voxel data for this chunk.
    pub data: Vec<u8>,
}

impl C4DFrame {
    /// Serialize to bytes (20-byte header + data).
    pub fn encode(&self) -> Vec<u8> {
        let data_len = self.data.len() as u32;
        let mut out = Vec::with_capacity(FRAME_HEADER_SIZE + self.data.len());
        out.push(self.level);
        out.extend_from_slice(&[0u8; 3]); // pad
        for &idx in &self.chunk_idx {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Parse a frame from bytes. Consumes exactly `FRAME_HEADER_SIZE + data_len` bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, C4DError> {
        if bytes.len() < FRAME_HEADER_SIZE {
            return Err(C4DError::TruncatedFrame { need: FRAME_HEADER_SIZE, got: bytes.len() });
        }
        let level = bytes[0];
        // bytes[1..4] = pad, ignored
        let chunk_idx = [
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        ];
        let data_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let needed = FRAME_HEADER_SIZE + data_len;
        if bytes.len() < needed {
            return Err(C4DError::TruncatedFrame { need: needed, got: bytes.len() });
        }
        let data = bytes[FRAME_HEADER_SIZE..needed].to_vec();
        Ok(C4DFrame { level, chunk_idx, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn example_frame() -> C4DFrame {
        C4DFrame {
            level: 2,
            chunk_idx: [3, 7, 1],
            data: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF],
        }
    }

    // ── unit tests ──────────────────────────────────────────────────────────

    #[test]
    fn encode_size_is_header_plus_data() {
        let f = example_frame();
        assert_eq!(f.encode().len(), FRAME_HEADER_SIZE + f.data.len());
    }

    #[test]
    fn roundtrip_all_fields() {
        let f = example_frame();
        let decoded = C4DFrame::decode(&f.encode()).unwrap();
        assert_eq!(decoded, f);
    }

    #[test]
    fn roundtrip_empty_data() {
        let f = C4DFrame { level: 0, chunk_idx: [0, 0, 0], data: vec![] };
        let decoded = C4DFrame::decode(&f.encode()).unwrap();
        assert_eq!(decoded, f);
    }

    #[test]
    fn decode_truncated_header_returns_error() {
        let bytes = example_frame().encode();
        let err = C4DFrame::decode(&bytes[..10]).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedFrame { need: 20, got: 10 }));
    }

    #[test]
    fn decode_empty_returns_error() {
        let err = C4DFrame::decode(&[]).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedFrame { need: 20, got: 0 }));
    }

    #[test]
    fn decode_truncated_data_returns_error() {
        let f = C4DFrame { level: 0, chunk_idx: [0, 0, 0], data: vec![1u8; 100] };
        let bytes = f.encode();
        // Drop the last 50 bytes of data
        let err = C4DFrame::decode(&bytes[..bytes.len() - 50]).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedFrame { need: 120, got: 70 }));
    }

    #[test]
    fn pad_bytes_ignored_on_decode() {
        let mut bytes = example_frame().encode();
        bytes[1] = 0xFF;
        bytes[2] = 0xFF;
        bytes[3] = 0xFF;
        assert!(C4DFrame::decode(&bytes).is_ok());
    }

    #[test]
    fn level_max_value_roundtrips() {
        let f = C4DFrame { level: 255, chunk_idx: [u32::MAX, u32::MAX, u32::MAX], data: vec![] };
        let decoded = C4DFrame::decode(&f.encode()).unwrap();
        assert_eq!(decoded.level, 255);
        assert_eq!(decoded.chunk_idx, [u32::MAX, u32::MAX, u32::MAX]);
    }

    #[test]
    fn decode_ignores_trailing_bytes() {
        let mut bytes = example_frame().encode();
        bytes.extend_from_slice(&[0xFF; 64]);
        // Should succeed, consuming only FRAME_HEADER_SIZE + data_len bytes
        assert!(C4DFrame::decode(&bytes).is_ok());
    }

    // ── property tests ──────────────────────────────────────────────────────

    proptest! {
        // Encode→decode round-trip for arbitrary frames.
        #[test]
        fn prop_frame_roundtrip(
            level in 0u8..=255,
            cx in 0u32..65536,
            cy in 0u32..65536,
            cz in 0u32..65536,
            data in proptest::collection::vec(0u8..=255, 0..512),
        ) {
            let f = C4DFrame { level, chunk_idx: [cx, cy, cz], data };
            let decoded = C4DFrame::decode(&f.encode()).unwrap();
            prop_assert_eq!(decoded, f);
        }

        // encode().len() == FRAME_HEADER_SIZE + data.len() always.
        #[test]
        fn prop_encode_len(data in proptest::collection::vec(0u8..=255, 0..256)) {
            let f = C4DFrame { level: 0, chunk_idx: [0, 0, 0], data: data.clone() };
            prop_assert_eq!(f.encode().len(), FRAME_HEADER_SIZE + data.len());
        }

        // Truncated input (< FRAME_HEADER_SIZE) always errors with TruncatedFrame.
        #[test]
        fn prop_truncated_frame_header(len in 0usize..20) {
            let bytes = example_frame().encode();
            let err = C4DFrame::decode(&bytes[..len]).unwrap_err();
            let is_truncated = matches!(err, C4DError::TruncatedFrame { need: 20, .. });
            prop_assert!(is_truncated);
        }
    }
}
