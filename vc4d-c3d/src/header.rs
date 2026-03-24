use crate::error::C4DError;

pub const MAGIC: [u8; 4] = *b"C4D\x01";
pub const CURRENT_VERSION: u8 = 1;

/// Wire-format size of a serialized C4DHeader.
pub const HEADER_SIZE: usize = 32;

/// Voxel data type stored in a C4D stream.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    U8  = 0,
    U16 = 1,
    U32 = 2,
    I8  = 3,
    I16 = 4,
    I32 = 5,
    F32 = 6,
}

impl Dtype {
    /// Bytes per voxel element.
    pub fn bytes_per_element(self) -> usize {
        match self {
            Dtype::U8  | Dtype::I8  => 1,
            Dtype::U16 | Dtype::I16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
        }
    }
}

impl TryFrom<u8> for Dtype {
    type Error = C4DError;
    fn try_from(v: u8) -> Result<Self, C4DError> {
        match v {
            0 => Ok(Dtype::U8),
            1 => Ok(Dtype::U16),
            2 => Ok(Dtype::U32),
            3 => Ok(Dtype::I8),
            4 => Ok(Dtype::I16),
            5 => Ok(Dtype::I32),
            6 => Ok(Dtype::F32),
            _ => Err(C4DError::UnknownDtype(v)),
        }
    }
}

/// C4D stream header (32 bytes on the wire).
///
/// Wire layout (all multi-byte integers little-endian):
/// ```text
/// offset  size  field
///      0     4  MAGIC ("C4D\x01")
///      4     1  version
///      5     1  dtype
///      6     1  levels
///      7     1  pad (0)
///      8    12  dims[3]   (x, y, z as u32 LE)
///     20    12  chunk_shape[3]
/// total: 32 bytes
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct C4DHeader {
    pub version: u8,
    pub dtype: Dtype,
    /// Pyramid levels (1 = no pyramid; full resolution only).
    pub levels: u8,
    /// Volume dimensions at level 0 in voxels: [x, y, z].
    pub dims: [u32; 3],
    /// Chunk shape in voxels: [x, y, z].
    pub chunk_shape: [u32; 3],
}

impl C4DHeader {
    /// Serialize to 32 bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_SIZE);
        out.extend_from_slice(&MAGIC);
        out.push(self.version);
        out.push(self.dtype as u8);
        out.push(self.levels);
        out.push(0u8); // pad
        for &d in &self.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for &c in &self.chunk_shape {
            out.extend_from_slice(&c.to_le_bytes());
        }
        debug_assert_eq!(out.len(), HEADER_SIZE);
        out
    }

    /// Parse from bytes. Requires at least 32 bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, C4DError> {
        if bytes.len() < HEADER_SIZE {
            return Err(C4DError::TruncatedHeader { need: HEADER_SIZE, got: bytes.len() });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != MAGIC {
            return Err(C4DError::BadMagic(magic));
        }
        let version = bytes[4];
        if version != CURRENT_VERSION {
            return Err(C4DError::UnsupportedVersion(version));
        }
        let dtype = Dtype::try_from(bytes[5])?;
        let levels = bytes[6];
        // bytes[7] = pad, ignored

        let dims = [
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        ];
        let chunk_shape = [
            u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
        ];
        Ok(C4DHeader { version, dtype, levels, dims, chunk_shape })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn example_header() -> C4DHeader {
        C4DHeader {
            version: CURRENT_VERSION,
            dtype: Dtype::U16,
            levels: 3,
            dims: [512, 512, 256],
            chunk_shape: [64, 64, 64],
        }
    }

    // ── unit tests ──────────────────────────────────────────────────────────

    #[test]
    fn encode_size_is_32() {
        assert_eq!(example_header().encode().len(), 32);
    }

    #[test]
    fn magic_bytes_in_encoded_output() {
        let bytes = example_header().encode();
        assert_eq!(&bytes[0..4], b"C4D\x01");
    }

    #[test]
    fn roundtrip_all_fields() {
        let h = example_header();
        let decoded = C4DHeader::decode(&h.encode()).unwrap();
        assert_eq!(decoded, h);
    }

    #[test]
    fn roundtrip_all_dtypes() {
        for dtype in [Dtype::U8, Dtype::U16, Dtype::U32, Dtype::I8, Dtype::I16, Dtype::I32, Dtype::F32] {
            let h = C4DHeader { dtype, ..example_header() };
            assert_eq!(C4DHeader::decode(&h.encode()).unwrap().dtype, dtype);
        }
    }

    #[test]
    fn decode_truncated_returns_error() {
        let bytes = example_header().encode();
        let err = C4DHeader::decode(&bytes[..16]).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedHeader { need: 32, got: 16 }));
    }

    #[test]
    fn decode_empty_returns_error() {
        let err = C4DHeader::decode(&[]).unwrap_err();
        assert!(matches!(err, C4DError::TruncatedHeader { need: 32, got: 0 }));
    }

    #[test]
    fn decode_bad_magic_returns_error() {
        let mut bytes = example_header().encode();
        bytes[0] = b'X';
        let err = C4DHeader::decode(&bytes).unwrap_err();
        assert!(matches!(err, C4DError::BadMagic(_)));
    }

    #[test]
    fn decode_bad_version_returns_error() {
        let mut bytes = example_header().encode();
        bytes[4] = 99;
        let err = C4DHeader::decode(&bytes).unwrap_err();
        assert!(matches!(err, C4DError::UnsupportedVersion(99)));
    }

    #[test]
    fn decode_unknown_dtype_returns_error() {
        let mut bytes = example_header().encode();
        bytes[5] = 42;
        let err = C4DHeader::decode(&bytes).unwrap_err();
        assert!(matches!(err, C4DError::UnknownDtype(42)));
    }

    #[test]
    fn pad_byte_is_ignored_on_decode() {
        let mut bytes = example_header().encode();
        bytes[7] = 0xFF; // corrupt pad byte
        assert!(C4DHeader::decode(&bytes).is_ok());
    }

    #[test]
    fn dtype_bytes_per_element() {
        assert_eq!(Dtype::U8.bytes_per_element(), 1);
        assert_eq!(Dtype::I8.bytes_per_element(), 1);
        assert_eq!(Dtype::U16.bytes_per_element(), 2);
        assert_eq!(Dtype::I16.bytes_per_element(), 2);
        assert_eq!(Dtype::U32.bytes_per_element(), 4);
        assert_eq!(Dtype::I32.bytes_per_element(), 4);
        assert_eq!(Dtype::F32.bytes_per_element(), 4);
    }

    #[test]
    fn decode_ignores_trailing_bytes() {
        let mut bytes = example_header().encode();
        bytes.extend_from_slice(&[0xFF; 100]);
        assert!(C4DHeader::decode(&bytes).is_ok());
    }

    // ── property tests ──────────────────────────────────────────────────────

    proptest! {
        // Encode→decode round-trip for arbitrary valid header values.
        #[test]
        fn prop_header_roundtrip(
            dtype_byte in 0u8..7,
            levels in 1u8..16,
            dx in 1u32..4096,
            dy in 1u32..4096,
            dz in 1u32..4096,
            cx in 1u32..256,
            cy in 1u32..256,
            cz in 1u32..256,
        ) {
            let dtype = Dtype::try_from(dtype_byte).unwrap();
            let h = C4DHeader {
                version: CURRENT_VERSION,
                dtype,
                levels,
                dims: [dx, dy, dz],
                chunk_shape: [cx, cy, cz],
            };
            let decoded = C4DHeader::decode(&h.encode()).unwrap();
            prop_assert_eq!(decoded, h);
        }

        // Any byte in position 5 outside 0..=6 must produce UnknownDtype.
        #[test]
        fn prop_unknown_dtype_rejected(bad in 7u8..=255) {
            let mut bytes = example_header().encode();
            bytes[5] = bad;
            prop_assert!(matches!(C4DHeader::decode(&bytes).unwrap_err(), C4DError::UnknownDtype(_)));
        }

        // Truncated input always returns TruncatedHeader.
        #[test]
        fn prop_truncated_header(len in 0usize..32) {
            let bytes = example_header().encode();
            let err = C4DHeader::decode(&bytes[..len]).unwrap_err();
            let is_truncated = matches!(err, C4DError::TruncatedHeader { need: 32, .. });
            prop_assert!(is_truncated);
        }
    }
}
