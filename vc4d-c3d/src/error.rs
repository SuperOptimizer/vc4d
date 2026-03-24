/// Errors returned by the C4D codec.
#[derive(Debug, thiserror::Error)]
pub enum C4DError {
    #[error("bad magic: expected C4D\\x01, got {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported version: {0}")]
    UnsupportedVersion(u8),
    #[error("unknown dtype byte: {0}")]
    UnknownDtype(u8),
    #[error("truncated header: need {need} bytes, got {got}")]
    TruncatedHeader { need: usize, got: usize },
    #[error("truncated frame: need {need} bytes, got {got}")]
    TruncatedFrame { need: usize, got: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_magic_message() {
        let e = C4DError::BadMagic(*b"NOPE");
        assert!(e.to_string().contains("NOPE") || e.to_string().contains("78"));
    }

    #[test]
    fn unsupported_version_message() {
        let e = C4DError::UnsupportedVersion(99);
        assert!(e.to_string().contains("99"));
    }

    #[test]
    fn unknown_dtype_message() {
        let e = C4DError::UnknownDtype(0xFF);
        assert!(e.to_string().contains("255"));
    }

    #[test]
    fn truncated_header_message() {
        let e = C4DError::TruncatedHeader { need: 32, got: 10 };
        let s = e.to_string();
        assert!(s.contains("32") && s.contains("10"));
    }

    #[test]
    fn truncated_frame_message() {
        let e = C4DError::TruncatedFrame { need: 1024, got: 512 };
        let s = e.to_string();
        assert!(s.contains("1024") && s.contains("512"));
    }
}
