pub mod codec;
pub mod dct;
pub mod element;
pub mod entropy;
pub mod error;
pub mod frame;
pub mod header;
pub mod progressive;
pub mod pyramid;
pub mod quality;
pub mod quantize;
pub mod shard;
pub mod stream;

pub use codec::{compress, compress_tl, decompress, decompress_tl, Workspace};
pub use element::C3dElement;
pub use error::C4DError;
pub use frame::C4DFrame;
pub use header::{C4DHeader, Dtype, CURRENT_VERSION, MAGIC};
pub use stream::{C4DReader, C4DWriter};
pub use shard::{compress_shard, decompress_all, decompress_block, read_header, ShardHeader};

#[cfg(feature = "parallel")]
pub use codec::compress_batch_par;

use thiserror::Error;

/// Errors returned by the C3D codec.
#[derive(Debug, Error)]
pub enum Error {
    #[error("input length {got} != expected {expected}")]
    BadInputLen { got: usize, expected: usize },

    #[error("bad magic bytes — not a C3D v4 stream")]
    BadMagic,

    #[error("truncated header")]
    TruncatedHeader,

    #[error("symbol stream length exceeds sanity limit")]
    BadSymLen,

    #[error("malformed frequency table")]
    BadFreqTable,

    #[error("truncated rANS payload")]
    TruncatedPayload,

    #[error("malformed VLQ symbol stream")]
    BadSymbolStream,

    #[error("bad shard index or block index out of range")]
    BadShardIndex,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_input_len_message() {
        let e = Error::BadInputLen { got: 10, expected: 32768 };
        assert!(e.to_string().contains("10") && e.to_string().contains("32768"));
    }

    #[test]
    fn bad_magic_message() {
        assert!(Error::BadMagic.to_string().contains("magic"));
    }

    #[test]
    fn truncated_header_message() {
        assert!(Error::TruncatedHeader.to_string().contains("truncated"));
    }

    #[test]
    fn bad_shard_index_message() {
        assert!(!Error::BadShardIndex.to_string().is_empty());
    }
}
