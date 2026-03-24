use thiserror::Error;

#[derive(Error, Debug)]
pub enum Vc4dError {
    #[error("chunk not found: level={level} z={z} y={y} x={x}")]
    ChunkNotFound { level: u8, z: u32, y: u32, x: u32 },

    #[error("invalid coordinates: {0}")]
    InvalidCoordinates(String),

    #[error("surface grid index out of bounds: row={row} col={col}")]
    GridOutOfBounds { row: u32, col: u32 },

    #[error("decompression failed: {0}")]
    Decompression(String),

    #[error("image I/O error: {0}")]
    ImageIo(#[from] image::ImageError),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("zarr open error: {0}")]
    ZarrOpen(String),

    #[error("zarr read error: {0}")]
    ZarrRead(String),

    #[error("zarr metadata error: {0}")]
    ZarrMetadata(String),

    #[error("HTTP fetch error: {0}")]
    HttpFetch(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("surfaces do not overlap within threshold {0}")]
    NoOverlap(f32),
}

pub type Result<T> = std::result::Result<T, Vc4dError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_not_found_message() {
        let e = Vc4dError::ChunkNotFound { level: 2, z: 10, y: 20, x: 30 };
        assert_eq!(e.to_string(), "chunk not found: level=2 z=10 y=20 x=30");
    }

    #[test]
    fn serialization_message() {
        let e = Vc4dError::Serialization("bad header".into());
        assert!(e.to_string().contains("bad header"));
    }

    #[test]
    fn grid_out_of_bounds_message() {
        let e = Vc4dError::GridOutOfBounds { row: 5, col: 7 };
        assert!(e.to_string().contains("5") && e.to_string().contains("7"));
    }

    #[test]
    fn result_type_alias_ok() {
        let r: Result<i32> = Ok(42);
        assert_eq!(r.unwrap(), 42);
    }

    #[test]
    fn result_type_alias_err() {
        let r: Result<i32> = Err(Vc4dError::InvalidCoordinates("bad".into()));
        assert!(r.is_err());
    }
}
