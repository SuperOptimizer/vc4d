use thiserror::Error;

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("volume not found: {0}")]
    VolumeNotFound(String),

    #[error("segment not found: {0}")]
    SegmentNotFound(String),

    #[error("chunk not found: level={level} z={z} y={y} x={x}")]
    ChunkNotFound { level: u8, z: u32, y: u32, x: u32 },

    #[error("segment is locked by {owner}")]
    Locked { owner: String },

    #[error("lock not held by {caller}")]
    LockNotHeld { caller: String },

    #[error("invalid status: {0}")]
    InvalidStatus(String),

    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("core error: {0}")]
    Core(#[from] vc4d_core::error::Vc4dError),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("authentication error: {0}")]
    Auth(String),
}

pub type Result<T> = std::result::Result<T, ServerError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_not_found_message() {
        let e = ServerError::VolumeNotFound("vol-abc".into());
        assert_eq!(e.to_string(), "volume not found: vol-abc");
    }

    #[test]
    fn segment_not_found_message() {
        let e = ServerError::SegmentNotFound("seg-xyz".into());
        assert_eq!(e.to_string(), "segment not found: seg-xyz");
    }

    #[test]
    fn chunk_not_found_message() {
        let e = ServerError::ChunkNotFound { level: 2, z: 10, y: 5, x: 3 };
        let msg = e.to_string();
        assert!(msg.contains("level=2"), "{msg}");
        assert!(msg.contains("z=10"), "{msg}");
        assert!(msg.contains("y=5"), "{msg}");
        assert!(msg.contains("x=3"), "{msg}");
    }

    #[test]
    fn locked_message() {
        let e = ServerError::Locked { owner: "alice".into() };
        assert_eq!(e.to_string(), "segment is locked by alice");
    }

    #[test]
    fn lock_not_held_message() {
        let e = ServerError::LockNotHeld { caller: "bob".into() };
        assert_eq!(e.to_string(), "lock not held by bob");
    }

    #[test]
    fn invalid_status_message() {
        let e = ServerError::InvalidStatus("nonsense".into());
        assert_eq!(e.to_string(), "invalid status: nonsense");
    }
}
