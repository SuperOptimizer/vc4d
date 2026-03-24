use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Identifies a single chunk in a multi-resolution volume pyramid.
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChunkKey {
    pub level: u8,
    pub z: u32,
    pub y: u32,
    pub x: u32,
}

/// Decompressed chunk data — a contiguous block of voxels.
pub struct ChunkData {
    /// Raw voxel bytes, layout depends on dtype.
    pub bytes: Vec<u8>,
    /// Chunk dimensions (z, y, x).
    pub shape: [u32; 3],
    /// Bytes per voxel element.
    pub element_size: u8,
}

/// Trait for chunk storage backends. Implementations may be in-memory,
/// on-disk, or over-network.
pub trait ChunkStore: Send + Sync {
    fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>>;
    fn put(&self, key: ChunkKey, data: Arc<ChunkData>);
    fn prefetch(&self, keys: &[ChunkKey]);
}

/// Simple in-memory chunk store backed by a HashMap.
pub struct MemoryChunkStore {
    map: std::collections::HashMap<ChunkKey, Arc<ChunkData>>,
}

impl MemoryChunkStore {
    pub fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
        }
    }

    /// Build a pre-loaded store from an existing map.
    pub fn from_map(map: std::collections::HashMap<ChunkKey, Arc<ChunkData>>) -> Self {
        Self { map }
    }
}

impl ChunkStore for MemoryChunkStore {
    fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
        self.map.get(&key).cloned()
    }

    fn put(&self, _key: ChunkKey, _data: Arc<ChunkData>) {
        // MemoryChunkStore is read-only after construction for now.
        // A mutable variant would use interior mutability.
    }

    fn prefetch(&self, _keys: &[ChunkKey]) {
        // No-op for in-memory store.
    }
}

/// A `ChunkStore` backed by a zarr array (or pyramid of arrays) on disk.
///
/// Only available on non-WASM targets since it requires filesystem access.
/// Decompression is handled internally by zarrs.
#[cfg(not(target_arch = "wasm32"))]
pub struct ZarrsChunkStore {
    /// One zarrs Array per pyramid level. Index 0 = full resolution.
    levels: Vec<zarrs::array::Array<zarrs_filesystem::FilesystemStore>>,
    element_size: u8,
}

#[cfg(not(target_arch = "wasm32"))]
impl ZarrsChunkStore {
    /// Open a zarr store from a filesystem path.
    ///
    /// Tries OME-zarr multiscale layout (arrays at "/0", "/1", ...) first,
    /// then falls back to a single array at "/".
    pub fn open(path: &std::path::Path) -> crate::error::Result<Self> {
        use crate::error::Vc4dError;

        let store = Arc::new(
            zarrs_filesystem::FilesystemStore::new(path)
                .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?,
        );

        let mut levels = Vec::new();

        // Try OME-zarr layout: arrays at "/0", "/1", ...
        let mut idx = 0u32;
        loop {
            let arr_path = format!("/{idx}");
            match zarrs::array::Array::open(store.clone(), &arr_path) {
                Ok(arr) => {
                    levels.push(arr);
                    idx += 1;
                }
                Err(_) => break,
            }
        }

        // Fall back to root array
        if levels.is_empty() {
            let arr = zarrs::array::Array::open(store.clone(), "/")
                .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;
            levels.push(arr);
        }

        if levels.is_empty() {
            return Err(Vc4dError::ZarrOpen("no arrays found in store".into()));
        }

        let element_size = levels[0]
            .data_type()
            .fixed_size()
            .map(|s| s.min(255) as u8)
            .unwrap_or(1);

        Ok(Self { levels, element_size })
    }

    fn read_chunk(&self, key: ChunkKey) -> crate::error::Result<Arc<ChunkData>> {
        use crate::error::Vc4dError;
        use zarrs::array::ArrayBytes;

        let array = self
            .levels
            .get(key.level as usize)
            .ok_or_else(|| Vc4dError::ZarrRead(format!("pyramid level {} not available", key.level)))?;

        let indices = [key.z as u64, key.y as u64, key.x as u64];

        let chunk_shape = array
            .chunk_shape(&indices)
            .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;

        let array_bytes: ArrayBytes<'static> = array
            .retrieve_chunk(&indices)
            .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;

        let bytes = array_bytes
            .into_fixed()
            .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?
            .into_owned();

        let shape = [
            chunk_shape[0].get() as u32,
            chunk_shape[1].get() as u32,
            chunk_shape[2].get() as u32,
        ];

        Ok(Arc::new(ChunkData {
            bytes,
            shape,
            element_size: self.element_size,
        }))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ChunkStore for ZarrsChunkStore {
    fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
        self.read_chunk(key).ok()
    }

    fn put(&self, _key: ChunkKey, _data: Arc<ChunkData>) {
        // Read-only store.
    }

    fn prefetch(&self, _keys: &[ChunkKey]) {
        // No-op; zarrs handles internal caching.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_key_equality() {
        let a = ChunkKey { level: 0, z: 1, y: 2, x: 3 };
        let b = ChunkKey { level: 0, z: 1, y: 2, x: 3 };
        assert_eq!(a, b);
    }

    #[test]
    fn chunk_key_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(ChunkKey { level: 0, z: 0, y: 0, x: 0 });
        set.insert(ChunkKey { level: 0, z: 0, y: 0, x: 1 });
        assert_eq!(set.len(), 2);
    }

    use proptest::prelude::*;

    proptest! {
        /// ChunkKey serializes to/from MessagePack without loss.
        #[test]
        fn prop_chunk_key_msgpack_roundtrip(
            level in 0u8..8,
            z in 0u32..=u32::MAX,
            y in 0u32..=u32::MAX,
            x in 0u32..=u32::MAX,
        ) {
            let key = ChunkKey { level, z, y, x };
            let encoded = rmp_serde::to_vec(&key).unwrap();
            let decoded: ChunkKey = rmp_serde::from_slice(&encoded).unwrap();
            prop_assert_eq!(key, decoded);
        }

        /// ChunkKey serializes to/from JSON without loss.
        #[test]
        fn prop_chunk_key_json_roundtrip(
            level in 0u8..8,
            z in 0u32..1000u32,
            y in 0u32..1000u32,
            x in 0u32..1000u32,
        ) {
            let key = ChunkKey { level, z, y, x };
            let json = serde_json::to_string(&key).unwrap();
            let decoded: ChunkKey = serde_json::from_str(&json).unwrap();
            prop_assert_eq!(key, decoded);
        }

        /// Distinct (level, z, y, x) tuples always produce distinct ChunkKeys.
        #[test]
        fn prop_chunk_key_distinct(
            l1 in 0u8..4, z1 in 0u32..100u32, y1 in 0u32..100u32, x1 in 0u32..100u32,
            l2 in 0u8..4, z2 in 0u32..100u32, y2 in 0u32..100u32, x2 in 0u32..100u32,
        ) {
            let a = ChunkKey { level: l1, z: z1, y: y1, x: x1 };
            let b = ChunkKey { level: l2, z: z2, y: y2, x: x2 };
            if l1 != l2 || z1 != z2 || y1 != y2 || x1 != x2 {
                prop_assert_ne!(a, b);
            } else {
                prop_assert_eq!(a, b);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod zarrs {
        use super::super::*;
        use std::sync::Arc;

        fn write_test_zarr(dir: &tempfile::TempDir) {
            use zarrs::array::{ArrayBuilder, FillValue};

            let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
                zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
            );

            let array = ArrayBuilder::new(
                vec![8u64, 8, 8],
                vec![4u64, 4, 4],
                zarrs::array::data_type::uint8(),
                FillValue::from(0u8),
            )
            .build(store.clone(), "/")
            .unwrap();

            array.store_metadata().unwrap();

            // Write all 8 chunks (2x2x2 grid of 4x4x4 chunks)
            for z in 0u64..2 {
                for y in 0u64..2 {
                    for x in 0u64..2 {
                        let base = ((z * 4 + y * 2 + x) * 64) as u8;
                        let data: Vec<u8> = (0u8..64).map(|i| base.wrapping_add(i)).collect();
                        array.store_chunk_elements::<u8>(&[z, y, x], &data).unwrap();
                    }
                }
            }
        }

        #[test]
        fn zarrs_chunk_store_reads_chunk() {
            let dir = tempfile::tempdir().unwrap();
            write_test_zarr(&dir);

            let store = ZarrsChunkStore::open(dir.path()).unwrap();
            let key = ChunkKey { level: 0, z: 0, y: 0, x: 0 };
            let chunk = store.get(key).expect("chunk should exist");

            assert_eq!(chunk.shape, [4, 4, 4]);
            assert_eq!(chunk.element_size, 1);
            assert_eq!(chunk.bytes.len(), 64);
        }

        #[test]
        fn zarrs_chunk_store_missing_level_returns_none() {
            let dir = tempfile::tempdir().unwrap();
            write_test_zarr(&dir);

            let store = ZarrsChunkStore::open(dir.path()).unwrap();
            let key = ChunkKey { level: 5, z: 0, y: 0, x: 0 };
            assert!(store.get(key).is_none());
        }

        #[test]
        fn zarrs_chunk_store_ome_zarr_layout() {
            use zarrs::array::{ArrayBuilder, FillValue};

            let dir = tempfile::tempdir().unwrap();
            let store: Arc<zarrs_filesystem::FilesystemStore> = Arc::new(
                zarrs_filesystem::FilesystemStore::new(dir.path()).unwrap(),
            );

            // Level 0: 8x8x8, level 1: 4x4x4
            for (level, shape) in [(0u64, 8u64), (1, 4)] {
                let arr = ArrayBuilder::new(
                    vec![shape, shape, shape],
                    vec![4u64, 4, 4],
                    zarrs::array::data_type::uint16(),
                    FillValue::from(0u16),
                )
                .build(store.clone(), &format!("/{level}"))
                .unwrap();
                arr.store_metadata().unwrap();

                let data: Vec<u16> = (0u16..64).collect();
                arr.store_chunk_elements::<u16>(&[0, 0, 0], &data).unwrap();
            }

            let chunk_store = ZarrsChunkStore::open(dir.path()).unwrap();
            assert_eq!(chunk_store.levels.len(), 2);

            let key_l0 = ChunkKey { level: 0, z: 0, y: 0, x: 0 };
            let chunk = chunk_store.get(key_l0).unwrap();
            assert_eq!(chunk.element_size, 2);
            assert_eq!(chunk.bytes.len(), 128); // 64 u16 elements * 2 bytes

            let key_l1 = ChunkKey { level: 1, z: 0, y: 0, x: 0 };
            assert!(chunk_store.get(key_l1).is_some());
        }
    }
}
