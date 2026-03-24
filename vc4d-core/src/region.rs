use crate::chunk::{ChunkKey, ChunkStore};
use crate::error::{Result, Vc4dError};

/// A 3D bounding box defining a volume sub-region.
/// Coordinates are in voxel space: `min` is inclusive, `max` is exclusive.
/// Axis order is [z, y, x].
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct VolumeRegion {
    pub min: [u32; 3],
    pub max: [u32; 3],
}

impl VolumeRegion {
    /// Dimensions of the region along each axis [z, y, x].
    pub fn shape(&self) -> [u32; 3] {
        [
            self.max[0].saturating_sub(self.min[0]),
            self.max[1].saturating_sub(self.min[1]),
            self.max[2].saturating_sub(self.min[2]),
        ]
    }

    /// Total number of voxels in the region.
    pub fn voxel_count(&self) -> u64 {
        let s = self.shape();
        s[0] as u64 * s[1] as u64 * s[2] as u64
    }

    /// Returns `true` if `pos` ([z, y, x]) is inside this region.
    pub fn contains(&self, pos: [u32; 3]) -> bool {
        pos[0] >= self.min[0] && pos[0] < self.max[0]
            && pos[1] >= self.min[1] && pos[1] < self.max[1]
            && pos[2] >= self.min[2] && pos[2] < self.max[2]
    }

    /// Returns `true` if this region overlaps `other` (touching edges count).
    pub fn intersects(&self, other: &VolumeRegion) -> bool {
        self.min[0] < other.max[0] && self.max[0] > other.min[0]
            && self.min[1] < other.max[1] && self.max[1] > other.min[1]
            && self.min[2] < other.max[2] && self.max[2] > other.min[2]
    }

    /// Return all `ChunkKey`s whose extents overlap this region.
    ///
    /// `chunk_shape` is the size of one chunk in voxels [z, y, x].
    pub fn chunk_keys(&self, chunk_shape: [u32; 3], level: u8) -> Vec<ChunkKey> {
        let cz = chunk_shape[0].max(1);
        let cy = chunk_shape[1].max(1);
        let cx = chunk_shape[2].max(1);

        let z0 = self.min[0] / cz;
        let y0 = self.min[1] / cy;
        let x0 = self.min[2] / cx;
        // max is exclusive — last chunk index is (max-1)/chunk_size
        let z1 = (self.max[0].saturating_sub(1)) / cz;
        let y1 = (self.max[1].saturating_sub(1)) / cy;
        let x1 = (self.max[2].saturating_sub(1)) / cx;

        let mut keys = Vec::new();
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    keys.push(ChunkKey { level, z, y, x });
                }
            }
        }
        keys
    }
}

/// Extract a volume region by reading only the chunks that overlap it.
///
/// Returns a dense, tightly-packed byte array in z-major order
/// (stride: `element_size * shape[2]` per row, `element_size * shape[2] * shape[1]` per z-plane).
/// Missing chunks are filled with zeros.
pub fn extract_region(
    store: &impl ChunkStore,
    region: &VolumeRegion,
    chunk_shape: [u32; 3],
    element_size: u8,
    level: u8,
) -> Result<Vec<u8>> {
    let shape = region.shape();
    if shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return Ok(Vec::new());
    }

    let es = element_size as usize;
    let out_sz = shape[0] as usize * shape[1] as usize * shape[2] as usize * es;
    let mut out = vec![0u8; out_sz];

    let cz = chunk_shape[0].max(1) as usize;
    let cy = chunk_shape[1].max(1) as usize;
    let cx = chunk_shape[2].max(1) as usize;

    for key in region.chunk_keys(chunk_shape, level) {
        let Some(chunk) = store.get(key) else { continue };

        // Chunk's voxel extent in volume space.
        let chunk_vz = key.z as usize * cz;
        let chunk_vy = key.y as usize * cy;
        let chunk_vx = key.x as usize * cx;

        // Overlap of chunk extent with requested region (volume coords).
        let ov_z0 = (chunk_vz).max(region.min[0] as usize);
        let ov_y0 = (chunk_vy).max(region.min[1] as usize);
        let ov_x0 = (chunk_vx).max(region.min[2] as usize);
        let ov_z1 = (chunk_vz + cz).min(region.max[0] as usize);
        let ov_y1 = (chunk_vy + cy).min(region.max[1] as usize);
        let ov_x1 = (chunk_vx + cx).min(region.max[2] as usize);

        if ov_z0 >= ov_z1 || ov_y0 >= ov_y1 || ov_x0 >= ov_x1 {
            continue;
        }

        let chunk_h = chunk.shape[1] as usize;
        let chunk_w = chunk.shape[2] as usize;
        let out_w = shape[2] as usize;
        let out_h = shape[1] as usize;

        for vz in ov_z0..ov_z1 {
            for vy in ov_y0..ov_y1 {
                // Source row in chunk.
                let src_z = vz - chunk_vz;
                let src_y = vy - chunk_vy;
                let src_x = ov_x0 - chunk_vx;
                let n = ov_x1 - ov_x0;

                let src_off = (src_z * chunk_h * chunk_w + src_y * chunk_w + src_x) * es;

                // Destination row in output.
                let dst_z = vz - region.min[0] as usize;
                let dst_y = vy - region.min[1] as usize;
                let dst_x = ov_x0 - region.min[2] as usize;
                let dst_off = (dst_z * out_h * out_w + dst_y * out_w + dst_x) * es;

                let src_end = src_off + n * es;
                let dst_end = dst_off + n * es;

                if src_end <= chunk.bytes.len() && dst_end <= out.len() {
                    out[dst_off..dst_end].copy_from_slice(&chunk.bytes[src_off..src_end]);
                }
            }
        }
    }

    Ok(out)
}

/// Extract a single z-slice from a volume as a flat [y * width * element_size] buffer.
///
/// `volume_shape` is the full volume dimensions [z, y, x].
pub fn extract_slice(
    store: &impl ChunkStore,
    z: u32,
    volume_shape: [u32; 3],
    chunk_shape: [u32; 3],
    element_size: u8,
    level: u8,
) -> Result<Vec<u8>> {
    if z >= volume_shape[0] {
        return Err(Vc4dError::InvalidCoordinates(format!(
            "z={z} out of range for volume depth {}",
            volume_shape[0]
        )));
    }

    let region = VolumeRegion {
        min: [z, 0, 0],
        max: [z + 1, volume_shape[1], volume_shape[2]],
    };

    extract_region(store, &region, chunk_shape, element_size, level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{ChunkData, ChunkStore, ChunkKey};
    use std::collections::HashMap;
    use std::sync::Arc;

    // A simple in-memory store that accepts inserts.
    struct MapStore(HashMap<ChunkKey, Arc<ChunkData>>);

    impl ChunkStore for MapStore {
        fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
            self.0.get(&key).cloned()
        }
        fn put(&self, _: ChunkKey, _: Arc<ChunkData>) {}
        fn prefetch(&self, _: &[ChunkKey]) {}
    }

    fn fill_store(chunk_shape: [u32; 3], grid: [u32; 3], es: u8) -> MapStore {
        let [cz, cy, cx] = chunk_shape;
        let mut map = HashMap::new();
        for gz in 0..grid[0] {
            for gy in 0..grid[1] {
                for gx in 0..grid[2] {
                    let key = ChunkKey { level: 0, z: gz, y: gy, x: gx };
                    let n = (cz * cy * cx) as usize * es as usize;
                    // Each byte encodes something recognisable for correctness checks.
                    let bytes: Vec<u8> = (0..n)
                        .map(|i| ((gz + gy + gx) as u8).wrapping_add(i as u8))
                        .collect();
                    map.insert(key, Arc::new(ChunkData { bytes, shape: chunk_shape, element_size: es }));
                }
            }
        }
        MapStore(map)
    }

    // ---- VolumeRegion unit tests ----

    #[test]
    fn shape_and_voxel_count() {
        let r = VolumeRegion { min: [0, 0, 0], max: [4, 8, 16] };
        assert_eq!(r.shape(), [4, 8, 16]);
        assert_eq!(r.voxel_count(), 4 * 8 * 16);
    }

    #[test]
    fn contains_boundary() {
        let r = VolumeRegion { min: [1, 2, 3], max: [5, 6, 7] };
        assert!(r.contains([1, 2, 3]));   // min is inclusive
        assert!(!r.contains([5, 2, 3]));  // max is exclusive
        assert!(r.contains([4, 5, 6]));
        assert!(!r.contains([0, 2, 3]));
    }

    #[test]
    fn intersects_overlapping() {
        let a = VolumeRegion { min: [0, 0, 0], max: [4, 4, 4] };
        let b = VolumeRegion { min: [2, 2, 2], max: [6, 6, 6] };
        assert!(a.intersects(&b));
        assert!(b.intersects(&a));
    }

    #[test]
    fn intersects_adjacent_does_not_overlap() {
        let a = VolumeRegion { min: [0, 0, 0], max: [4, 4, 4] };
        let b = VolumeRegion { min: [4, 0, 0], max: [8, 4, 4] };
        assert!(!a.intersects(&b));
    }

    #[test]
    fn intersects_disjoint() {
        let a = VolumeRegion { min: [0, 0, 0], max: [2, 2, 2] };
        let b = VolumeRegion { min: [10, 10, 10], max: [12, 12, 12] };
        assert!(!a.intersects(&b));
    }

    #[test]
    fn chunk_keys_single_chunk() {
        let r = VolumeRegion { min: [0, 0, 0], max: [4, 4, 4] };
        let keys = r.chunk_keys([8, 8, 8], 0);
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0], ChunkKey { level: 0, z: 0, y: 0, x: 0 });
    }

    #[test]
    fn chunk_keys_spans_multiple_chunks() {
        // Region [0..16, 0..16, 0..16] with 8-voxel chunks → 2×2×2 = 8 keys.
        let r = VolumeRegion { min: [0, 0, 0], max: [16, 16, 16] };
        let keys = r.chunk_keys([8, 8, 8], 1);
        assert_eq!(keys.len(), 8);
        // All at level 1.
        assert!(keys.iter().all(|k| k.level == 1));
    }

    #[test]
    fn chunk_keys_partial_overlap() {
        // Region starting mid-chunk.
        let r = VolumeRegion { min: [4, 4, 4], max: [12, 12, 12] };
        let keys = r.chunk_keys([8, 8, 8], 0);
        // Spans chunks (0,0,0) and (1,1,1) in each axis → 2×2×2 = 8.
        assert_eq!(keys.len(), 8);
    }

    // ---- extract_region tests ----

    #[test]
    fn extract_region_correct_size() {
        let cs = [4u32, 4, 4];
        let store = fill_store(cs, [4, 4, 4], 1);
        let region = VolumeRegion { min: [0, 0, 0], max: [8, 8, 8] };
        let data = extract_region(&store, &region, cs, 1, 0).unwrap();
        assert_eq!(data.len(), 8 * 8 * 8);
    }

    #[test]
    fn extract_region_element_size_2() {
        let cs = [4u32, 4, 4];
        let store = fill_store(cs, [2, 2, 2], 2);
        let region = VolumeRegion { min: [0, 0, 0], max: [4, 4, 4] };
        let data = extract_region(&store, &region, cs, 2, 0).unwrap();
        assert_eq!(data.len(), 4 * 4 * 4 * 2);
    }

    #[test]
    fn extract_region_empty_returns_empty() {
        let cs = [4u32, 4, 4];
        let store = fill_store(cs, [1, 1, 1], 1);
        let region = VolumeRegion { min: [0, 0, 0], max: [0, 4, 4] };
        let data = extract_region(&store, &region, cs, 1, 0).unwrap();
        assert!(data.is_empty());
    }

    #[test]
    fn extract_region_missing_chunks_filled_zero() {
        let store = MapStore(HashMap::new()); // empty store
        let region = VolumeRegion { min: [0, 0, 0], max: [4, 4, 4] };
        let data = extract_region(&store, &region, [4, 4, 4], 1, 0).unwrap();
        assert_eq!(data.len(), 64);
        assert!(data.iter().all(|&b| b == 0));
    }

    #[test]
    fn extract_region_sub_chunk_boundary() {
        // Request only the second half of a chunk.
        let cs = [8u32, 8, 8];
        let store = fill_store(cs, [1, 1, 1], 1);
        let region = VolumeRegion { min: [4, 4, 4], max: [8, 8, 8] };
        let data = extract_region(&store, &region, cs, 1, 0).unwrap();
        assert_eq!(data.len(), 4 * 4 * 4);
        // Values should come from the second half of the chunk, not all zero.
        assert!(data.iter().any(|&b| b != 0));
    }

    // ---- extract_slice tests ----

    #[test]
    fn extract_slice_size_matches_volume_shape() {
        let cs = [4u32, 4, 4];
        let vol = [8u32, 16, 32];
        let store = fill_store(cs, [2, 4, 8], 1);
        let data = extract_slice(&store, 0, vol, cs, 1, 0).unwrap();
        // One z-plane: height × width × element_size
        assert_eq!(data.len(), (16 * 32) as usize);
    }

    #[test]
    fn extract_slice_out_of_bounds_returns_error() {
        let cs = [4u32, 4, 4];
        let vol = [8u32, 8, 8];
        let store = fill_store(cs, [2, 2, 2], 1);
        let result = extract_slice(&store, 8, vol, cs, 1, 0);
        assert!(result.is_err());
    }

    #[test]
    fn extract_slice_last_valid_z() {
        let cs = [4u32, 4, 4];
        let vol = [8u32, 8, 8];
        let store = fill_store(cs, [2, 2, 2], 1);
        let data = extract_slice(&store, 7, vol, cs, 1, 0).unwrap();
        assert_eq!(data.len(), 8 * 8);
    }
}
